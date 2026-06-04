"""Движок распознавания речи (3iTech bilingual RU+KK Wav2Vec2-CTC).

Общая логика для CLI (transcribe.py) и веб-приложения (app.py).
Длинное аудио нарезается на чанки с перекрытием, чтобы не упираться в память.

# ═══════════════════════════════════════════════════════
# ИЗМЕНЕНИЯ (GPU-ускорение):
#
# 1. Добавлена функция _best_device() — автоматически
#    определяет наличие NVIDIA GPU (CUDA) и выбирает её.
#    Если GPU нет — используется CPU как раньше.
#
# 2. В ASREngine.__init__: параметр device теперь по
#    умолчанию None (автоопределение через _best_device),
#    вместо жёстко прописанного "cpu".
#
# 3. На GPU модель переводится в FP16 (model.half()) —
#    вдвое меньше VRAM, скорость выше на ~1.5-2х.
#    Входные тензоры тоже переводятся в .half() перед
#    инференсом, обратно в float32 только для декодера.
#
# 4. Добавлен BATCH_SIZE = 8 и метод _infer_batch() —
#    несколько чанков обрабатываются за один GPU-проход,
#    что даёт максимальный прирост скорости на GPU.
#
# 5. transcribe_array() теперь использует батчевый
#    инференс вместо пообычного (по одному чанку).
#
# 6. get_engine() принимает необязательный аргумент
#    device: None/"cuda"/"cpu".
# ═══════════════════════════════════════════════════════
"""
from __future__ import annotations

import re
from pathlib import Path

import librosa
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
MODEL_PATH = HERE / "model" / "model.pt"
TOKENS_PATH = HERE / "model" / "tokens.lst"

SR = 16000
# Нарезка длинных файлов: окно 25с с перекрытием 2с (Wav2Vec2 хорошо держит ~30с)
CHUNK_S = 25.0
OVERLAP_S = 2.0
# [НОВОЕ] Число чанков, обрабатываемых за один GPU-батч
BATCH_SIZE = 8


# [НОВОЕ] Автоопределение GPU
def _best_device() -> str:
    """Возвращает 'cuda' если NVIDIA GPU доступна, иначе 'cpu'."""
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        print(f"[info] GPU найдена: {name} — используется CUDA")
        return "cuda"
    print("[info] GPU не найдена, используется CPU")
    return "cpu"


class ASREngine:
    # [ИЗМЕНЕНО] device="cpu" → device=None (автоопределение)
    def __init__(self, model_path=MODEL_PATH, tokens_path=TOKENS_PATH, device: str | None = None):
        self.device = device or _best_device()
        self.model = torch.jit.load(str(model_path), map_location=self.device).eval()
        # [НОВОЕ] FP16 на GPU — быстрее и меньше VRAM
        if self.device.startswith("cuda"):
            self.model = self.model.half()
        self.id2tok, self.blank = self._load_tokens(tokens_path)
        for i in range(20):
            print(i, self.id2tok.get(i))
    @staticmethod
    def _load_tokens(path):
        id2tok = {}
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.rstrip("\n")
                if not line:
                    continue
                tok, idx = line.split("\t")
                id2tok[int(idx)] = tok
        blank = max(id2tok.keys()) + 1  # CTC blank сразу после последнего токена
        id2tok[blank] = ""
        return id2tok, blank

    def _greedy_decode(self, logits: torch.Tensor) -> str:
        ids = logits.argmax(-1).tolist()
        out, prev = [], -1
        for i in ids:
            if i == prev or i == self.blank:
                prev = i
                continue
            tok = self.id2tok.get(i, "")
            if tok in ("|", "_"):
                out.append(" ")
            elif tok == "[UNK]":
                pass
            else:
                out.append(tok)
            prev = i
        return re.sub(r"\s+", " ", "".join(out)).strip()

    def _infer_chunk(self, audio: np.ndarray) -> str:
        """Инференс одного чанка."""
        x = torch.from_numpy(audio).unsqueeze(0).to(self.device)
        # [НОВОЕ] FP16 на GPU
        if self.device.startswith("cuda"):
            x = x.half()
        with torch.no_grad():
            (logits,) = self.model(x)
        return self._greedy_decode(logits[0].float())

    # [НОВОЕ] Батчевый инференс нескольких чанков за один проход
    def _infer_batch(self, segments: list[np.ndarray]) -> list[str]:
        """
        Обрабатывает несколько чанков за один GPU-проход.
        Все сегменты дополняются нулями до длины самого длинного.
        """
        max_len = max(s.shape[0] for s in segments)
        padded = np.zeros((len(segments), max_len), dtype=np.float32)
        for i, s in enumerate(segments):
            padded[i, : s.shape[0]] = s

        x = torch.from_numpy(padded).to(self.device)
        if self.device.startswith("cuda"):
            x = x.half()
        with torch.no_grad():
            (logits,) = self.model(x)
        return [self._greedy_decode(logits[i].float()) for i in range(len(segments))]

    def load_audio(self, path: str | Path) -> np.ndarray:
        """Декодирует mp3/wav/m4a/flac/... в 16 kHz mono FP32."""
        audio, _ = librosa.load(str(path), sr=SR, mono=True)
        return audio.astype(np.float32)

    def transcribe_array(self, audio: np.ndarray, progress=None) -> str:
        """Транскрибирует numpy-массив (16k mono). progress(frac, msg) — опц. колбэк."""
        dur = len(audio) / SR
        if dur <= CHUNK_S:
            return self._infer_chunk(audio)

        # Длинное аудио — нарезаем с перекрытием
        chunk = int(CHUNK_S * SR)
        overlap = int(OVERLAP_S * SR)
        step = chunk - overlap

        segments: list[np.ndarray] = []
        for s in range(0, len(audio), step):
            seg = audio[s : s + chunk]
            if len(seg) < int(0.3 * SR):
                continue
            segments.append(seg)

        parts: list[str] = []
        total = len(segments)
        # [ИЗМЕНЕНО] Батчевый инференс вместо пообычного
        for batch_start in range(0, total, BATCH_SIZE):
            batch = segments[batch_start : batch_start + BATCH_SIZE]
            results = self._infer_batch(batch)
            parts.extend(results)
            if progress:
                done = min(batch_start + BATCH_SIZE, total)
                progress(done / total, f"чанк {done}/{total}")

        return self._merge(parts)

    @staticmethod
    def _merge(parts: list[str]) -> str:
        """Грубое склеивание чанков с удалением дубля на стыке перекрытия."""
        text = ""
        for p in parts:
            if not text:
                text = p
                continue
            pw = p.split()
            tw = text.split()
            best = 0
            for k in range(min(6, len(pw), len(tw)), 0, -1):
                if tw[-k:] == pw[:k]:
                    best = k
                    break
            text = " ".join(tw + pw[best:])
        return text.strip()

    def transcribe_file(self, path: str | Path, progress=None) -> str:
        audio = self.load_audio(path)
        return self.transcribe_array(audio, progress=progress)


_engine: ASREngine | None = None


# [ИЗМЕНЕНО] get_engine() теперь принимает необязательный аргумент device
def get_engine(device: str | None = None) -> ASREngine:
    """Ленивая singleton-загрузка (модель грузится один раз).

    Args:
        device: 'cuda', 'cpu', или None (автоопределение).
    """
    global _engine
    if _engine is None or (device and _engine.device != device):
        _engine = ASREngine(device=device)
    return _engine
