#!/usr/bin/env python3
"""Транскрибатор аудио (mp3/wav/m4a/flac/...) -> .txt на bilingual RU+KK модели.

Использование — локальные файлы:
  python transcribe.py запись.mp3
  python transcribe.py audio1.mp3 audio2.wav
  python transcribe.py путь/к/папке

Использование — Google Drive (конвейер: скачивание + транскрибация параллельно):
  python transcribe.py --gdrive 1QdER3SnekkaBXTlWJUJlHUTjQY1hfv8g
  python transcribe.py --gdrive --outdir ./results

Флаги GPU:
  python transcribe.py --device cuda   # принудительно GPU
  python transcribe.py --device cpu    # принудительно CPU

По умолчанию .txt складываются в ./transcripts рядом со скриптом.
"""
import argparse
import queue
import sys
import threading
import time
from pathlib import Path

from asr_engine import get_engine

HERE = Path(__file__).resolve().parent
DEFAULT_OUTDIR = HERE / "transcripts"
AUDIO_EXTS = {".mp3", ".wav", ".m4a", ".flac", ".ogg", ".aac", ".opus", ".wma", ".mp4"}
DEFAULT_GDRIVE_FOLDER_ID = "1TCR0Dg-VFHoE01XIGVwZK9BElAnzVnei"

# [ИСПРАВЛЕНО] utf-8-sig = UTF-8 с BOM
# Windows (Блокнот, Excel, Word) автоматически определяет кодировку
# и отображает кириллицу корректно.
ENCODING = "utf-8-sig"


# ─── Локальные файлы ─────────────────────────────────────────────────────────

def collect_local_inputs(paths: list[str]) -> list[Path]:
    files: list[Path] = []
    for p in paths:
        path = Path(p).expanduser()
        if path.is_dir():
            for f in sorted(path.iterdir()):
                if f.suffix.lower() in AUDIO_EXTS:
                    files.append(f)
        elif path.is_file():
            files.append(path)
        else:
            print(f"[warn] пропущено (нет такого пути): {path}", file=sys.stderr)
    return files


def transcribe_files(
        files: list[Path],
        outdir: Path,
        out_path: "Path | None" = None,
        device: "str | None" = None,
):
    print("[info] загружаю модель (RU+KK)...")
    engine = get_engine(device=device)
    print(f"[info] устройство: {engine.device.upper()}")
    print(f"[info] готово. файлов к обработке: {len(files)}\n")

    outdir.mkdir(parents=True, exist_ok=True)
    ok, fail = 0, 0

    for i, f in enumerate(files, 1):
        print(f"[{i}/{len(files)}] {f.name} ... ", end="", flush=True)
        try:
            t0 = time.perf_counter()
            audio = engine.load_audio(f)
            dur = len(audio) / 16000
            text = engine.transcribe_array(audio)
            dt = time.perf_counter() - t0

            result_path = out_path if (out_path and len(files) == 1) else outdir / (f.stem + ".txt")
            result_path.write_text(text + "\n", encoding=ENCODING)  # [ИСПРАВЛЕНО]

            rtf = dt / dur if dur else 0
            print(f"OK ({dur:.1f}с аудио, {dt:.1f}с, RTF {rtf:.2f}) -> {result_path}")
            if text:
                preview = text if len(text) <= 100 else text[:100] + "…"
                print(f"   {preview}")
            ok += 1
        except Exception as e:
            print(f"ОШИБКА: {type(e).__name__}: {e}")
            fail += 1

    print(f"\n[итог] успешно: {ok}, ошибок: {fail}, txt в: {outdir}")


# ─── Конвейер Google Drive ────────────────────────────────────────────────────

def _download_worker(audio_files, dest_dir, dl, file_queue, total):
    for i, f in enumerate(audio_files, 1):
        try:
            path = dl.download_file(f["id"], f["name"], dest_dir, current=i, total=total)
            file_queue.put(path)
        except Exception as e:
            print(f"\n  [ошибка скачивания] {f['name']}: {e}")
    file_queue.put(None)  # sentinel


def transcribe_files_pipeline(folder_id, dest_dir, outdir, device=None):
    try:
        from gdrive_downloader import GDriveDownloader
    except ImportError:
        sys.exit("[ошибка] gdrive_downloader.py не найден рядом со скриптом.")

    print(f"[info] сканирую Google Drive (папка {folder_id})...")
    dl = GDriveDownloader()
    audio_files = dl.list_audio_files(folder_id)

    if not audio_files:
        sys.exit("[ошибка] Не найдено аудиофайлов в указанной папке Google Drive.")

    total = len(audio_files)
    print(f"[info] найдено файлов: {total}")

    print("[info] загружаю модель (RU+KK)...")
    engine = get_engine(device=device)
    print(f"[info] устройство: {engine.device.upper()}")

    dest_dir.mkdir(parents=True, exist_ok=True)
    outdir.mkdir(parents=True, exist_ok=True)

    file_queue = queue.Queue(maxsize=3)
    downloader_thread = threading.Thread(
        target=_download_worker,
        args=(audio_files, dest_dir, dl, file_queue, total),
        daemon=True,
    )
    downloader_thread.start()
    print("\n[конвейер] скачивание + транскрибация запущены параллельно...\n")

    ok, fail, idx = 0, 0, 0
    while True:
        path = file_queue.get()
        if path is None:
            break

        idx += 1
        print(f"  [ASR {idx}/{total}] {path.name} ... ", end="", flush=True)
        try:
            t0 = time.perf_counter()
            audio = engine.load_audio(path)
            dur = len(audio) / 16000
            text = engine.transcribe_array(audio)
            print("\nDEBUG:")
            print(text[:300])
            print(type(text))
            dt = time.perf_counter() - t0

            result_path = outdir / (path.stem + ".txt")
            result_path.write_text(text + "\n", encoding=ENCODING)  # [ИСПРАВЛЕНО]

            rtf = dt / dur if dur else 0
            print(f"OK ({dur:.1f}с аудио, {dt:.1f}с, RTF {rtf:.2f}) -> {result_path}")
            if text:
                preview = text if len(text) <= 100 else text[:100] + "…"
                print(f"     {preview}")
            ok += 1
        except Exception as e:
            print(f"ОШИБКА: {type(e).__name__}: {e}")
            fail += 1

    downloader_thread.join()
    print(f"\n[итог] успешно: {ok}, ошибок: {fail}, txt в: {outdir}")


# ─── main ─────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(
        description="Транскрибация аудио в текст (3iTech RU+KK модель)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    ap.add_argument("inputs", nargs="*", help="аудиофайл(ы) или папка (локально)")
    ap.add_argument(
        "--gdrive", metavar="FOLDER_ID", nargs="?",
        const=DEFAULT_GDRIVE_FOLDER_ID, default=None,
        help=f"ID папки Google Drive (по умолчанию: {DEFAULT_GDRIVE_FOLDER_ID})",
    )
    ap.add_argument("-o", "--out", help="путь к выходному .txt (только для 1 файла)")
    ap.add_argument("--outdir", default=str(DEFAULT_OUTDIR), help="папка для .txt")
    ap.add_argument(
        "--device", default=None, choices=["cuda", "cpu"],
        help="устройство: cuda (GPU) или cpu. По умолчанию — автоопределение.",
    )

    args = ap.parse_args()

    if not args.inputs and not args.gdrive:
        print(f"[info] аргументы не переданы, используется Google Drive: {DEFAULT_GDRIVE_FOLDER_ID}")
        args.gdrive = DEFAULT_GDRIVE_FOLDER_ID

    if args.gdrive and args.inputs:
        sys.exit("[ошибка] Нельзя использовать --gdrive и локальные файлы одновременно.")

    outdir = Path(args.outdir).expanduser()

    if args.gdrive:
        print("[info] режим: Google Drive + конвейер + GPU")
        transcribe_files_pipeline(
            folder_id=args.gdrive,
            dest_dir=HERE / "audio_downloads",
            outdir=outdir,
            device=args.device,
        )
    else:
        print("[info] режим: локальные файлы + GPU")
        files = collect_local_inputs(args.inputs)

        if not files:
            sys.exit("Не найдено аудиофайлов для обработки.")

        if args.out and len(files) > 1:
            sys.exit("--out можно использовать только с одним входным файлом.")

        out_path = Path(args.out).expanduser() if args.out else None
        transcribe_files(files, outdir=outdir, out_path=out_path, device=args.device)


if __name__ == "__main__":
    main()
