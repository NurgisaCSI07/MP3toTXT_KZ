# Kazakh / Russian ASR — транскрибатор аудио в текст

Распознаёт речь из аудиофайлов (mp3, wav, m4a, flac, ogg, ...) и сохраняет
транскрипт в `.txt`. Использует двуязычную (RU+KK) модель `asr_rukk_16000`
из 3iTech-стека (Wav2Vec2-CTC, greedy decode).

## Что внутри

```
kazakh-asr-app/
├── model/
│   ├── model.pt        # двуязычная RU+KK модель (TorchScript, ~756 МБ)
│   ├── tokens.lst      # словарь символов
│   └── config.pbtxt    # исходный Triton-конфиг (справочно)
├── asr_engine.py       # движок: загрузка аудио, инференс, нарезка длинных файлов
├── transcribe.py       # CLI: аудио -> .txt
├── requirements.txt
└── transcripts/        # сюда по умолчанию падают .txt
```

## Установка (один раз)

Нужен **ffmpeg** (для mp3 и прочих форматов) и Python 3.10+.

```bash
# ffmpeg (macOS):
brew install ffmpeg

cd ~/Desktop/kazakh-asr-app
python3 -m venv .venv            # или: uv venv .venv
source .venv/bin/activate
pip install -r requirements.txt  # или: uv pip install -r requirements.txt
```

## Использование

```bash
source .venv/bin/activate

# один файл  ->  transcripts/запись.txt
python transcribe.py запись.mp3

# несколько файлов сразу
python transcribe.py a.mp3 b.wav c.m4a

# вся папка с аудио
python transcribe.py /путь/к/папке

# свой путь для txt (только для одного файла)
python transcribe.py запись.mp3 -o /куда/угодно/result.txt

# своя папка для txt (пакетный режим)
python transcribe.py /путь/к/папке --outdir /куда/угодно
```

На каждый аудиофайл создаётся `<имя>.txt` с распознанным текстом.

## Производительность

На Apple Silicon (CPU) ~ **0.1–0.4 RTF** (в 3–12 раз быстрее реального времени).
Длинные файлы автоматически режутся на окна по 25 c с перекрытием 2 c и склеиваются.

## Ограничения

- Это **только акустическая модель + greedy CTC**. Языковая модель (KenLM) и
  beam-search **не подключены** — для максимального качества нужен полный
  3iTech-пайплайн.
- Текст без знаков препинания и заглавных букв (нет punctuation/NLP-постобработки).
- Нет диаризации (кто говорит) и определения языка по сегментам.
- Качество выше всего на чистой речи; на шумных/многоголосых записях WER заметно растёт.

> Модель — собственность 3iTech / Touchpoint. Использовать в рамках вашей лицензии.
