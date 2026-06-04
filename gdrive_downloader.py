"""Модуль для скачивания аудиофайлов с Google Drive (OAuth2).
Поддерживает рекурсивный поиск по подпапкам и Shared Drive.

# ═══════════════════════════════════════════════════════
# ИЗМЕНЕНИЯ:
#
# 1. В методе download_file() строка скачивания теперь
#    показывает счётчик: [↓] [3/47] имя_файла ... OK
#    Для этого метод принимает два новых аргумента:
#    current (номер текущего файла) и total (всего файлов).
#
# 2. В download_audio_from_folder() цикл передаёт
#    enumerate-индекс и общее количество в download_file().
# ═══════════════════════════════════════════════════════
"""
from __future__ import annotations

import io
import sys
from pathlib import Path

try:
    from google.oauth2.credentials import Credentials
    from google_auth_oauthlib.flow import InstalledAppFlow
    from google.auth.transport.requests import Request
    from googleapiclient.discovery import build
    from googleapiclient.http import MediaIoBaseDownload
except ImportError:
    sys.exit(
        "[ошибка] Установите зависимости:\n"
        "  pip install google-auth google-auth-oauthlib google-auth-httplib2 google-api-python-client"
    )

SCOPES = ["https://www.googleapis.com/auth/drive.readonly"]
AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a", ".flac", ".ogg", ".aac", ".opus", ".wma", ".mp4"}

HERE = Path(__file__).resolve().parent
TOKEN_PATH = HERE / "token.json"
CREDENTIALS_PATH = HERE / "credentials.json"


class GDriveDownloader:
    def __init__(
            self,
            credentials_file: str | Path = CREDENTIALS_PATH,
            token_file: str | Path = TOKEN_PATH,
    ):
        self.credentials_file = Path(credentials_file)
        self.token_file = Path(token_file)
        self.service = self._authenticate()

    def _authenticate(self):
        creds = None
        if self.token_file.exists():
            creds = Credentials.from_authorized_user_file(str(self.token_file), SCOPES)

        if not creds or not creds.valid:
            if creds and creds.expired and creds.refresh_token:
                print("[auth] обновляю токен Google Drive...")
                creds.refresh(Request())
            else:
                if not self.credentials_file.exists():
                    sys.exit(f"[ошибка] Файл credentials.json не найден: {self.credentials_file}")
                print("[auth] открываю браузер для авторизации Google Drive...")
                flow = InstalledAppFlow.from_client_secrets_file(
                    str(self.credentials_file), SCOPES
                )
                creds = flow.run_local_server(port=0)
            self.token_file.write_text(creds.to_json(), encoding="utf-8")
            print(f"[auth] токен сохранён: {self.token_file}")

        return build("drive", "v3", credentials=creds)

    def _list_folder(self, folder_id: str) -> list[dict]:
        """Возвращает все файлы и подпапки в указанной папке."""
        items = []
        page_token = None

        while True:
            query = f"'{folder_id}' in parents and trashed = false"
            response = (
                self.service.files()
                .list(
                    q=query,
                    spaces="drive",
                    fields="nextPageToken, files(id, name, mimeType, size)",
                    pageToken=page_token,
                    includeItemsFromAllDrives=True,
                    supportsAllDrives=True,
                )
                .execute()
            )
            items.extend(response.get("files", []))
            page_token = response.get("nextPageToken")
            if not page_token:
                break

        return items

    def list_audio_files(self, folder_id: str) -> list[dict]:
        """Рекурсивно ищет аудиофайлы во всех подпапках."""
        audio_files = []
        self._scan_recursive(folder_id, audio_files, depth=0)
        print(f"[gdrive] итого найдено аудиофайлов: {len(audio_files)}")
        return audio_files

    def _scan_recursive(self, folder_id: str, audio_files: list, depth: int):
        """Рекурсивно обходит папки и собирает аудиофайлы."""
        indent = "  " * depth
        items = self._list_folder(folder_id)

        subfolders = [i for i in items if i["mimeType"] == "application/vnd.google-apps.folder"]
        files = [i for i in items if i["mimeType"] != "application/vnd.google-apps.folder"]

        print(f"{indent}[gdrive] папка содержит: {len(files)} файлов, {len(subfolders)} подпапок")

        for f in files:
            ext = Path(f["name"]).suffix.lower()
            if ext in AUDIO_EXTENSIONS:
                print(f"{indent}  + {f['name']}")
                audio_files.append(f)

        for subfolder in subfolders:
            print(f"{indent}  📁 подпапка: {subfolder['name']}")
            self._scan_recursive(subfolder["id"], audio_files, depth + 1)

    # [ИЗМЕНЕНО] Добавлены параметры current и total для счётчика
    def download_file(
            self,
            file_id: str,
            file_name: str,
            dest_dir: Path,
            current: int = 0,   # [НОВОЕ] номер текущего файла
            total: int = 0,      # [НОВОЕ] всего файлов
    ) -> Path:
        dest_path = dest_dir / file_name

        if dest_path.exists():
            # [ИЗМЕНЕНО] пропуск тоже показывает счётчик
            counter = f"[{current}/{total}] " if total else ""
            print(f"  [пропуск] {counter}{file_name}")
            return dest_path

        # [ИЗМЕНЕНО] добавлен счётчик [current/total] в строку лога
        counter = f"[{current}/{total}] " if total else ""
        print(f"  [↓] {counter}{file_name} ... ", end="", flush=True)

        request = self.service.files().get_media(
            fileId=file_id,
            supportsAllDrives=True,
        )

        buffer = io.BytesIO()
        downloader = MediaIoBaseDownload(buffer, request)
        done = False
        while not done:
            _, done = downloader.next_chunk()

        dest_path.write_bytes(buffer.getvalue())
        size_kb = dest_path.stat().st_size / 1024
        print(f"OK ({size_kb:.0f} KB)")
        return dest_path

    def download_audio_from_folder(
            self,
            folder_id: str,
            dest_dir: str | Path = "./audio_downloads",
    ) -> list[Path]:
        dest_dir = Path(dest_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)

        print(f"[gdrive] сканирую папку (рекурсивно)...")
        audio_files = self.list_audio_files(folder_id)

        if not audio_files:
            print("[gdrive] аудиофайлов не найдено.")
            return []

        total = len(audio_files)
        print(f"\n[gdrive] начинаю скачивание {total} файлов...")
        downloaded = []
        # [ИЗМЕНЕНО] передаём current и total в download_file()
        for i, f in enumerate(audio_files, 1):
            try:
                path = self.download_file(f["id"], f["name"], dest_dir, current=i, total=total)
                downloaded.append(path)
            except Exception as e:
                print(f"  [ошибка] {f['name']}: {e}")

        return downloaded
