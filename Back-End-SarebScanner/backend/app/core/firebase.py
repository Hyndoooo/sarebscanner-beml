import json
import os
from pathlib import Path

import firebase_admin
from dotenv import load_dotenv
from firebase_admin import credentials

BACKEND_DIR = Path(__file__).resolve().parents[2]
load_dotenv()
load_dotenv(BACKEND_DIR / ".env")


def _is_service_account_file(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(data, dict) and data.get("type") == "service_account"


def resolve_service_account_path() -> Path | None:
    """Mengembalikan path service account JSON jika tersedia dan valid."""
    configured = os.getenv("GOOGLE_APPLICATION_CREDENTIALS")
    candidates: list[Path] = []

    if configured:
        raw_path = Path(configured)
        if raw_path.is_absolute():
            candidates.append(raw_path)
        else:
            candidates.append(Path.cwd() / raw_path)
            candidates.append(BACKEND_DIR / raw_path)

    candidates.append(BACKEND_DIR / "credentials" / "firebase-service-account.json")

    for candidate in candidates:
        if _is_service_account_file(candidate):
            return candidate.resolve()

    return None


def get_firebase_project_id() -> str | None:
    """Mengambil Firebase Project ID dari env, service account, atau google-services.json."""
    project_id = os.getenv("FIREBASE_PROJECT_ID") or os.getenv("GOOGLE_CLOUD_PROJECT")
    if project_id:
        return project_id.strip()

    sa_path = resolve_service_account_path()
    if sa_path is not None:
        try:
            data = json.loads(sa_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("project_id"):
                return str(data["project_id"]).strip()
        except (OSError, ValueError):
            pass

    google_services_path = BACKEND_DIR / "credentials" / "google-services.json"
    if google_services_path.is_file():
        try:
            data = json.loads(google_services_path.read_text(encoding="utf-8"))
            pid = data.get("project_info", {}).get("project_id")
            if pid:
                return str(pid).strip()
        except (OSError, ValueError):
            pass

    return None


def has_service_account_credentials() -> bool:
    return resolve_service_account_path() is not None


def get_firebase_app() -> firebase_admin.App:
    try:
        return firebase_admin.get_app()
    except ValueError:
        project_id = get_firebase_project_id()
        options = {"projectId": project_id} if project_id else None
        sa_path = resolve_service_account_path()

        if sa_path is not None:
            cred = credentials.Certificate(str(sa_path))
            return firebase_admin.initialize_app(credential=cred, options=options)

        # Hindari path GOOGLE_APPLICATION_CREDENTIALS yang menunjuk file tidak ada
        configured = os.getenv("GOOGLE_APPLICATION_CREDENTIALS")
        if configured and not Path(configured).is_file():
            raise RuntimeError(
                f"File service account tidak ditemukan: {configured}"
            )

        return firebase_admin.initialize_app(
            credential=credentials.ApplicationDefault(),
            options=options,
        )
