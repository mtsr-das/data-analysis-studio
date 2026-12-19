"""Upload bounds, API security helpers, and SQLite artifact cleanup."""
from __future__ import annotations

import hmac
import os
import re
from pathlib import Path

MAX_UPLOAD_BYTES = 50 * 1024 * 1024  # 50 MB
ALLOWED_EXTENSIONS = {".csv", ".tsv", ".xlsx", ".xls"}


class UploadLimitError(ValueError):
    """Raised when an uploaded file exceeds size or extension constraints."""


def validate_upload(filename: str, size_bytes: int, max_bytes: int = MAX_UPLOAD_BYTES) -> str:
    safe_name = os.path.basename(filename or "")
    if not safe_name or not re.match(r"^[A-Za-z0-9._-]+$", safe_name):
        raise UploadLimitError("Invalid filename")
    ext = Path(safe_name).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise UploadLimitError(f"Unsupported file extension: {ext}")
    if size_bytes < 0 or size_bytes > max_bytes:
        raise UploadLimitError(f"Upload size {size_bytes} exceeds limit {max_bytes}")
    return safe_name


def verify_api_key(provided: str | None, expected: str | None) -> bool:
    if not provided or not expected:
        return False
    return hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8"))


def cleanup_sqlite_artifacts(directory: Path) -> list[str]:
    removed: list[str] = []
    if not directory.exists():
        return removed
    for p in directory.glob("*.db*"):
        if p.is_file():
            p.unlink()
            removed.append(p.name)
    return removed
