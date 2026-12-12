from __future__ import annotations

from datetime import datetime
import errno
import json
import os
from pathlib import Path
import time
from typing import Callable
import uuid


_REPLACE_RETRY_DELAYS_SECONDS = (0.01, 0.025, 0.05, 0.1)
_WINDOWS_SHARING_VIOLATIONS = {5, 32}


def _unique_temporary_path(destination: Path) -> Path:
    return destination.with_name(
        f".{destination.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    )


def _is_retryable_replace_error(error: OSError) -> bool:
    if isinstance(error, PermissionError):
        return True
    if getattr(error, "winerror", None) in _WINDOWS_SHARING_VIOLATIONS:
        return True
    return error.errno in {errno.EACCES, errno.EBUSY, errno.EPERM}


def _replace_with_retry(temporary: Path, destination: Path) -> None:
    for attempt in range(len(_REPLACE_RETRY_DELAYS_SECONDS) + 1):
        try:
            os.replace(temporary, destination)
            return
        except OSError as error:
            if (
                attempt >= len(_REPLACE_RETRY_DELAYS_SECONDS)
                or not _is_retryable_replace_error(error)
            ):
                raise
            time.sleep(_REPLACE_RETRY_DELAYS_SECONDS[attempt])


def _fsync_parent_directory(path: Path) -> None:
    descriptor: int | None = None
    try:
        descriptor = os.open(path.parent, os.O_RDONLY)
        os.fsync(descriptor)
    except OSError:
        # Windows generally cannot open a directory for fsync. The file itself
        # is still flushed before replace, so directory syncing is best-effort.
        return
    finally:
        if descriptor is not None:
            os.close(descriptor)


def atomic_write_text(
    path: str | Path,
    value: str,
    *,
    encoding: str = "utf-8",
    newline: str | None = "\n",
) -> None:
    """Durably replace a text file without exposing a partial destination."""

    destination = Path(path)
    temporary = _unique_temporary_path(destination)
    try:
        with temporary.open(
            "x",
            encoding=encoding,
            newline=newline,
        ) as handle:
            handle.write(value)
            handle.flush()
            os.fsync(handle.fileno())
        _replace_with_retry(temporary, destination)
        _fsync_parent_directory(destination)
    finally:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass


def atomic_write_bytes(path: str | Path, value: bytes) -> None:
    """Durably replace a binary file without exposing a partial destination."""

    destination = Path(path)
    temporary = _unique_temporary_path(destination)
    try:
        with temporary.open("xb") as handle:
            handle.write(value)
            handle.flush()
            os.fsync(handle.fileno())
        _replace_with_retry(temporary, destination)
        _fsync_parent_directory(destination)
    finally:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass


def atomic_create_bytes(path: str | Path, value: bytes) -> bool:
    """Atomically create a binary file without replacing existing data."""

    destination = Path(path)
    temporary = _unique_temporary_path(destination)
    try:
        with temporary.open("xb") as handle:
            handle.write(value)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(temporary, destination)
        except FileExistsError:
            return False
        _fsync_parent_directory(destination)
        return True
    finally:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass


def atomic_replace_prepared_file(
    prepared_path: str | Path,
    path: str | Path,
) -> None:
    """Durably publish a fully prepared file from the destination directory."""

    source = Path(prepared_path)
    destination = Path(path)
    if source == destination:
        raise ValueError("prepared file must differ from destination")
    if source.parent.resolve() != destination.parent.resolve():
        raise ValueError("prepared file must share the destination directory")

    with source.open("r+b") as handle:
        handle.flush()
        os.fsync(handle.fileno())
    _replace_with_retry(source, destination)
    _fsync_parent_directory(destination)


def atomic_publish_prepared_directory(
    prepared_path: str | Path,
    path: str | Path,
) -> None:
    """Publish a complete same-parent directory without replacing a peer."""

    source = Path(prepared_path)
    destination = Path(path)
    if source == destination:
        raise ValueError("prepared directory must differ from destination")
    if source.parent.resolve() != destination.parent.resolve():
        raise ValueError("prepared directory must share the destination parent")
    if not source.is_dir() or source.is_symlink():
        raise ValueError("prepared directory must be a real directory")
    if destination.exists():
        raise FileExistsError(destination)
    _replace_with_retry(source, destination)
    _fsync_parent_directory(destination)


def atomic_write_json(
    path: str | Path,
    value: object,
    *,
    ensure_ascii: bool = False,
    indent: int | None = 2,
    default: Callable[[object], object] | None = str,
) -> None:
    """Serialize completely in memory, then durably replace a JSON file."""

    serialized = json.dumps(
        value,
        ensure_ascii=ensure_ascii,
        indent=indent,
        default=default,
    )
    atomic_write_text(path, serialized, encoding="utf-8", newline="\n")


def quarantine_corrupt_file(
    path: str | Path,
    *,
    reason: str = "invalid",
) -> Path | None:
    """Move an unreadable file aside without replacing prior evidence."""

    source = Path(path)
    if not source.exists():
        return None

    timestamp = datetime.now().astimezone().strftime("%Y%m%d-%H%M%S")
    safe_reason = "".join(
        character if character.isalnum() or character in "-_" else "-"
        for character in reason
    ).strip("-") or "invalid"
    quarantine = source.with_name(
        f"{source.name}.corrupt-{safe_reason}-{timestamp}-{uuid.uuid4().hex[:8]}"
    )
    _replace_with_retry(source, quarantine)
    _fsync_parent_directory(quarantine)
    return quarantine


__all__ = [
    "atomic_create_bytes",
    "atomic_publish_prepared_directory",
    "atomic_write_bytes",
    "atomic_replace_prepared_file",
    "atomic_write_json",
    "atomic_write_text",
    "quarantine_corrupt_file",
]
