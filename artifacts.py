"""Bounded file transfer within a single trusted job workspace (macOS/Linux)."""

import heapq
import os
import secrets
import stat
import unicodedata
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path


MAX_FILE_BYTES = 8 * 1024 * 1024
INPUT_TYPES = {".txt", ".md", ".csv", ".pdf", ".png", ".jpg", ".jpeg", ".webp"}
OUTPUT_TYPES = INPUT_TYPES | {".json"}
MAX_OUTPUTS = 64


class ArtifactError(ValueError):
    """A short diagnostic suitable for returning to the job's owner."""


@dataclass(frozen=True)
class Attachment:
    file_id: str = field(repr=False)
    name: str
    size: int | None
    mime_type: str


def checked_name(name: str) -> str:
    # Refuse rather than silently rewriting two different names to one.
    if (not isinstance(name, str) or not name or name != name.strip()
            or name.startswith(".") or "/" in name or "\\" in name or ":" in name
            or any(unicodedata.category(c).startswith("C") for c in name)
            or len(name.encode("utf-8")) > 180):
        raise ArtifactError("Use a plain filename, not a path.")
    return name


def check_size(size: int | None):
    if size is not None and (type(size) is not int or not 0 <= size <= MAX_FILE_BYTES):
        raise ArtifactError("File exceeds the 8 MiB limit or has an invalid size.")


def check_input(attachment: Attachment):
    ext = Path(checked_name(attachment.name)).suffix.lower()
    if ext not in INPUT_TYPES:
        raise ArtifactError("Supported inputs: TXT, Markdown, CSV, PDF, JPEG, PNG, WebP.")
    check_size(attachment.size)
    if not isinstance(attachment.file_id, str) or not 0 < len(attachment.file_id) <= 1024:
        raise ArtifactError("Missing or invalid Telegram file ID.")


@contextmanager
def _directory(workspace: Path, subdir: str, create=False):
    # The caller supplies the workspace from its owner-checked job store, not
    # from the message. Pin both directory entries across the whole transfer.
    workspace = Path(workspace).absolute()
    if ".." in workspace.parts:
        raise ArtifactError("Invalid job workspace.")
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    # JobStore already resolves its trusted state root at startup. Walk the
    # canonical tree without following links at *any* level, not just inputs/.
    root = os.open(workspace.anchor, flags)
    try:
        for component in workspace.parts[1:]:
            child = os.open(component, flags, dir_fd=root)
            os.close(root)
            root = child
        if create:
            try:
                os.mkdir(subdir, 0o700, dir_fd=root)
            except FileExistsError:
                pass
        directory = os.open(subdir, flags, dir_fd=root)
        try:
            yield directory
        finally:
            os.close(directory)
    finally:
        os.close(root)


def save_input(workspace: Path, attachment: Attachment, chunks):
    """Commit a complete download without replacing a pre-existing input."""
    check_input(attachment)
    try:
        with _directory(workspace, "inputs", create=True) as directory:
            temp = f".download-{secrets.token_hex(16)}"
            fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=directory)
            try:
                received = 0
                with os.fdopen(fd, "wb") as out:
                    for chunk in chunks:
                        received += len(chunk)
                        check_size(received)
                        out.write(chunk)
                if attachment.size is not None and received != attachment.size:
                    raise ArtifactError("Incomplete download: file size changed.")
                os.link(temp, attachment.name, src_dir_fd=directory, dst_dir_fd=directory,
                        follow_symlinks=False)
            finally:
                os.unlink(temp, dir_fd=directory)
    except FileExistsError:
        raise ArtifactError("An input with that filename already exists.") from None
    except OSError:
        raise ArtifactError("Cannot save this file in the job's inputs.") from None
    return attachment.name


def _output_name(name: str):
    checked_name(name)
    if Path(name).suffix.lower() not in OUTPUT_TYPES:
        raise ArtifactError("Unsupported output file type.")


def _check_output(info):
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise ArtifactError("Only regular job outputs without extra links can be sent.")
    check_size(info.st_size)


def list_outputs(workspace: Path) -> list[str]:
    """List up to 64 transferable output names, without reading their contents."""
    def names(entries):
        for entry in entries:
            try:
                _output_name(entry.name)
                _check_output(entry.stat(follow_symlinks=False))
            except (ArtifactError, OSError):
                continue
            yield entry.name

    try:
        with _directory(workspace, "outputs") as directory, os.scandir(directory) as entries:
            return heapq.nsmallest(MAX_OUTPUTS, names(entries))
    except (OSError, ArtifactError):
        return []


def read_output(workspace: Path, name: str) -> bytes:
    """Snapshot a small regular output, never a link, FIFO or sibling file."""
    _output_name(name)
    try:
        with _directory(workspace, "outputs") as directory:
            fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
            try:
                _check_output(os.fstat(fd))
                with os.fdopen(fd, "rb", closefd=False) as source:
                    data = source.read(MAX_FILE_BYTES + 1)
                    check_size(len(data))
                    return data
            finally:
                os.close(fd)
    except OSError:
        raise ArtifactError("Output file not found or not safe to open.") from None
