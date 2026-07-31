

from __future__ import annotations

import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".docx"}
CONTEXT_CHARS = 80


def _normalize_extension(extension: str | None) -> str | None:

    if extension is None:
        return None
    ext = extension.strip().lower()
    if not ext:
        return None
    return ext if ext.startswith(".") else f".{ext}"


def _file_metadata(filepath: Path) -> dict[str, Any]:
    """Build metadata dict for a file."""
    stat = filepath.stat()
    modified = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc)
    return {
        "name": filepath.name,
        "path": str(filepath.resolve()),
        "size_bytes": stat.st_size,
        "modified_date": modified.isoformat(),
        "extension": filepath.suffix.lower(),
    }


def _extract_text_txt(filepath: Path) -> str:
    return filepath.read_text(encoding="utf-8", errors="replace")


def _extract_text_docx(filepath: Path) -> str:
    try:
        from docx import Document
    except ImportError as exc:
        raise ImportError(
            "python-docx is required to read DOCX files. Install with: pip install python-docx"
        ) from exc

    document = Document(str(filepath))
    paragraphs = [p.text.strip() for p in document.paragraphs if p.text.strip()]
    return "\n".join(paragraphs)


def _extract_text_pdf(filepath: Path) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise ImportError(
            "pypdf is required to read PDF files. Install with: pip install pypdf"
        ) from exc

    reader = PdfReader(str(filepath))
    pages = []
    for page in reader.pages:
        text = page.extract_text()
        if text:
            pages.append(text.strip())
    return "\n\n".join(pages)


def _extract_text(filepath: Path) -> str:
    """Extract text content based on file extension."""
    ext = filepath.suffix.lower()
    if ext == ".txt":
        return _extract_text_txt(filepath)
    if ext == ".docx":
        return _extract_text_docx(filepath)
    if ext == ".pdf":
        return _extract_text_pdf(filepath)
    raise ValueError(f"Unsupported file type: {ext}. Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}")


def read_file(filepath: str) -> dict[str, Any]:
    """
    Read a resume file (PDF, TXT, DOCX) and return content with metadata.

    Args:
        filepath: Path to the file to read.

    Returns:
        Dict with success flag, content, metadata, and optional error message.
    """
    try:
        path = Path(filepath)
        if not path.exists():
            return {
                "success": False,
                "error": f"File not found: {filepath}",
                "content": None,
                "metadata": None,
            }
        if not path.is_file():
            return {
                "success": False,
                "error": f"Path is not a file: {filepath}",
                "content": None,
                "metadata": None,
            }

        ext = path.suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            return {
                "success": False,
                "error": (
                    f"Unsupported file type '{ext}'. "
                    f"Supported types: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
                ),
                "content": None,
                "metadata": _file_metadata(path),
            }

        content = _extract_text(path)
        metadata = _file_metadata(path)
        metadata["character_count"] = len(content)
        metadata["line_count"] = content.count("\n") + (1 if content else 0)

        return {
            "success": True,
            "content": content,
            "metadata": metadata,
            "error": None,
        }
    except Exception as exc:
        return {
            "success": False,
            "error": str(exc),
            "content": None,
            "metadata": None,
        }


def list_files(directory: str, extension: str | None = None) -> list[dict[str, Any]]:
    """
    List files in a directory, optionally filtered by extension.

    Args:
        directory: Directory path to scan.
        extension: Optional extension filter (e.g., '.pdf', 'txt').

    Returns:
        List of file metadata dicts sorted by name.
    """
    try:
        dir_path = Path(directory)
        if not dir_path.exists():
            return [{"error": f"Directory not found: {directory}"}]
        if not dir_path.is_dir():
            return [{"error": f"Path is not a directory: {directory}"}]

        ext_filter = _normalize_extension(extension)
        results: list[dict[str, Any]] = []

        for entry in sorted(dir_path.iterdir()):
            if not entry.is_file():
                continue
            if ext_filter and entry.suffix.lower() != ext_filter:
                continue
            results.append(_file_metadata(entry))

        return results
    except Exception as exc:
        return [{"error": str(exc)}]


def write_file(filepath: str, content: str) -> dict[str, Any]:
    """
    Write content to a file, creating parent directories if needed.

    Args:
        filepath: Destination file path.
        content: Text content to write.

    Returns:
        Dict with success flag, path, bytes written, and optional error.
    """
    try:
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")

        return {
            "success": True,
            "filepath": str(path.resolve()),
            "bytes_written": len(content.encode("utf-8")),
            "error": None,
        }
    except Exception as exc:
        return {
            "success": False,
            "filepath": filepath,
            "bytes_written": 0,
            "error": str(exc),
        }


def search_in_file(filepath: str, keyword: str) -> dict[str, Any]:
    """
    Search for a keyword in file content (case-insensitive).

    Args:
        filepath: Path to the file to search.
        keyword: Keyword or phrase to find.

    Returns:
        Dict with matches including surrounding context text.
    """
    try:
        if not keyword or not keyword.strip():
            return {
                "success": False,
                "error": "Keyword cannot be empty",
                "filepath": filepath,
                "keyword": keyword,
                "match_count": 0,
                "matches": [],
            }

        read_result = read_file(filepath)
        if not read_result["success"]:
            return {
                "success": False,
                "error": read_result["error"],
                "filepath": filepath,
                "keyword": keyword,
                "match_count": 0,
                "matches": [],
            }

        content = read_result["content"] or ""
        pattern = re.compile(re.escape(keyword.strip()), re.IGNORECASE)
        matches: list[dict[str, Any]] = []

        for match in pattern.finditer(content):
            start, end = match.span()
            context_start = max(0, start - CONTEXT_CHARS)
            context_end = min(len(content), end + CONTEXT_CHARS)
            before = content[context_start:start]
            matched = content[start:end]
            after = content[end:context_end]

            line_number = content[:start].count("\n") + 1

            matches.append(
                {
                    "line_number": line_number,
                    "matched_text": matched,
                    "context": f"...{before}[{matched}]{after}...",
                }
            )

        return {
            "success": True,
            "filepath": filepath,
            "keyword": keyword,
            "match_count": len(matches),
            "matches": matches,
            "error": None,
        }
    except Exception as exc:
        return {
            "success": False,
            "error": str(exc),
            "filepath": filepath,
            "keyword": keyword,
            "match_count": 0,
            "matches": [],
        }
