"""Validation for caller-supplied names used as filesystem path segments.

Request data (task names, model versions, partitions, request IDs) is routinely
joined onto a storage root. Untrusted values such as ``../../etc/passwd`` would
escape that root and let a keyed caller read arbitrary ``*.csv`` files or load
arbitrary ``*.bundle`` files through ``joblib``. Every such join goes through
:func:`safe_segment` or :func:`contained_path`; both raise :class:`UnsafeName`,
which the API maps to HTTP 400.
"""

from pathlib import Path

_SEPARATORS = ("/", "\\", "\x00")


class UnsafeName(ValueError):
    """Raised when a caller-supplied name cannot be used as a path segment."""


def safe_segment(value, field="name"):
    """Return ``value`` if it is a single, non-traversing path segment.

    Accepts any character except path separators and NUL, so legitimately odd
    names (spaces, unicode, dots inside a name) keep working while ``.``,
    ``..`` and separator-bearing values are rejected.
    """
    if not isinstance(value, str) or not value.strip():
        raise UnsafeName(f"{field} must be a non-empty string")
    if any(character in value for character in _SEPARATORS):
        raise UnsafeName(f"{field} must not contain path separators")
    if any(ord(character) < 32 or ord(character) == 127 for character in value):
        raise UnsafeName(f"{field} must not contain control characters")
    if value in (".", "..") or value.startswith(".."):
        raise UnsafeName(f"{field} must not be a relative path component")
    return value


def normalize_label(value, field="label", max_length=80):
    """Return a cleaned, stored human label, or ``None`` to fall back to an auto name.

    Labels never touch the filesystem, so they may contain spaces and punctuation,
    but they are persisted to JSON job records and rendered in the UI: control
    characters are rejected and the length is bounded. ``None`` and blank strings
    mean "no custom name" and clear a previously set label.
    """
    if value is None:
        return None
    if not isinstance(value, str):
        raise UnsafeName(f"{field} must be a string")
    cleaned = value.strip()
    if not cleaned:
        return None
    if len(cleaned) > max_length:
        raise UnsafeName(f"{field} must be at most {max_length} characters")
    if any(ord(character) < 32 or ord(character) == 127 for character in cleaned):
        raise UnsafeName(f"{field} must not contain control characters")
    return cleaned


def contained_path(root, segment, suffix="", field="path segment"):
    """Join ``segment`` under ``root`` and prove the result cannot escape it.

    Defense in depth on top of :func:`safe_segment`: even if a segment slips
    validation, the resolved target must remain inside ``root``. The returned
    path is un-resolved so callers keep their existing path arithmetic and
    error messages.
    """
    segment = safe_segment(segment, field)
    root_path = Path(root)
    candidate = root_path / (segment + suffix)
    root_resolved = root_path.resolve()
    resolved = candidate.resolve()
    if resolved != root_resolved and root_resolved not in resolved.parents:
        raise UnsafeName(f"path segment escapes its root: {segment!r}")
    return candidate
