"""Filesystem rules shared by file tools, saved workspaces and the model library."""
import os
from pathlib import Path, PureWindowsPath


def relative_path(path: Path) -> bool:
    if path.anchor or '..' in path.parts:
        return False
    if isinstance(path, PureWindowsPath):
        # Exclude device aliases, alternate streams, and Win32 path normalization.
        return all(not p.endswith((' ', '.')) and ':' not in p and
                   not PureWindowsPath(p).is_reserved() for p in path.parts)
    return True


def link(path: Path) -> bool:
    return path.is_symlink() or (os.name == 'nt' and path.is_junction())
