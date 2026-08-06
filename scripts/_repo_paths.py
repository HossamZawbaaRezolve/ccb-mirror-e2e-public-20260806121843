"""Put ``src/`` and ``scripts/`` on ``sys.path`` for CLI tools in ``scripts/``."""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

for _sub in ("src", "scripts"):
    _p = str(PROJECT_ROOT / _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)


def subprocess_env(*, extra: dict[str, str] | None = None) -> dict[str, str]:
    """Return a child-process env with ``scripts/`` and ``src/`` on ``PYTHONPATH``."""
    env = os.environ.copy()
    if extra:
        env.update(extra)
    prepend = os.pathsep.join((str(PROJECT_ROOT / "scripts"), str(PROJECT_ROOT / "src")))
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = prepend if not existing else f"{prepend}{os.pathsep}{existing}"
    return env

# Repo-relative suffixes used when *path* is outside *project_root* but still
# lives under a clone (e.g. custom --root on a symlinked artifacts tree).
_REPO_PATH_ANCHORS: tuple[str, ...] = ("dvc-data", "docs", "scripts", "src", "tests", "tools")


def _git_root_from(path: Path) -> Path | None:
    """Return the nearest ancestor of *path* that contains a ``.git`` directory."""
    for parent in (path, *path.parents):
        if (parent / ".git").exists():
            return parent
    return None


def _external_path_tail(parts: tuple[str, ...]) -> str:
    """Placeholder for paths with no repo anchor — never emit drive or temp segments."""
    return "external/untracked"


def repo_relative_path(path: Path | str, *, project_root: Path | None = None) -> str:
    """Return a portable repo-relative path (forward slashes).

    1. Prefer ``path`` relative to *project_root* (or ``PROJECT_ROOT``).
    2. Else relative to the git root discovered from *path* (handles mis-set roots).
    3. Else suffix from a known repo anchor (``dvc-data``, ``docs``, …).
    4. Else ``external/untracked`` — no drive letters or machine-specific segments.
    """
    base = (project_root or PROJECT_ROOT).resolve()
    candidate = Path(path).resolve()
    try:
        return candidate.relative_to(base).as_posix()
    except ValueError:
        pass

    git_root = _git_root_from(candidate)
    if git_root is not None:
        try:
            return candidate.relative_to(git_root.resolve()).as_posix()
        except ValueError:
            pass

    parts = candidate.parts
    for anchor in _REPO_PATH_ANCHORS:
        if anchor in parts:
            idx = parts.index(anchor)
            return "/".join(parts[idx:])

    return _external_path_tail(parts)


# Patterns that must not appear in committed saturation deliverables.
_NON_PORTABLE_PATH_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"[A-Za-z]:[\\/]"),  # Windows drive letters
    re.compile(r"\\\\[^\s\\]+\\"),  # UNC paths
    re.compile(r"/Users/"),
    re.compile(r"/home/"),
    re.compile(r"AppData(?:[/\\]|\\)", re.I),
    re.compile(r"pytest-of-|[/\\]Temp[/\\]pytest-", re.I),
)


def find_non_portable_paths(text: str) -> list[str]:
    """Return distinct substrings that look like machine-local paths."""
    found: list[str] = []
    seen: set[str] = set()
    for pattern in _NON_PORTABLE_PATH_PATTERNS:
        for match in pattern.finditer(text):
            snippet = match.group(0)
            if snippet not in seen:
                seen.add(snippet)
                found.append(snippet)
    return found
