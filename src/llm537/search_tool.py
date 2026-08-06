from __future__ import annotations

import json
import os
import re
import threading
import time
from ctypes import wintypes
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator
from contextlib import contextmanager

from txtai import Embeddings

from .catalog_schema import section_body_is_substantive

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _default_index_lock_path() -> Path:
    """Lock file beside the fashion index (or CWD) for cross-process search safety."""
    override = os.getenv("FASHION_INDEX_LOCK_PATH", "").strip()
    if override:
        return Path(override)
    index_path = os.getenv("FASHION_INDEX_PATH", "").strip()
    if index_path:
        return Path(index_path).expanduser().resolve().parent / ".txtai-search.lock"
    return Path.cwd() / ".txtai-search.lock"


def _pid_is_alive(pid: int) -> bool:
    if os.name != "nt":
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        return True

    import ctypes

    process_query_limited_information = 0x1000
    still_active = 259
    error_access_denied = 5
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    kernel32.GetExitCodeProcess.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL
    handle = kernel32.OpenProcess(process_query_limited_information, False, pid)
    if not handle:
        return ctypes.get_last_error() == error_access_denied
    try:
        exit_code = wintypes.DWORD()
        if not kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
            return True
        return exit_code.value == still_active
    finally:
        kernel32.CloseHandle(handle)


@contextmanager
def _interprocess_search_lock(
    lock_path: Path | None = None,
    *,
    timeout_s: float = 600.0,
    poll_s: float = 0.05,
) -> Iterator[None]:
    """Exclusive create-lock so concurrent benchmark processes don't hit SQLite together.

    Threading locks only protect one process; txtai's SQLite index is unsafe across
    processes sharing the same on-disk index path.
    """
    path = lock_path or _default_index_lock_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + timeout_s
    fd: int | None = None
    while True:
        try:
            fd = os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, f"{os.getpid()}\n".encode("ascii"))
            break
        except FileExistsError:
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Timed out after {timeout_s:.0f}s waiting for txtai search lock: {path}"
                )
            # Drop a clearly dead holder (PID gone) so a crashed run cannot stall forever.
            try:
                holder = path.read_text(encoding="utf-8").strip().splitlines()[0]
                pid = int(holder)
            except (OSError, ValueError, IndexError):
                pid = -1
            if pid > 0:
                if not _pid_is_alive(pid):
                    try:
                        path.unlink(missing_ok=True)
                        continue
                    except OSError:
                        pass
            time.sleep(poll_s)
    try:
        yield
    finally:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass


def tokenize(text: str) -> set[str]:
    return {token for token in _TOKEN_RE.findall((text or "").lower()) if len(token) > 1}


def metadata_search_text(payload: dict[str, Any]) -> str:
    """Join structured (+ residual) feed fields so ranking uses current metadata.

    Skips section bodies / raw ``md`` that duplicate features/description/details
    (and jeans ``## Attributes``) already present as structured fields. Empty
    ``**field:**`` marker stubs are ignored so they do not block fallbacks or
    pollute ranking text.
    """
    features = str(payload.get("features") or "").strip()
    description = str(payload.get("description") or "").strip()
    details = str(payload.get("details") or "").strip()
    attributes = payload.get("attributes") or {}
    attribute_text = ""
    if isinstance(attributes, dict):
        attribute_text = " ".join(f"{key} {value}" for key, value in attributes.items())

    covered = {
        name
        for name, present in (
            ("features", features),
            ("description", description),
            ("details", details),
        )
        if present
    }
    if features or description:
        covered.add("attributes")

    sections = payload.get("sections") or {}
    residual_bodies: list[str] = []
    if isinstance(sections, dict):
        for name, body in sections.items():
            text = str(body or "").strip()
            if not section_body_is_substantive(text):
                continue
            if str(name).strip().lower() in covered:
                continue
            residual_bodies.append(text)
    section_text = " ".join(residual_bodies)

    brand = str(payload.get("brand") or "").strip()
    categories = " ".join(str(v) for v in (payload.get("categories") or [])).strip()
    colors = " ".join(str(v) for v in (payload.get("colors") or [])).strip()
    materials = " ".join(str(v) for v in (payload.get("materials") or [])).strip()
    sizes = " ".join(str(v) for v in (payload.get("available_sizes") or [])).strip()
    has_catalog_signal = bool(
        brand
        or categories
        or colors
        or materials
        or sizes
        or features
        or description
        or details
        or attribute_text
        or residual_bodies
    )
    raw_md = ""
    if not has_catalog_signal:
        raw_md = str(payload.get("md") or "").strip()

    parts = [
        str(payload.get("title") or ""),
        brand,
        categories,
        colors,
        materials,
        sizes,
        features,
        description,
        details,
        attribute_text,
        section_text,
        raw_md,
    ]
    return " ".join(parts)


@dataclass
class CatalogSearchTool:
    embeddings: Embeddings
    metadata_by_sku: dict[str, dict[str, Any]]
    # txtai's SQLite-backed index is not safe for concurrent .search() from
    # multiple benchmark model threads sharing one Embeddings instance.
    _search_lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)
    # Cross-process lock path (shared index on disk). None → derive from env.
    index_lock_path: Path | None = field(default=None, repr=False)

    @classmethod
    def from_files(cls, embeddings: Embeddings, metadata_path: Path) -> "CatalogSearchTool":
        with metadata_path.open("r", encoding="utf-8") as stream:
            metadata = json.load(stream)
        return cls(embeddings=embeddings, metadata_by_sku=metadata)

    def search(self, query: str, top_k: int = 10) -> list[dict[str, Any]]:
        # Over-fetch from the vector index, then re-rank with current metadata
        # enrichment (features/details/md/…). That way ranking reflects the
        # latest schema even before embeddings are fully rebuilt.
        fetch_k = max(top_k, min(len(self.metadata_by_sku), top_k * 5))
        with self._search_lock:
            with _interprocess_search_lock(self.index_lock_path):
                raw_results = self.embeddings.search(query, fetch_k)

        query_tokens = tokenize(query)
        scored: list[tuple[float, dict[str, Any]]] = []
        for item in raw_results:
            if isinstance(item, dict):
                sku = str(item.get("id", ""))
                vector_score = float(item.get("score", 0.0))
            else:
                sku = str(item[0])
                vector_score = float(item[1])

            payload = dict(self.metadata_by_sku.get(sku, {}))
            if not payload:
                payload = {"sku": sku}
            overlap = len(query_tokens.intersection(tokenize(metadata_search_text(payload))))
            combined = vector_score + (0.02 * overlap)
            payload.update({"score": round(combined, 6)})
            scored.append((combined, payload))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        results: list[dict[str, Any]] = []
        for rank, (_, payload) in enumerate(scored[:top_k], start=1):
            hit = dict(payload)
            hit["rank"] = rank
            results.append(hit)
        return results
