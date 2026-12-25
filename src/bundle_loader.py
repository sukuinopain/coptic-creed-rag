"""Auto-bootstrap loader for the Coptic Creed RAG v2.0 ChromaDB + corpus release bundle.

Designed for ephemeral cloud deployments (such as Hugging Face Spaces):
- Fast no-op when ``chroma_db/chroma.sqlite3``, ``data/processed/corpus.jsonl``, and
  ``data/processed/parents.jsonl`` are already present locally.
- Otherwise downloads the zip bundle from ``COPTIC_RAG_BUNDLE_URL`` (defaulting to the
  GitHub Release v2.0 asset), validates every archive member against zip-slip traversal,
  extracts atomically via a staging directory, and writes a ready marker so partial
  downloads can never corrupt the vector index.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import requests

DEFAULT_BUNDLE_URL = (
    "https://github.com/sukuinopain/coptic-creed-rag/"
    "releases/download/v2.0/coptic-creed-v2.0-bundle.zip"
)
BUNDLE_URL_ENV_VAR = "COPTIC_RAG_BUNDLE_URL"
MARKER_REL_PATH = Path("data/processed/.bundle_ready.json")
ALLOWED_TOP_LEVEL_PREFIXES: tuple[str, ...] = ("chroma_db/", "data/processed/")
REQUIRED_REL_PATHS: tuple[Path, ...] = (
    Path("chroma_db/chroma.sqlite3"),
    Path("data/processed/corpus.jsonl"),
    Path("data/processed/parents.jsonl"),
)


class BundleError(RuntimeError):
    """Raised when downloading, validating, or extracting the RAG index bundle fails."""


@dataclass(frozen=True)
class BundleStatus:
    """Outcome reported by ``ensure_bundle_ready``."""

    ready: bool
    downloaded: bool
    source_url: str
    file_count: int = 0
    message: str = ""


def is_bundle_present(base_dir: Path = Path(".")) -> bool:
    """Return True when all required index and processed corpus files exist and are non-empty."""
    root = Path(base_dir)
    for rel_path in REQUIRED_REL_PATHS:
        target = root / rel_path
        if not target.is_file() or target.stat().st_size == 0:
            return False
    return True


def _validate_zip_member_path(member_name: str, target_root: Path) -> Path:
    """Validate one zip member name against zip-slip, absolute paths, and disallowed roots."""
    normalized = member_name.replace("\\", "/")
    if not normalized or normalized.startswith("/"):
        raise BundleError(f"Unsafe absolute path in bundle archive: {member_name!r}")

    # Reject Windows drive prefixes (e.g. 'C:/...') and traversal segments ('..').
    parts = [p for p in normalized.split("/") if p]
    if not parts:
        raise BundleError(f"Empty member path in bundle archive: {member_name!r}")
    if any(p == ".." for p in parts) or ":" in parts[0]:
        raise BundleError(f"Unsafe path traversal detected in bundle archive: {member_name!r}")

    if not any(
        normalized == prefix.rstrip("/") or normalized.startswith(prefix)
        for prefix in ALLOWED_TOP_LEVEL_PREFIXES
    ):
        raise BundleError(
            f"Disallowed archive entry outside chroma_db/ or data/processed/: {member_name!r}"
        )

    resolved_root = target_root.resolve()
    resolved_target = (resolved_root / normalized).resolve()
    try:
        resolved_target.relative_to(resolved_root)
    except ValueError as exc:
        raise BundleError(
            f"Zip-slip escape attempt blocked for archive entry: {member_name!r}"
        ) from exc

    return resolved_target


def safe_extract_bundle(zip_path: Path, target_dir: Path) -> int:
    """Safely validate and extract a bundle zip into ``target_dir`` (atomic staging)."""
    target_root = Path(target_dir).resolve()
    if not zipfile.is_zipfile(zip_path):
        raise BundleError(f"Downloaded bundle is not a valid zip archive: {zip_path}")

    staging_dir = Path(tempfile.mkdtemp(prefix="coptic_bundle_stage_", dir=str(target_root)))
    extracted_files = 0
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            members = zf.infolist()
            if not members:
                raise BundleError("Bundle zip archive is empty.")

            # Pre-validate EVERY entry before extracting a single byte.
            validated: list[tuple[zipfile.ZipInfo, Path]] = []
            for info in members:
                dest_path = _validate_zip_member_path(info.filename, staging_dir)
                validated.append((info, dest_path))

            for info, dest_path in validated:
                if info.is_dir():
                    dest_path.mkdir(parents=True, exist_ok=True)
                    continue
                dest_path.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info, "r") as src_fh, dest_path.open("wb") as dst_fh:
                    shutil.copyfileobj(src_fh, dst_fh, length=1024 * 1024)
                extracted_files += 1

        if not is_bundle_present(staging_dir):
            missing = [
                str(rel)
                for rel in REQUIRED_REL_PATHS
                if not (staging_dir / rel).is_file() or (staging_dir / rel).stat().st_size == 0
            ]
            raise BundleError(
                "Bundle zip extracted cleanly but is missing required artifacts: "
                + ", ".join(missing)
            )

        # Promote validated chroma_db/ and data/processed/ into target_root.
        staged_chroma = staging_dir / "chroma_db"
        dest_chroma = target_root / "chroma_db"
        if dest_chroma.exists():
            shutil.rmtree(dest_chroma)
        shutil.move(str(staged_chroma), str(dest_chroma))

        staged_processed = staging_dir / "data" / "processed"
        dest_processed = target_root / "data" / "processed"
        dest_processed.parent.mkdir(parents=True, exist_ok=True)
        if dest_processed.exists():
            shutil.rmtree(dest_processed)
        shutil.move(str(staged_processed), str(dest_processed))

        return extracted_files
    finally:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)


def _download_file(url: str, dest_path: Path, *, timeout: int = 180) -> None:
    """Stream-download a remote zip archive cleanly into ``dest_path``."""
    try:
        with requests.get(
            url,
            stream=True,
            timeout=timeout,
            allow_redirects=True,
            headers={"User-Agent": "CopticCreedRAG-BundleLoader/2.0"},
        ) as resp:
            resp.raise_for_status()
            with dest_path.open("wb") as fh:
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        fh.write(chunk)
    except requests.RequestException as exc:
        raise BundleError(f"Failed to download RAG index bundle from {url}: {exc}") from exc


def ensure_bundle_ready(
    base_dir: Path = Path("."),
    *,
    bundle_url: str | None = None,
    timeout: int = 180,
) -> BundleStatus:
    """Ensure ChromaDB and processed corpus files exist locally, downloading if missing."""
    root = Path(base_dir).resolve()
    resolved_url = (
        bundle_url
        or os.getenv(BUNDLE_URL_ENV_VAR, "").strip()
        or DEFAULT_BUNDLE_URL
    )

    if is_bundle_present(root):
        return BundleStatus(
            ready=True,
            downloaded=False,
            source_url=resolved_url,
            message="Local ChromaDB index and processed corpus already present.",
        )

    root.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix="coptic_bundle_dl_", dir=str(root)))
    zip_part = tmp_dir / "bundle.zip.part"
    try:
        _download_file(resolved_url, zip_part, timeout=timeout)
        file_count = safe_extract_bundle(zip_part, root)
        marker_path = root / MARKER_REL_PATH
        marker_payload = {
            "ready": True,
            "source_url": resolved_url,
            "file_count": file_count,
            "extracted_at": datetime.now(timezone.utc).isoformat(),
        }
        marker_path.write_text(
            json.dumps(marker_payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return BundleStatus(
            ready=True,
            downloaded=True,
            source_url=resolved_url,
            file_count=file_count,
            message=f"Downloaded and extracted {file_count} bundle files.",
        )
    finally:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)
