"""Package ChromaDB + processed corpus/parents into a portable release bundle zip.

Produces ``dist/coptic-creed-v2.0-bundle.zip`` containing:
- ``chroma_db/`` (persistent SQLite + HNSW index)
- ``data/processed/corpus.jsonl``
- ``data/processed/parents.jsonl``

Usage:
    python scripts/package_bundle.py
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import zipfile
from pathlib import Path

DEFAULT_CHROMA_DIR = Path("chroma_db")
DEFAULT_CORPUS_PATH = Path("data/processed/corpus.jsonl")
DEFAULT_PARENTS_PATH = Path("data/processed/parents.jsonl")
DEFAULT_OUTPUT_ZIP = Path("dist/coptic-creed-v2.0-bundle.zip")


def _configure_stdio() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")


def validate_bundle_inputs(
    *,
    chroma_dir: Path,
    corpus_path: Path,
    parents_path: Path,
) -> list[tuple[Path, str]]:
    """Verify all required bundle artifacts exist and return ``(disk_path, arcname)`` pairs."""
    missing: list[str] = []
    chroma_sqlite = chroma_dir / "chroma.sqlite3"
    if not chroma_dir.is_dir() or not chroma_sqlite.is_file() or chroma_sqlite.stat().st_size == 0:
        missing.append(str(chroma_sqlite))
    if not corpus_path.is_file() or corpus_path.stat().st_size == 0:
        missing.append(str(corpus_path))
    if not parents_path.is_file() or parents_path.stat().st_size == 0:
        missing.append(str(parents_path))

    if missing:
        raise FileNotFoundError(
            "Cannot build index bundle — missing or empty required artifact(s): "
            + ", ".join(missing)
        )

    entries: list[tuple[Path, str]] = []
    for file_path in sorted(chroma_dir.rglob("*")):
        if not file_path.is_file():
            continue
        if "__pycache__" in file_path.parts or file_path.suffix.lower() == ".pyc":
            continue
        rel = file_path.relative_to(chroma_dir).as_posix()
        entries.append((file_path, f"chroma_db/{rel}"))

    entries.append((corpus_path, "data/processed/corpus.jsonl"))
    entries.append((parents_path, "data/processed/parents.jsonl"))
    return entries


def package_bundle(
    *,
    chroma_dir: Path = DEFAULT_CHROMA_DIR,
    corpus_path: Path = DEFAULT_CORPUS_PATH,
    parents_path: Path = DEFAULT_PARENTS_PATH,
    output_zip: Path = DEFAULT_OUTPUT_ZIP,
) -> dict[str, object]:
    """Package ChromaDB + corpus + parents into ``output_zip`` and return bundle stats."""
    entries = validate_bundle_inputs(
        chroma_dir=chroma_dir,
        corpus_path=corpus_path,
        parents_path=parents_path,
    )
    output_zip.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = output_zip.with_suffix(".zip.part")

    uncompressed_bytes = 0
    try:
        with zipfile.ZipFile(
            tmp_zip,
            mode="w",
            compression=zipfile.ZIP_DEFLATED,
            compresslevel=6,
        ) as zf:
            for disk_path, arcname in entries:
                uncompressed_bytes += disk_path.stat().st_size
                zf.write(disk_path, arcname=arcname)
        tmp_zip.replace(output_zip)
    finally:
        if tmp_zip.exists():
            tmp_zip.unlink()

    sha256 = hashlib.sha256()
    with output_zip.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            sha256.update(block)

    zip_bytes = output_zip.stat().st_size
    return {
        "output_zip": str(output_zip),
        "file_count": len(entries),
        "uncompressed_mb": round(uncompressed_bytes / (1024 * 1024), 2),
        "zip_mb": round(zip_bytes / (1024 * 1024), 2),
        "sha256": sha256.hexdigest(),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Package chroma_db/, corpus.jsonl, and parents.jsonl into a release zip.",
    )
    parser.add_argument("--chroma-dir", type=Path, default=DEFAULT_CHROMA_DIR)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS_PATH)
    parser.add_argument("--parents", type=Path, default=DEFAULT_PARENTS_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_ZIP)
    return parser


def main(argv: list[str] | None = None) -> int:
    _configure_stdio()
    args = build_arg_parser().parse_args(argv)
    stats = package_bundle(
        chroma_dir=args.chroma_dir,
        corpus_path=args.corpus,
        parents_path=args.parents,
        output_zip=args.output,
    )
    print(f"Created index bundle : {stats['output_zip']}")
    print(f"Files packaged       : {stats['file_count']}")
    print(
        f"Size                 : {stats['zip_mb']:.2f} MB "
        f"(uncompressed {stats['uncompressed_mb']:.2f} MB)"
    )
    print(f"SHA-256              : {stats['sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
