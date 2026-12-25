"""Standalone GPU/Colab-friendly ChromaDB index builder and zip exporter.

Usage (local CPU/GPU or Google Colab T4/L4/A100):
    python scripts/build_index_gpu.py \\
        --corpus data/processed/corpus.jsonl \\
        --output-dir chroma_db \\
        --device auto \\
        --batch-size 128 \\
        --progress \\
        --zip-out chroma_db.zip

IMPORTANT FOR COLAB EXPORT:
Match the local project's ``chromadb`` version (currently ``chromadb==1.5.9`` and
``sentence-transformers==6.3.0``) when installing dependencies on Colab so the
exported ``chroma_db/`` SQLite directory drops directly into Windows with zero
schema mismatch:
    pip install chromadb==1.5.9 sentence-transformers==6.3.0 rank-bm25
"""

from __future__ import annotations

import argparse
import sys
import time
import zipfile
from pathlib import Path

# Allow invoking directly as `python scripts/build_index_gpu.py` from repo root or Colab.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.preprocess import DEFAULT_OUTPUT_PATH as DEFAULT_CORPUS_PATH  # noqa: E402
from src.preprocess import configure_stdio_utf8  # noqa: E402
from src.retriever import (  # noqa: E402
    DEFAULT_CHROMA_DIR,
    DEFAULT_COLLECTION_NAME,
    DEFAULT_EMBEDDING_MODEL,
    HybridRetriever,
    resolve_torch_device,
)

RECOMMENDED_CHROMADB_VERSION = "1.5.9"
RECOMMENDED_SENTENCE_TRANSFORMERS_VERSION = "6.3.0"


def print_runtime_versions(resolved_device: str) -> None:
    """Print exact package and CUDA versions to guarantee Colab <-> Windows compatibility."""
    import chromadb
    import sentence_transformers

    torch_info = "not installed"
    try:
        import torch

        cuda_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU-only"
        torch_info = f"{torch.__version__} (cuda={torch.cuda.is_available()}, device={cuda_name})"
    except Exception:  # noqa: BLE001
        pass

    print("=" * 78)
    print("COPTIC CREED RAG — GPU / COLAB INDEX BUILDER")
    print(f"  Python                : {sys.version.split()[0]}")
    print(f"  PyTorch               : {torch_info}")
    print(f"  Resolved device       : {resolved_device}")
    print(
        f"  chromadb              : {chromadb.__version__} "
        f"(recommended local match: {RECOMMENDED_CHROMADB_VERSION})"
    )
    print(
        f"  sentence-transformers : {sentence_transformers.__version__} "
        f"(recommended local match: {RECOMMENDED_SENTENCE_TRANSFORMERS_VERSION})"
    )
    if chromadb.__version__ != RECOMMENDED_CHROMADB_VERSION:
        print(
            f"  [WARN] chromadb version {chromadb.__version__} differs from local "
            f"{RECOMMENDED_CHROMADB_VERSION}; pin chromadb=={RECOMMENDED_CHROMADB_VERSION} "
            "if transferring chroma_db.zip across machines."
        )
    print("=" * 78)


def zip_directory(source_dir: Path, zip_path: Path) -> int:
    """Archive ``source_dir`` cleanly into ``zip_path`` preserving relative paths."""
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    file_count = 0
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(source_dir.rglob("*")):
            if file_path.is_file():
                arcname = Path(source_dir.name) / file_path.relative_to(source_dir)
                zf.write(file_path, arcname=arcname.as_posix())
                file_count += 1
    return file_count


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build/sync ChromaDB embeddings on GPU or CPU and optionally zip chroma_db/.",
    )
    parser.add_argument(
        "--corpus",
        type=Path,
        default=DEFAULT_CORPUS_PATH,
        help="Path to preprocessed corpus.jsonl (default: data/processed/corpus.jsonl).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_CHROMA_DIR,
        help="Target persistent ChromaDB directory (default: chroma_db).",
    )
    parser.add_argument(
        "--collection",
        type=str,
        default=DEFAULT_COLLECTION_NAME,
        help=f"ChromaDB collection name (default: {DEFAULT_COLLECTION_NAME}).",
    )
    parser.add_argument(
        "--embedding-model",
        type=str,
        default=DEFAULT_EMBEDDING_MODEL,
        help=f"SentenceTransformer model name (default: {DEFAULT_EMBEDDING_MODEL}).",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Compute device (default: auto -> cuda if available, else cpu).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Embedding batch size (default: 128 on cuda, 32 on cpu).",
    )
    parser.add_argument(
        "--full-rebuild",
        action="store_true",
        help="Drop existing collection and rebuild all vectors from scratch.",
    )
    parser.add_argument(
        "--progress",
        action="store_true",
        help="Display encoding progress bars.",
    )
    parser.add_argument(
        "--zip-out",
        type=Path,
        default=None,
        help="Optional zip output path (e.g. chroma_db.zip) for downloading from Colab.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    configure_stdio_utf8()
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    resolved_device = resolve_torch_device(args.device) or "cpu"
    effective_batch = args.batch_size or (128 if resolved_device == "cuda" else 32)
    print_runtime_versions(resolved_device)

    retriever = HybridRetriever(
        corpus_path=args.corpus,
        chroma_dir=args.output_dir,
        collection_name=args.collection,
        embedding_model=args.embedding_model,
        device=resolved_device,
        embed_batch_size=effective_batch,
    )

    t0 = time.perf_counter()
    stats = retriever.sync_index(
        full_rebuild=args.full_rebuild,
        batch_size=effective_batch,
        show_progress=args.progress,
    )
    elapsed = time.perf_counter() - t0
    print(
        f"Index sync complete in {elapsed:.2f}s "
        f"(added={stats.added}, updated={stats.updated}, unchanged={stats.unchanged}, "
        f"deleted={stats.deleted}, total={stats.total_indexed}, "
        f"full_rebuilt={stats.full_rebuilt})."
    )

    if args.zip_out is not None:
        files_zipped = zip_directory(args.output_dir, args.zip_out)
        size_mb = args.zip_out.stat().st_size / (1024 * 1024)
        print(f"Packaged {files_zipped} files into {args.zip_out} ({size_mb:.2f} MB).")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
