"""Generate a clean, ready-to-push Hugging Face Spaces (Gradio SDK) export directory.

Writes ``dist/hf_space/`` containing:
- ``app.py`` (copied from ``gradio_app.py`` so HF Spaces launches it directly)
- ``src/`` (strictly the runtime Python modules needed, zero ``__pycache__``)
- ``requirements.txt`` (CPU-only PyTorch via PyTorch CPU extra index + pinned versions)
- ``README.md`` (valid Hugging Face Spaces YAML frontmatter + Space usage guide)

Usage:
    python scripts/export_hf_space.py
"""

from __future__ import annotations

import argparse
import importlib.metadata
import shutil
import sys
from pathlib import Path

DEFAULT_GRADIO_SDK_VERSION = "5.50.0"
PINNED_CHROMADB_VERSION = "1.5.9"
PINNED_SENTENCE_TRANSFORMERS_VERSION = "6.3.0"
PINNED_RANK_BM25_VERSION = "0.2.2"

DEFAULT_SOURCE_APP = Path("gradio_app.py")
DEFAULT_SRC_DIR = Path("src")
DEFAULT_OUTPUT_DIR = Path("dist/hf_space")

# Strictly runtime modules required by gradio_app.py (excludes scrapers/adapters/tests).
RUNTIME_SRC_FILES: tuple[str, ...] = (
    "__init__.py",
    "bundle_loader.py",
    "preprocess.py",
    "retriever.py",
    "verifier.py",
    "generator.py",
    "ui_helpers.py",
)

# Valid Hugging Face Spaces YAML color tokens.
VALID_HF_COLORS: frozenset[str] = frozenset(
    {"red", "yellow", "green", "blue", "indigo", "purple", "pink", "gray"}
)


def _configure_stdio() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")


def resolve_gradio_version(override: str | None = None) -> tuple[str, str]:
    """Return ``(version, source_label)`` from CLI override, installed pkg, or default."""
    if override and override.strip():
        return override.strip(), "explicit --gradio-version"
    try:
        installed = importlib.metadata.version("gradio")
        if installed and installed.strip():
            return installed.strip(), "installed in environment"
    except importlib.metadata.PackageNotFoundError:
        pass
    return DEFAULT_GRADIO_SDK_VERSION, "pinned stable Gradio 5.x default"


def render_hf_requirements(gradio_version: str) -> str:
    """Build CPU-only requirements.txt tailored for Hugging Face Free CPU Basic Spaces."""
    lines = [
        "--extra-index-url https://download.pytorch.org/whl/cpu",
        "torch",
        f"gradio=={gradio_version}",
        f"chromadb=={PINNED_CHROMADB_VERSION}",
        f"sentence-transformers=={PINNED_SENTENCE_TRANSFORMERS_VERSION}",
        f"rank-bm25=={PINNED_RANK_BM25_VERSION}",
        "google-genai>=1.0.0",
        "python-dotenv>=1.0.0",
        "requests>=2.31.0",
    ]
    return "\n".join(lines) + "\n"


def render_hf_readme(
    *,
    gradio_version: str,
    title: str = "Coptic Orthodox Creed RAG",
    emoji: str = "📖",
    color_from: str = "red",
    color_to: str = "yellow",
) -> str:
    """Build valid Hugging Face Spaces README.md with required YAML frontmatter."""
    if color_from not in VALID_HF_COLORS:
        raise ValueError(f"Unsupported HF Space colorFrom: {color_from!r}")
    if color_to not in VALID_HF_COLORS:
        raise ValueError(f"Unsupported HF Space colorTo: {color_to!r}")

    return f"""---
title: {title}
emoji: {emoji}
colorFrom: {color_from}
colorTo: {color_to}
sdk: gradio
sdk_version: {gradio_version}
app_file: app.py
pinned: false
---

# ☦️ مساعد العقيدة القبطية الأرثوذكسية — Coptic Orthodox Creed RAG (v2.0)

Search-First, strictly grounded Arabic Retrieval-Augmented Generation assistant for
**Coptic Orthodox Theology & Dogma**, built over **673 verified documents**
(8 complete dogmatic books by H.H. Pope Shenouda III + 119 St-Takla.org Theology FAQs,
`1,869` child chunks, `714` parent passages).

## Key Guardrails & Highlights
- **Hybrid Parent-Child Retrieval:** Arabic-normalized BM25 + `intfloat/multilingual-e5-base`
  Dense retrieval (ChromaDB) + RRF + Smart Gray-Zone Cross-Encoder Reranking (`hybrid+auto`).
- **Benchmark v3 Verified:** `100.0%` Recall@5, `100.0%` In-Scope Confident,
  `100.0%` Out-of-Scope Abstention, `12/12` Pastoral Referral (`0` false positives).
- **Deterministic Post-Verifier:** Grounds every parenthetical Bible reference against the
  73-book Orthodox canon (including Deuterocanonical books) and guards sensitive Arabic
  theological terms (`الأب الكاهن` vs. `الآب`).
- **Pastoral Care Boundary:** Gently refers personal confession, sin distress, and family
  counseling questions to the user's Father of Confession (أب الاعتراف).

## Hugging Face Space Secrets Configuration
Set these in **Space Settings → Variables and secrets**:
- **`GEMINI_API_KEY`** *(Required Secret)*: Your Google Gemini API key.
- **`LLM_MODEL`** *(Optional Variable)*: Defaults to `gemini-3.5-flash-lite`.
- **`COPTIC_RAG_BUNDLE_URL`** *(Optional Variable)*: Defaults to the GitHub Release `v2.0`
  pre-built ChromaDB + processed corpus bundle (`coptic-creed-v2.0-bundle.zip`), which is
  automatically downloaded and verified on startup.

Source repository: https://github.com/sukuinopain/coptic-creed-rag
"""


def export_hf_space(
    *,
    source_app: Path = DEFAULT_SOURCE_APP,
    src_dir: Path = DEFAULT_SRC_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    gradio_version: str | None = None,
) -> dict[str, object]:
    """Build ``output_dir`` ready to push directly to a Hugging Face Gradio Space."""
    if not source_app.is_file():
        raise FileNotFoundError(f"Gradio entrypoint not found: {source_app}")
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Source directory not found: {src_dir}")

    missing_src = [name for name in RUNTIME_SRC_FILES if not (src_dir / name).is_file()]
    if missing_src:
        raise FileNotFoundError(
            "Missing required runtime module(s) in src/: " + ", ".join(missing_src)
        )

    resolved_gradio, version_source = resolve_gradio_version(gradio_version)

    # Clean output_dir completely so stale files or __pycache__ never survive.
    if output_dir.exists():
        shutil.rmtree(output_dir)
    target_src_dir = output_dir / "src"
    target_src_dir.mkdir(parents=True, exist_ok=True)

    # Copy Gradio entrypoint as app.py.
    shutil.copy2(source_app, output_dir / "app.py")

    # Copy strictly the runtime Python modules (no __pycache__, no scrapers/tests).
    copied_files: list[str] = ["app.py"]
    for filename in RUNTIME_SRC_FILES:
        shutil.copy2(src_dir / filename, target_src_dir / filename)
        copied_files.append(f"src/{filename}")

    # Write requirements.txt and README.md with UTF-8 LF newlines.
    req_path = output_dir / "requirements.txt"
    req_path.write_text(
        render_hf_requirements(resolved_gradio),
        encoding="utf-8",
        newline="\n",
    )
    copied_files.append("requirements.txt")

    readme_path = output_dir / "README.md"
    readme_path.write_text(
        render_hf_readme(gradio_version=resolved_gradio),
        encoding="utf-8",
        newline="\n",
    )
    copied_files.append("README.md")

    return {
        "output_dir": str(output_dir),
        "gradio_version": resolved_gradio,
        "gradio_version_source": version_source,
        "file_count": len(copied_files),
        "files": copied_files,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export a clean Hugging Face Spaces (Gradio SDK) deployment folder.",
    )
    parser.add_argument("--source-app", type=Path, default=DEFAULT_SOURCE_APP)
    parser.add_argument("--src-dir", type=Path, default=DEFAULT_SRC_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--gradio-version",
        type=str,
        default=None,
        help=f"Override Gradio sdk_version (default: installed or {DEFAULT_GRADIO_SDK_VERSION}).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    _configure_stdio()
    args = build_arg_parser().parse_args(argv)
    stats = export_hf_space(
        source_app=args.source_app,
        src_dir=args.src_dir,
        output_dir=args.output_dir,
        gradio_version=args.gradio_version,
    )
    print(f"Exported HF Space folder : {stats['output_dir']}")
    print(
        f"Gradio sdk_version       : {stats['gradio_version']} "
        f"({stats['gradio_version_source']})"
    )
    print(f"Files exported           : {stats['file_count']}")
    for rel in stats["files"]:
        print(f"  - {rel}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
