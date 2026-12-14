#!/usr/bin/env python3
"""Filesystem layout for the ReD-OA construction pipeline.

Resolved from environment variables with defaults inside this checkout, so no
script needs an absolute path.

Environment variables
---------------------
REDOA_HOME       repo checkout root (default: parent of this package)
REDOA_WORK       working directory for all intermediate artifacts
REDOA_OA_TEXT    parsed Office Action text, one file per application
REDOA_OUT        the finished benchmark

API keys are read from the process environment (or REDOA_ENV_FILE if present).
"""
from __future__ import annotations

import os
from pathlib import Path

_PKG_DIR = Path(__file__).resolve().parent


def _env_path(var: str, default: Path) -> Path:
    value = os.environ.get(var)
    return Path(value).expanduser().resolve() if value else default


REDOA_HOME = _env_path("REDOA_HOME", _PKG_DIR.parent)
WORK_DIR = _env_path("REDOA_WORK", REDOA_HOME / "work")
OA_TEXT_DIR = _env_path("REDOA_OA_TEXT", WORK_DIR / "oa_text")
OUTPUT_DIR = _env_path("REDOA_OUT", REDOA_HOME / "red-oa")
ENV_FILE = _env_path("REDOA_ENV_FILE", REDOA_HOME / ".env")

# ─── Stage 3 artifacts (drawing extraction) ────────────────────────
DRW_DIR = WORK_DIR / "DRW"                       # per-patent drawing PDFs
DRW_IMAGES_DIR = WORK_DIR / "DRW_images"         # rendered pages
DRW_CROPS_DIR = WORK_DIR / "DRW_images_crops"    # per-figure crops
OCR_DIR = WORK_DIR / "OCR_results"
SEGMENTATION_XML = WORK_DIR / "figure-segmentation" / "annotations.xml"
FIG_CAPTIONS_JSON = WORK_DIR / "fig_captions_llm_results.json"
MAPPED_CAPTIONS_CSV = WORK_DIR / "mapped_fig_captions.csv"
MAPPED_CAPTIONS_WITH_TITLES_CSV = WORK_DIR / "mapped_fig_captions_with_titles.csv"


def ensure_dirs(*paths: Path) -> None:
    for p in paths:
        p.mkdir(parents=True, exist_ok=True)
