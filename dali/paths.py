#!/usr/bin/env python3
"""Filesystem layout for the DALI release.

Every path used by the evaluation scripts is resolved here, from environment
variables with repo-relative defaults. Nothing else in the package should
contain an absolute path.

Environment variables
---------------------
DALI_HOME          repo checkout root (default: parent of this package)
DALI_BENCHMARK     the ReD-OA checkout — relevance judgments, dates and
                   class codes at its root, drawings in oa-{102,103}-pair/
DALI_PRELOAD       LLM-extracted attributes and per-image CLIP embeddings
DALI_FP32_CACHE    per-dataset evaluation context (embeddings, ids)
DALI_CACHE         scratch space for token/score caches (large: ~150 GB)
DALI_RESULTS       metric JSON written by the scripts

No benchmark data ships with this repo: download ReD-OA separately and point
DALI_BENCHMARK at it. DALI_CACHE is the only variable that needs real
capacity; point it at a scratch volume. The rest are small enough to live
inside the checkout.
"""
from __future__ import annotations

import os
from pathlib import Path

_PKG_DIR = Path(__file__).resolve().parent


def _env_path(var: str, default: Path) -> Path:
    value = os.environ.get(var)
    return Path(value).expanduser().resolve() if value else default


# ─── Roots ─────────────────────────────────────────────────────────
DALI_HOME = _env_path("DALI_HOME", _PKG_DIR.parent)
BENCHMARK_DIR = _env_path("DALI_BENCHMARK", DALI_HOME / "red-oa")
PRELOAD_DIR = _env_path("DALI_PRELOAD", DALI_HOME / "preload")
FP32_CACHE_DIR = _env_path("DALI_FP32_CACHE", DALI_HOME / "fp32_caches")
CACHE_ROOT = _env_path("DALI_CACHE", DALI_HOME / "caches")
RESULTS_DIR = _env_path("DALI_RESULTS", DALI_HOME / "results")

# ─── Model checkpoints ─────────────────────────────────────────────
# OpenCLIP checkpoints, pinned so every derived embedding reproduces the
# paper's numbers exactly.
OPENCLIP_PRETRAINED = {
    "ViT-B-32": "laion2b_s34b_b79k",
    "ViT-L-14": "laion2b_s32b_b82k",
    "ViT-H-14": "laion2b_s32b_b79k",
    "ViT-g-14": "laion2b_s34b_b88k",
}

# ─── Derived cache locations ───────────────────────────────────────
# Text branch: per-attribute CLIP token embeddings and the resulting MaxSim
# score matrices, one subdirectory per attribute extractor.
ATTR_TOKEN_CACHE = CACHE_ROOT / "attr_tokens"
ATTR_SCORE_CACHE = CACHE_ROOT / "attr_maxsim_scores"

# Image branch: per-patch embeddings and the resulting MaxSim matrices.
PATCH_TOKEN_CACHE = CACHE_ROOT / "patch_tokens_cache"
PATCH_SCORE_CACHE = CACHE_ROOT / "clip_patch_maxsim_scores"


def pair_dir(rejection: str) -> Path:
    """Drawing pairs for one statute, e.g. BENCHMARK_DIR/oa-102-pair."""
    return BENCHMARK_DIR / f"oa-{rejection}-pair"


# API keys are read from the process environment; this file, if present, is
# loaded into os.environ first (KEY=value per line).
ENV_FILE = _env_path("DALI_ENV_FILE", DALI_HOME / ".env")


def ensure_dirs(*paths: Path) -> None:
    """Create output directories on demand."""
    for p in paths:
        p.mkdir(parents=True, exist_ok=True)
