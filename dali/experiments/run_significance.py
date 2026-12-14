#!/usr/bin/env python3
"""Supplementary analysis: paired significance of DALI vs Image-Patch MaxSim.

For each cell (statute × backbone), compares per-query AP@10 of
DALI (Claude Sonnet 4.6 attributes) against the strongest image-only
baseline, Image-Patch MaxSim, using:

- a two-sided sign-flip permutation test (default 20,000 resamples),
- a paired bootstrap 95% confidence interval on ΔmAP@10 (same count),
- W/T/L: the number of queries DALI wins, ties, and loses.

Reads the score caches written by ``run_dali.py`` and
``run_image_patch_maxsim.py`` — run both for the claude_sonnet_4_6 /
ViT-L-14+ViT-g-14 cells first.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
PKG = ROOT.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(PKG))
import core
import paths

ATTR_SCORE_CACHE = paths.ATTR_SCORE_CACHE / "claude_sonnet_4_6"
PATCH_SCORE_CACHE = paths.PATCH_SCORE_CACHE

BACKBONES = ["ViT-L-14", "ViT-g-14"]
DATASETS = ["103", "102"]


def load_scores(dataset: str, backbone: str) -> tuple[torch.Tensor, torch.Tensor]:
    attr_path = ATTR_SCORE_CACHE / f"{dataset}_{backbone}.pt"
    patch_path = PATCH_SCORE_CACHE / f"{dataset}_{backbone}.pt"
    for p, producer in ((attr_path, "dali/run_dali.py --llms claude_sonnet_4_6"),
                        (patch_path, "dali/experiments/run_image_patch_maxsim.py")):
        if not p.exists():
            sys.exit(f"missing score cache {p} — produce it with `python {producer}` first")
    attr = torch.load(attr_path, map_location="cpu", weights_only=True)
    patch = torch.load(patch_path, map_location="cpu", weights_only=True)
    return attr, patch


def paired_tests(base_ap: list[float | None], method_ap: list[float | None],
                 seed: int, n_iter: int) -> dict:
    diffs = np.array(
        [m - b for b, m in zip(base_ap, method_ap) if b is not None and m is not None],
        dtype=np.float64,
    )
    n = diffs.shape[0]
    observed = float(diffs.mean() * 100.0)

    # Two-sided sign-flip permutation test.
    perm_rng = np.random.default_rng(seed)
    signs = perm_rng.choice(np.array([-1.0, 1.0]), size=(n_iter, n))
    perm = (signs * diffs).mean(axis=1) * 100.0
    p_one = float((np.count_nonzero(perm >= observed) + 1) / (n_iter + 1))
    p_two = float((np.count_nonzero(np.abs(perm) >= abs(observed)) + 1) / (n_iter + 1))

    # Paired bootstrap CI on the mean delta (independent RNG stream).
    boot_rng = np.random.default_rng(seed)
    idx = boot_rng.integers(0, n, size=(n_iter, n))
    boot = diffs[idx].mean(axis=1) * 100.0
    lo, hi = np.quantile(boot, [0.025, 0.975])

    return {
        "n": n,
        "delta_mAP10": observed,
        "ci95": [float(lo), float(hi)],
        "p_one_sided": p_one,
        "p_two_sided": p_two,
        "wins": int(np.count_nonzero(diffs > 0)),
        "ties": int(np.count_nonzero(diffs == 0)),
        "losses": int(np.count_nonzero(diffs < 0)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--n-iter", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path,
                        default=paths.RESULTS_DIR / "significance_dali_vs_patch.json")
    args = parser.parse_args()

    out = {
        "method": "DALI (Claude Sonnet 4.6) vs Image-Patch MaxSim, per-query AP@10",
        "tests": f"two-sided sign-flip permutation + paired bootstrap CI, "
                 f"{args.n_iter} resamples each, seed {args.seed}",
        "cells": {},
    }
    for dataset in DATASETS:
        ctx = core.load_context(dataset)
        for backbone in BACKBONES:
            attr, patch = load_scores(dataset, backbone)
            dali = core.zscore_per_query(attr) + core.zscore_per_query(patch)
            method_ap = core.query_ap_at_k(ctx, dali, "overall", 10)
            base_ap = core.query_ap_at_k(ctx, patch, "overall", 10)
            cell = paired_tests(base_ap, method_ap, args.seed, args.n_iter)
            cell["method_mean"] = float(np.mean([v for v in method_ap if v is not None]) * 100)
            cell["base_mean"] = float(np.mean([v for v in base_ap if v is not None]) * 100)
            out["cells"][f"§{dataset} {backbone}"] = cell
            print(
                f"§{dataset} {backbone}: n={cell['n']} Δ={cell['delta_mAP10']:+.2f} "
                f"CI=[{cell['ci95'][0]:+.2f},{cell['ci95'][1]:+.2f}] "
                f"p_two={cell['p_two_sided']:.5f} "
                f"W/T/L={cell['wins']}/{cell['ties']}/{cell['losses']}",
                flush=True,
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    md = [
        "# Supplementary — DALI vs Image-Patch MaxSim (paired significance)",
        "",
        "| Cell | n | W/T/L | ΔmAP@10 | 95% CI | p (two-sided) |",
        "|---|---:|---:|---:|:---:|---:|",
    ]
    for key, c in out["cells"].items():
        md.append(
            f"| {key} | {c['n']} | {c['wins']}/{c['ties']}/{c['losses']} | "
            f"{c['delta_mAP10']:+.2f} | [{c['ci95'][0]:+.2f}, {c['ci95'][1]:+.2f}] | "
            f"{c['p_two_sided']:.5f} |"
        )
    md_path = args.output.with_suffix(".md")
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\nSaved {args.output}")
    print(f"Saved {md_path}")


if __name__ == "__main__":
    main()
