#!/usr/bin/env python3
"""Image-only baselines of Table 2.

Covers the four rows that use drawing embeddings alone, with no design
attributes, so they are independent of the attribute extractor:

  Image (sim -> mean)    baselines/only_image.py
  Image (mean -> sim)    baselines/mean_image.py
  Image (max -> sim)     baselines/max_image.py
  Image-Level MaxSim     baselines/view_maxsim.py

Also runs the two chance references (baselines/random_baseline.py and
baselines/same_class_random.py), each averaged over `--random-repeats`
fixed-seed trials of ranking time-valid candidates, so their Table 2 rows
are exactly reproducible.

Reports mAP@10 and mAP@50 for §102 Overall and §103 Overall/Primary/Secondary.

Each pre-time-mask score matrix is cached under
`$DALI_CACHE/image_baseline_scores/<method>_{dataset}_{backbone}.pt`. With the
shipped caches the four image rows re-derive in seconds and the 720 MB
drawing-embedding component is not needed; pass --force to recompute them from
the embeddings on the GPU, as the shipped matrices were.
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import core
import paths
from scoring import summarize

METHODS = [
    "baselines.only_image",
    "baselines.mean_image",
    "baselines.max_image",
    "baselines.view_maxsim",
]

RANDOM_METHODS = [
    "baselines.random_baseline",
    "baselines.same_class_random",
]

SCORE_CACHE = paths.CACHE_ROOT / "image_baseline_scores"


def score_or_load(mod, ctx: core.EvalContext, backbone: str, device, force: bool) -> torch.Tensor:
    path = SCORE_CACHE / f"{mod.__name__.rsplit('.', 1)[-1]}_{ctx.dataset}_{backbone}.pt"
    if path.exists() and not force:
        return torch.load(path, map_location="cpu")
    scores = mod.score(ctx, backbone, device)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(scores.cpu(), path)
    return scores


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["103", "102"])
    parser.add_argument("--backbones", nargs="+", default=["ViT-L-14", "ViT-g-14"])
    parser.add_argument("--device", default="auto")
    parser.add_argument("--skip-random", action="store_true")
    parser.add_argument("--random-repeats", type=int, default=100)
    parser.add_argument("--force", action="store_true",
                        help="recompute from the drawing embeddings even if a score cache exists")
    parser.add_argument("--output", type=Path,
                        default=paths.RESULTS_DIR / "image_baselines_map10_map50.json")
    args = parser.parse_args()

    device = core.resolve_device(args.device)
    print(f"Using device: {device}", flush=True)

    results: dict = {}
    for dataset in args.datasets:
        ctx = core.load_context(dataset)
        results[dataset] = {}

        if not args.skip_random:
            for module_path in RANDOM_METHODS:
                mod = importlib.import_module(module_path)
                print(f"[§{dataset}] {mod.NAME}...", flush=True)
                results[dataset][mod.NAME] = mod.compute_expected_metrics(
                    ctx, repeats=args.random_repeats)

        for backbone in args.backbones:
            results[dataset][backbone] = {}
            for module_path in METHODS:
                mod = importlib.import_module(module_path)
                print(f"[§{dataset} {backbone}] {mod.NAME}...", end=" ", flush=True)
                scores = score_or_load(mod, ctx, backbone, device, args.force)
                m = summarize(ctx, scores)
                results[dataset][backbone][mod.NAME] = m
                print(f"mAP@10={m['overall']['mAP@10']:.2f} "
                      f"mAP@50={m['overall']['mAP@50']:.2f}", flush=True)

    paths.ensure_dirs(args.output.parent)
    args.output.write_text(json.dumps(
        {"metric": "mAP@10 / mAP@50", "results": results}, indent=2))
    print(f"\nSaved {args.output}")


if __name__ == "__main__":
    main()
