#!/usr/bin/env python3
"""Candidate-pool robustness: DALI on the additional candidate pool.

ReD-OA ships a second pool of 7,966 DeepPatent2 patents, drawn with the rule
of the main pool under a new seed (``pools/resampled_seed43/`` in the dataset).
This script scores those patents against every query and evaluates two pools:

  Resampled   the cited references + the 7,966 new patents
  2x          the original pool + the 7,966 new patents

For each pool it reports mAP@10 of DALI and of Image-Patch MaxSim, and the
paired test between them. Queries, relevance judgments and the time mask are
unchanged; the per-query z-scores of DALI are recomputed inside each pool.

Reads, from the earlier steps: the query patch tokens
(``extract_patch_tokens.py``) and the original-pool score matrices
(``run_image_patch_maxsim.py`` and ``run_dali.py --llms claude_sonnet_4_6``).
The new patents are encoded on the fly and never stored; only their
(queries x 7,966) score columns are cached, under
``paths.CACHE_ROOT/additional_pool_scores/``.
"""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import io
import json
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import open_clip
import torch

ROOT = Path(__file__).resolve().parent
PKG = ROOT.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(PKG))
import core
import extract_patch_tokens as ept
import paths
import run_dali
import run_significance
from run_image_patch_maxsim import flatten_normalize, patch_maxsim_score

LLM = "claude_sonnet_4_6"
DATASETS = ["102", "103"]
POOL_DIR = paths.BENCHMARK_DIR / "pools" / "resampled_seed43"
CROPS_DIR = POOL_DIR / "target_candidate_pool_resampled_seed43" / "DRW_images_crops"
ATTR_FILE = POOL_DIR / "attributes_claude_sonnet_4_6.pkl"
DATE_FILE = POOL_DIR / "target_patent_datetime.json"
SCORE_CACHE = paths.CACHE_ROOT / "additional_pool_scores"


def pool_inputs() -> tuple[list[str], list[list[str]], list[list[str]], dict[str, str]]:
    """Patent ids, drawing files, attribute strings and dates of the new pool."""
    for p in (CROPS_DIR, ATTR_FILE, DATE_FILE):
        if not p.exists():
            sys.exit(f"missing {p} — download and unpack pools/resampled_seed43 "
                     f"from the dataset first (see README.md)")
    ids = sorted(os.listdir(CROPS_DIR))
    drawings = [
        [str(p) for p in sorted((CROPS_DIR / a / "Segmentednew").glob("*.png"))][: ept.MAX_N_DRW]
        for a in ids
    ]
    with ATTR_FILE.open("rb") as f:
        data = pickle.load(f)
    by_id = dict(zip(data["appnums"], data["attribute_texts"]))
    attrs = [core.attribute_strings(by_id[a]) for a in ids]
    return ids, drawings, attrs, core.load_json(DATE_FILE)


def query_patches(dataset: str, backbone: str, ctx: core.EvalContext) -> list:
    path = paths.PATCH_TOKEN_CACHE / dataset / f"query_{backbone}_patches.pkl"
    if not path.exists():
        sys.exit(f"missing patch token cache {path} — produce it with "
                 f"`python dali/extract_patch_tokens.py --backbones {backbone}` first")
    with path.open("rb") as f:
        data = pickle.load(f)
    index = {a: i for i, a in enumerate(data["appnums"])}
    return flatten_normalize(
        [data["patches"][index[a]] if a in index else None for a in ctx.query_appnums]
    )


def score_new_pool(backbone: str, chunk: int, force: bool) -> dict[str, dict]:
    """Score every query against the new patents; cached per (statute, backbone)."""
    cache = {ds: SCORE_CACHE / f"{ds}_{backbone}.pt" for ds in DATASETS}
    if all(p.exists() for p in cache.values()) and not force:
        print(f"  Loading score cache: {SCORE_CACHE}/*_{backbone}.pt", flush=True)
        return {ds: torch.load(p, map_location="cpu", weights_only=True) for ds, p in cache.items()}

    ids, drawings, attrs, dates = pool_inputs()
    device = ept.DEVICE
    ctxs = {ds: core.load_context(ds) for ds in DATASETS}
    q_patch = {ds: query_patches(ds, backbone, ctxs[ds]) for ds in DATASETS}

    print(f"  Building CLIP {backbone}", flush=True)
    model, preprocess = ept.load_clip_visual(backbone)
    tokenizer = open_clip.get_tokenizer(backbone)
    q_tok = {}
    for ds in DATASETS:
        q_attrs, _, _ = run_dali.load_attribute_lists(LLM, ds, backbone, ctxs[ds])
        q_tok[ds] = run_dali.per_doc_tokens(model, tokenizer, q_attrs, device, 64)

    patch_cols = {ds: [] for ds in DATASETS}
    text_cols = {ds: [] for ds in DATASETS}
    t0 = time.time()
    for s in range(0, len(ids), chunk):
        e = min(s + chunk, len(ids))
        c_patch = flatten_normalize(
            [ept.extract_patches_for_drawings(f, preprocess, model) if f else None
             for f in drawings[s:e]]
        )
        c_tok = run_dali.per_doc_tokens(model, tokenizer, attrs[s:e], device, 64)
        for ds in DATASETS:
            part = dataclasses.replace(ctxs[ds], candidate_appnums=ids[s:e], candidate_dates=dates)
            with contextlib.redirect_stdout(io.StringIO()):
                patch = patch_maxsim_score(q_patch[ds], c_patch, device, chunk=32)
                text = run_dali.clip_colbert_scores(q_tok[ds], c_tok, part, device, len(c_tok))
            patch_cols[ds].append(core.apply_time_mask(patch, part))
            text_cols[ds].append(text)
        rate = e / (time.time() - t0)
        print(f"  [{backbone}] {e}/{len(ids)} patents  {rate:.2f}/s  "
              f"ETA {(len(ids) - e) / rate / 60:.0f} min", flush=True)
        del c_patch, c_tok
        if device.type == "cuda":
            torch.cuda.empty_cache()
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    SCORE_CACHE.mkdir(parents=True, exist_ok=True)
    out = {}
    for ds in DATASETS:
        out[ds] = {
            "image_patch": torch.cat(patch_cols[ds], dim=1),
            "text_token": torch.cat(text_cols[ds], dim=1),
            "query_appnums": list(ctxs[ds].query_appnums),
            "candidate_appnums": list(ids),
        }
        torch.save(out[ds], cache[ds])
        print(f"  Saved scores: {cache[ds]}", flush=True)
    return out


def evaluate(dataset: str, backbone: str, new: dict, seed: int, n_iter: int) -> dict:
    ctx = core.load_context(dataset)
    if new["query_appnums"] != list(ctx.query_appnums):
        sys.exit(f"{SCORE_CACHE}/{dataset}_{backbone}.pt was built for a different "
                 f"query list — rerun with --force")
    text_orig, patch_orig = run_significance.load_scores(dataset, backbone)
    new_ids = list(new["candidate_appnums"])
    new_dates = core.load_json(DATE_FILE)
    ids = list(ctx.candidate_appnums) + new_ids
    ext = dataclasses.replace(
        ctx,
        candidate_appnums=ids,
        candidate_dates={**ctx.candidate_dates, **{a: new_dates[a] for a in new_ids}},
    )
    text = core.apply_time_mask(
        torch.cat([text_orig.float(), new["text_token"].float()], dim=1), ext)
    patch = core.apply_time_mask(
        torch.cat([patch_orig.float(), new["image_patch"].float()], dim=1), ext)

    cited_dir = paths.pair_dir(dataset) / "target_patents_segmented" / "DRW_images_crops"
    cited = set(os.listdir(cited_dir))
    is_orig = torch.zeros(len(ids), dtype=torch.bool)
    is_orig[: len(ctx.candidate_appnums)] = True
    is_cited = torch.tensor([a in cited for a in ids])
    pools = {
        "Resampled": (~is_orig) | is_cited,
        "2x": torch.ones(len(ids), dtype=torch.bool),
    }

    cells = {}
    for name, keep in pools.items():
        t = text.masked_fill(~keep.unsqueeze(0), float("-inf"))
        p = patch.masked_fill(~keep.unsqueeze(0), float("-inf"))
        dali = core.zscore_per_query(t) + core.zscore_per_query(p)
        for rel in core.rel_types(dataset):
            dali_ap = core.query_ap_at_k(ext, dali, rel, 10)
            patch_ap = core.query_ap_at_k(ext, p, rel, 10)
            test = run_significance.paired_tests(patch_ap, dali_ap, seed, n_iter)
            cell = {
                "pool_size": int(keep.sum()),
                "DALI": float(np.mean([v for v in dali_ap if v is not None]) * 100),
                "Image-Patch MaxSim": float(np.mean([v for v in patch_ap if v is not None]) * 100),
                "delta": test["delta_mAP10"],
                "ci95": test["ci95"],
                "p_two_sided": test["p_two_sided"],
            }
            cells[f"{name} | {rel}"] = cell
            print(f"  §{dataset} {rel:9s} {backbone} | {name:9s} pool {cell['pool_size']:5d} | "
                  f"DALI {cell['DALI']:.2f} | Image-Patch MaxSim {cell['Image-Patch MaxSim']:.2f} | "
                  f"Δ {cell['delta']:+.2f} (p={cell['p_two_sided']:.4f})", flush=True)
    return cells


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--backbones", nargs="+", default=["ViT-L-14", "ViT-g-14"])
    parser.add_argument("--chunk", type=int, default=128,
                        help="new patents encoded and scored per step")
    parser.add_argument("--n-iter", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true",
                        help="rescore the new pool even if its score cache exists")
    parser.add_argument("--output", type=Path,
                        default=paths.RESULTS_DIR / "additional_pool_eval.json")
    args = parser.parse_args()

    results: dict[str, dict] = {}
    for backbone in args.backbones:
        print(f"\n=== Additional candidate pool, {backbone} ===", flush=True)
        new = score_new_pool(backbone, args.chunk, args.force)
        for dataset in DATASETS:
            results[f"§{dataset} {backbone}"] = evaluate(
                dataset, backbone, new[dataset], args.seed, args.n_iter
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    md = [
        "# Candidate-pool robustness — DALI vs Image-Patch MaxSim (mAP@10)",
        "",
        "| Cell | Pool | Size | DALI | Image-Patch MaxSim | Δ | p (two-sided) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for key, cells in results.items():
        for name, c in cells.items():
            pool, rel = name.split(" | ")
            md.append(f"| {key} {rel} | {pool} | {c['pool_size']} | {c['DALI']:.2f} | "
                      f"{c['Image-Patch MaxSim']:.2f} | {c['delta']:+.2f} | {c['p_two_sided']:.4f} |")
    md_path = args.output.with_suffix(".md")
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\nSaved {args.output}")
    print(f"Saved {md_path}")


if __name__ == "__main__":
    main()
