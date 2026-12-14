"""Uniform random reference: rank time-valid candidates in random order.

This is the "Random (uniform)" row of Table 2. It is fully deterministic:
each statute uses a fixed seed (42 for §102, 42+103 for §103) and the paper
value is the mean over `REPEATS` trials. Re-running this module reproduces
the published numbers exactly.

Per trial, each query draws `min(50, |time-valid candidates|)` candidates
uniformly without replacement — equivalent to a uniform random ranking
truncated at the deepest cutoff (mAP@50).
"""
from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch

import core

NAME = "Random"
CATEGORY = "chance_reference"
REPEATS = 100
SEED_BASE = 42
CUTOFFS = [10, 50]
MAX_K = 50


def _seed_for(dataset: str) -> int:
    return SEED_BASE + (103 if dataset == "103" else 0)


def _valid_candidates_by_query(ctx: core.EvalContext) -> dict[str, list[str]]:
    return {
        qid: [cid for cid in ctx.candidate_appnums
              if ctx.candidate_dates[cid] <= ctx.query_dates[qid]]
        for qid in ctx.query_appnums
    }


def _relevant_for(entry: dict, rel_type: str) -> set[str]:
    if rel_type == "overall":
        return set(entry.get("primary", [])) | set(entry.get("secondary", []))
    return set(entry.get(rel_type, []))


def _ap_from_ranked(ranked: list[str], relevant: set[str], cutoff: int) -> float | None:
    if not relevant:
        return None
    denom = min(len(relevant), cutoff)
    hits = 0
    total = 0.0
    for rank, appnum in enumerate(ranked[:cutoff], start=1):
        if appnum in relevant:
            hits += 1
            total += hits / rank
    return total / denom


def score(ctx: core.EvalContext, backbone: str = None, device=None) -> torch.Tensor:
    """Single random trial as a dense score matrix (for interface parity)."""
    rng = np.random.default_rng(_seed_for(ctx.dataset))
    n_q, n_c = len(ctx.query_appnums), len(ctx.candidate_appnums)
    scores = torch.from_numpy(rng.random((n_q, n_c))).float()
    return core.apply_time_mask(scores, ctx)


def compute_expected_metrics(ctx: core.EvalContext, repeats: int = REPEATS) -> dict:
    """Expected mAP@10/mAP@50 over `repeats` seeded trials — the Table 2 row."""
    rng = np.random.default_rng(_seed_for(ctx.dataset))
    valid_by_query = _valid_candidates_by_query(ctx)
    rel_types = core.rel_types(ctx.dataset)

    trials = {rel: {f"mAP@{k}": [] for k in CUTOFFS} for rel in rel_types}
    for _ in range(repeats):
        aps = {rel: {f"mAP@{k}": [] for k in CUTOFFS} for rel in rel_types}
        for qid in ctx.query_appnums:
            valid = valid_by_query[qid]
            if not valid:
                ranked = []
            else:
                sample_n = min(MAX_K, len(valid))
                idx = rng.choice(len(valid), size=sample_n, replace=False)
                ranked = [valid[int(i)] for i in idx]
            entry = ctx.filtered_gt.get(str(qid), {})
            for rel in rel_types:
                relevant = _relevant_for(entry, rel)
                for k in CUTOFFS:
                    ap = _ap_from_ranked(ranked, relevant, k)
                    if ap is not None:
                        aps[rel][f"mAP@{k}"].append(ap)
        for rel in rel_types:
            for key, vals in aps[rel].items():
                trials[rel][key].append(float(np.mean(vals)) * 100 if vals else 0.0)

    out = {}
    for rel in rel_types:
        out[rel] = {key: float(np.mean(vals)) for key, vals in trials[rel].items()}
        out[rel]["mAP@10_std"] = float(np.std(trials[rel]["mAP@10"], ddof=1))
        out[rel]["seed"] = _seed_for(ctx.dataset)
        out[rel]["n_trials"] = repeats
    return out


if __name__ == "__main__":
    for ds in ["102", "103"]:
        ctx = core.load_context(ds)
        m = compute_expected_metrics(ctx)
        print(f"\n§{ds} (seed={_seed_for(ds)}, {REPEATS} trials):")
        for rel, vals in m.items():
            print(f"  {rel:9s} mAP@10={vals['mAP@10']:.4f} (±{vals['mAP@10_std']:.4f})  "
                  f"mAP@50={vals['mAP@50']:.4f}")
