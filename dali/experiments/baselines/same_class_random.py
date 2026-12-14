"""Same-class random reference: rank the query's national design class first.

The "Random (same-class)" row of Table 2. Candidates sharing the query's
ground-truth USPTO national design class (e.g. D11) are ranked first in
random order, followed by all remaining time-valid candidates in random
order. Averaged over `REPEATS` fixed-seed trials, so re-running reproduces
the published numbers exactly.

This is the strongest retrieval system that uses only class-level metadata;
it upper-bounds what classification alone can achieve on ReD-OA.

Requires two benchmark files:
  query_classcode.json    query -> {nationalClass, nationalSubclass}
  target_natclass.json    candidate -> nationalClass
"""
from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

import core
from paths import BENCHMARK_DIR
from baselines.random_baseline import (
    CUTOFFS,
    MAX_K,
    REPEATS,
    _ap_from_ranked,
    _relevant_for,
    _seed_for,
    _valid_candidates_by_query,
)

NAME = "Random (same-class)"
CATEGORY = "chance_reference"


def _query_classes(dataset: str) -> dict[str, str]:
    data = core.load_json(BENCHMARK_DIR / "query_classcode.json")
    key = "hasRej102" if dataset == "102" else "hasRej103"
    return {qid: entry.get("nationalClass") for qid, entry in data[key].items()}


def compute_expected_metrics(ctx: core.EvalContext, repeats: int = REPEATS) -> dict:
    rng = np.random.default_rng(_seed_for(ctx.dataset))
    valid_by_query = _valid_candidates_by_query(ctx)
    query_class = _query_classes(ctx.dataset)
    cand_class = core.load_json(BENCHMARK_DIR / "target_natclass.json")
    rel_types = core.rel_types(ctx.dataset)

    # Split each query's time-valid candidates into same-class vs rest once.
    split = {}
    for qid, valid in valid_by_query.items():
        qcls = query_class.get(qid)
        same = [cid for cid in valid if qcls is not None and cand_class.get(cid) == qcls]
        rest = [cid for cid in valid if not (qcls is not None and cand_class.get(cid) == qcls)]
        split[qid] = (same, rest)

    trials = {rel: {f"mAP@{k}": [] for k in CUTOFFS} for rel in rel_types}
    for _ in range(repeats):
        aps = {rel: {f"mAP@{k}": [] for k in CUTOFFS} for rel in rel_types}
        for qid in ctx.query_appnums:
            same, rest = split[qid]
            ranked = []
            if same:
                take = min(MAX_K, len(same))
                idx = rng.choice(len(same), size=take, replace=False)
                ranked = [same[int(i)] for i in idx]
            if len(ranked) < MAX_K and rest:
                take = min(MAX_K - len(ranked), len(rest))
                idx = rng.choice(len(rest), size=take, replace=False)
                ranked += [rest[int(i)] for i in idx]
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
        print(f"\n§{ds} (seed={m['overall']['seed']}, {REPEATS} trials):")
        for rel, vals in m.items():
            print(f"  {rel:9s} mAP@10={vals['mAP@10']:.4f} (±{vals['mAP@10_std']:.4f})  "
                  f"mAP@50={vals['mAP@50']:.4f}")
