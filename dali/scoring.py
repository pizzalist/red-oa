"""Shared late-interaction scoring and metric helpers.

MaxSim as used throughout the paper:

    MaxSim(X(q), X(c)) = (1/|X(q)|) sum_i max_j cos(x_i, x_j)

Token vectors are expected L2-normalized, so the dot product is the cosine.
"""
from __future__ import annotations

import numpy as np
import torch

import core


def ap_at_k(ctx: core.EvalContext, scores: torch.Tensor, rel: str, k: int) -> float | None:
    scores = core.apply_time_mask(scores.float(), ctx)
    order = torch.argsort(scores, dim=1, descending=True)[:, :k].cpu().tolist()
    values: list[float] = []
    for qi, qid in enumerate(ctx.query_appnums):
        relevant = core.relevant_for(ctx.filtered_gt.get(str(qid), {}), rel)
        if not relevant:
            continue
        hits = 0
        p_sum = 0.0
        for rank, cand_idx in enumerate(order[qi], start=1):
            cand = ctx.candidate_appnums[cand_idx]
            if cand in relevant:
                hits += 1
                p_sum += hits / rank
        values.append(p_sum / min(len(relevant), k))
    return float(np.mean(values) * 100) if values else None


def summarize(ctx: core.EvalContext, scores: torch.Tensor) -> dict[str, dict[str, float | None]]:
    rels = ["primary", "secondary", "overall"] if ctx.dataset == "103" else ["overall"]
    return {
        rel: {
            "mAP@10": ap_at_k(ctx, scores, rel, 10),
            "mAP@50": ap_at_k(ctx, scores, rel, 50),
        }
        for rel in rels
    }
