#!/usr/bin/env python3
"""DALI core: shared data loading, scoring, fusion, and metrics.

Everything the runners and experiments build on:
- Evaluation contexts (queries, candidates, dates, time-aware GT)
- Drawing embedding loading + drawing-level MaxSim scoring
- Query-wise z-score fusion (the DALI combination rule)
- Metrics (mAP@K, MRR, Primary/Secondary splits for §103)
- Shared helpers for the baseline rows of Table 2

Evaluation contexts are loaded from ``paths.FP32_CACHE_DIR/{102,103}/``.
"""
from __future__ import annotations

import io
import json
import pickle
from dataclasses import dataclass
from pathlib import Path

import torch

# ─── Paths ─────────────────────────────────────────────────────────
from paths import BENCHMARK_DIR, FP32_CACHE_DIR

CACHE_DIR = FP32_CACHE_DIR
DATE_DIR = BENCHMARK_DIR
REL_TYPES_103 = ["primary", "secondary", "overall"]

# ─── Pickle loading (handles legacy OpenAI class) ──────────────────
class _MissingOpenAIObject:
    """Placeholder so pickle doesn't fail when openai module isn't installed."""

    def __init__(self, *args, **kwargs):
        self.args = args
        self.kwargs = kwargs

    def __setstate__(self, state):
        if isinstance(state, dict):
            self.__dict__.update(state)
        else:
            self.state = state

class _OfflineUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str):
        if module.startswith("openai."):
            return _MissingOpenAIObject
        return super().find_class(module, name)

def load_pickle_cpu(path: Path):
    """Load pickle safely to CPU, handling legacy OpenAI objects."""
    original = torch.storage._load_from_bytes
    torch.storage._load_from_bytes = lambda b: torch.load(io.BytesIO(b), map_location="cpu")
    try:
        with path.open("rb") as handle:
            return _OfflineUnpickler(handle).load()
    finally:
        torch.storage._load_from_bytes = original

def load_json(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)

# ─── Normalization ─────────────────────────────────────────────────
def normalize(x: torch.Tensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    x = x.to(dtype)
    return x / (x.norm(dim=-1, keepdim=True) + 1e-8)

# ─── Context + data loading ────────────────────────────────────────
@dataclass
class EvalContext:
    dataset: str
    preload_dir: Path
    query_dates: dict
    candidate_dates: dict
    query_appnums: list[str]
    candidate_appnums: list[str]
    filtered_gt: dict

def filter_gt_by_time(
    gt: dict,
    query_appnums: list[str],
    candidate_appnums: list[str],
    query_dates: dict,
    candidate_dates: dict,
) -> dict:
    filtered = {}
    for qid in query_appnums:
        valid = {cid for cid in candidate_appnums if candidate_dates[cid] <= query_dates[qid]}
        entry = gt.get(str(qid), {})
        filtered[str(qid)] = {
            "primary": [pid for pid in entry.get("primary", []) if pid in valid],
            "secondary": [pid for pid in entry.get("secondary", []) if pid in valid],
        }
    return filtered

def load_context(dataset: str) -> EvalContext:
    preload_dir = CACHE_DIR / dataset
    dataset_name = f"oa-{dataset}-pair"
    query_dates = load_json(DATE_DIR / "query_patent_datetime.json")[dataset_name]
    candidate_dates = load_json(DATE_DIR / "target_patent_datetime.json")[dataset_name]
    query_appnums = sorted(query_dates)
    candidate_appnums = sorted(candidate_dates)
    gt = load_json(DATE_DIR / f"filtered_citation_{dataset}_design_pairs.json")
    return EvalContext(
        dataset=dataset,
        preload_dir=preload_dir,
        query_dates=query_dates,
        candidate_dates=candidate_dates,
        query_appnums=query_appnums,
        candidate_appnums=candidate_appnums,
        filtered_gt=filter_gt_by_time(gt, query_appnums, candidate_appnums, query_dates, candidate_dates),
    )

def attribute_strings(entry) -> list[str]:
    """Flatten one LLM attribute record into its list of attribute strings."""
    if not isinstance(entry, dict):
        return []
    attrs = entry.get("components") or entry.get("attributes")
    if not isinstance(attrs, dict):
        return []
    return [str(v) for v in attrs.values() if v]

def load_image_embeddings(ctx: EvalContext, backbone: str) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Load drawing visual embeddings (CLIP visual encoder on multi-view drawings)."""
    return (
        load_pickle_cpu(ctx.preload_dir / f"query_drw_embedding_{backbone}.pkl"),
        load_pickle_cpu(ctx.preload_dir / f"target_candidate_pool_drw_embedding_{backbone}.pkl"),
    )

# ─── Embedding stacking ────────────────────────────────────────────
def stack_variable_embeddings(embs: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad variable-length embedding lists to (N, max_len, dim) + mask."""
    non_empty = [x for x in embs if x is not None and x.numel() > 0]
    if not non_empty:
        raise ValueError("No embeddings found")
    dim = non_empty[0].shape[-1]
    max_len = max((x.shape[0] if x.ndim > 1 else 1) for x in non_empty)
    stacked = torch.zeros((len(embs), max_len, dim), dtype=torch.float32)
    mask = torch.zeros((len(embs), max_len), dtype=torch.bool)
    for idx, emb in enumerate(embs):
        if emb is None or emb.numel() == 0:
            continue
        emb = emb.unsqueeze(0) if emb.ndim == 1 else emb
        emb = normalize(emb)
        stacked[idx, : emb.shape[0]] = emb
        mask[idx, : emb.shape[0]] = True
    return stacked, mask

def apply_time_mask(scores: torch.Tensor, ctx: EvalContext) -> torch.Tensor:
    """Mask scores where candidate date > query date (time-aware filtering)."""
    out = scores.clone()
    for i, qid in enumerate(ctx.query_appnums):
        valid = torch.tensor(
            [ctx.candidate_dates[cid] <= ctx.query_dates[qid] for cid in ctx.candidate_appnums],
            dtype=torch.bool,
        )
        out[i] = out[i].masked_fill(~valid, float("-inf"))
    return out

# ─── Drawing-level MaxSim scoring ──────────────────────────────────
def resolve_device(name: str = "auto") -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)

def query_to_candidate_maxsim(
    q_emb: torch.Tensor | None, cand_tensor: torch.Tensor, cand_mask: torch.Tensor
) -> torch.Tensor:
    """MaxSim: for each candidate, mean over query tokens of max over candidate tokens."""
    if q_emb is None or q_emb.numel() == 0:
        return torch.full((cand_tensor.shape[0],), float("-inf"), dtype=torch.float32, device=cand_tensor.device)
    q = normalize(q_emb.unsqueeze(0) if q_emb.ndim == 1 else q_emb).to(cand_tensor.device)
    sim = torch.einsum("md,cad->mca", q, cand_tensor)
    sim = sim.masked_fill(~cand_mask.unsqueeze(0), float("-inf"))
    return sim.max(dim=2).values.mean(dim=0)

def candidate_to_query_maxsim(
    cand_tensor: torch.Tensor, cand_mask: torch.Tensor, q_emb: torch.Tensor | None
) -> torch.Tensor:
    """Symmetric direction: mean over candidate tokens of max over query tokens."""
    if q_emb is None or q_emb.numel() == 0:
        return torch.full((cand_tensor.shape[0],), float("-inf"), dtype=torch.float32, device=cand_tensor.device)
    q = normalize(q_emb.unsqueeze(0) if q_emb.ndim == 1 else q_emb).to(cand_tensor.device)
    sim = torch.einsum("cad,vd->cav", cand_tensor, q)
    valid = cand_mask.unsqueeze(-1)
    sim = sim.masked_fill(~valid, float("-inf"))
    per_c = sim.max(dim=2).values.masked_fill(~cand_mask, 0.0)
    denom = cand_mask.sum(dim=1).clamp_min(1).to(torch.float32)
    return per_c.sum(dim=1) / denom

def score_single_set_maxsim(
    ctx: EvalContext,
    q_embs: list[torch.Tensor],
    c_embs: list[torch.Tensor],
    device: torch.device,
) -> torch.Tensor:
    """Compute MaxSim scores for a single modality (Attr or View)."""
    cand_t, cand_m = stack_variable_embeddings(c_embs)
    cand_t = cand_t.to(device)
    cand_m = cand_m.to(device)
    scores = torch.empty((len(q_embs), len(c_embs)), dtype=torch.float32)
    for i, q in enumerate(q_embs):
        scores[i] = query_to_candidate_maxsim(q, cand_t, cand_m).cpu()
    return apply_time_mask(scores, ctx)

_CHANNEL_CACHE: dict[tuple, torch.Tensor] = {}

def score_channel(ctx: EvalContext, backbone: str, method: str, device: torch.device) -> torch.Tensor:
    """Score a MaxSim channel; currently 'View-MaxSim' (drawing-level MaxSim)."""
    key = (ctx.dataset, backbone, method, str(device))
    if key in _CHANNEL_CACHE:
        return _CHANNEL_CACHE[key]
    if method == "View-MaxSim":
        iq, ic = load_image_embeddings(ctx, backbone)
        scores = score_single_set_maxsim(ctx, iq, ic, device)
    else:
        raise ValueError(f"Unsupported channel: {method}")
    _CHANNEL_CACHE[key] = scores
    return scores

# ─── Fusion + promotion ────────────────────────────────────────────
def zscore_per_query(scores: torch.Tensor) -> torch.Tensor:
    """Row-wise z-score normalization (handles -inf)."""
    out = scores.clone()
    finite = torch.isfinite(out)
    n_valid = finite.sum(dim=1).clamp_min(1).to(torch.float32)
    cleaned = out.masked_fill(~finite, 0.0)
    mean = cleaned.sum(dim=1, keepdim=True) / n_valid.unsqueeze(1)
    var = ((cleaned - mean).masked_fill(~finite, 0.0).pow(2).sum(dim=1, keepdim=True) / n_valid.unsqueeze(1)).clamp_min(1e-8)
    out = (out - mean) / var.sqrt()
    return out.masked_fill(~finite, float("-inf"))

def fuse_scores(named: dict[str, torch.Tensor], weights: dict[str, float]) -> torch.Tensor:
    """z-score normalize each, weighted sum, preserving -inf where all sources are."""
    normalized = {name: zscore_per_query(s) for name, s in named.items()}
    out, finite_any = None, None
    for name, w in weights.items():
        s = normalized[name]
        ws = s.masked_fill(~torch.isfinite(s), 0.0) * w
        out = ws if out is None else out + ws
        f = torch.isfinite(s)
        finite_any = f if finite_any is None else finite_any | f
    return out.masked_fill(~finite_any, float("-inf"))

# ─── Metrics ───────────────────────────────────────────────────────
def rel_types(dataset: str) -> list[str]:
    return REL_TYPES_103 if dataset == "103" else ["overall"]

def relevant_for(entry: dict, rel: str) -> set[str]:
    if rel == "overall":
        return set(entry.get("primary", [])) | set(entry.get("secondary", []))
    return set(entry.get(rel, []))

# ─── Simple baseline helpers (Only-Text / Only-Image / Text+Image / max_image / mean_image) ─────
def _pairwise_mean_vector(embs: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """For each item, normalize tokens then mean (no re-normalize). Matches mean(q·c) semantic."""
    rows: list[torch.Tensor | None] = []
    for emb in embs:
        if emb is None or emb.numel() == 0:
            rows.append(None)
            continue
        emb = emb.unsqueeze(0) if emb.ndim == 1 else emb
        rows.append(normalize(emb).mean(dim=0))
    dim = next(row.shape[0] for row in rows if row is not None)
    result = torch.zeros((len(rows), dim), dtype=torch.float32)
    mask = torch.zeros(len(rows), dtype=torch.bool)
    for idx, row in enumerate(rows):
        if row is not None:
            result[idx] = row
            mask[idx] = True
    return result, mask

def _mean_embedding(embs: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """For each item, mean then normalize. Single vector per patent."""
    rows: list[torch.Tensor | None] = []
    for emb in embs:
        if emb is None or emb.numel() == 0:
            rows.append(None)
            continue
        emb = emb.unsqueeze(0) if emb.ndim == 1 else emb
        rows.append(normalize(emb.mean(dim=0, keepdim=True)).squeeze(0))
    dim = next(row.shape[0] for row in rows if row is not None)
    result = torch.zeros((len(rows), dim), dtype=torch.float32)
    mask = torch.zeros(len(rows), dtype=torch.bool)
    for idx, row in enumerate(rows):
        if row is not None:
            result[idx] = row
            mask[idx] = True
    return result, mask

def _max_embedding(embs: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """For each item, element-wise max over tokens, then normalize."""
    rows: list[torch.Tensor | None] = []
    for emb in embs:
        if emb is None or emb.numel() == 0:
            rows.append(None)
            continue
        emb = emb.unsqueeze(0) if emb.ndim == 1 else emb
        rows.append(normalize(emb.max(dim=0, keepdim=True).values).squeeze(0))
    dim = next(row.shape[0] for row in rows if row is not None)
    result = torch.zeros((len(rows), dim), dtype=torch.float32)
    mask = torch.zeros(len(rows), dtype=torch.bool)
    for idx, row in enumerate(rows):
        if row is not None:
            result[idx] = row
            mask[idx] = True
    return result, mask

def _concat_pairwise_mean(text_embs: list[torch.Tensor], image_embs: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """Concatenate text+image tokens, then mean."""
    rows: list[torch.Tensor | None] = []
    for text_emb, image_emb in zip(text_embs, image_embs):
        parts = []
        for emb in (text_emb, image_emb):
            if emb is None or emb.numel() == 0:
                continue
            emb = emb.unsqueeze(0) if emb.ndim == 1 else emb
            parts.append(normalize(emb))
        rows.append(torch.cat(parts, dim=0).mean(dim=0) if parts else None)
    dim = next(row.shape[0] for row in rows if row is not None)
    result = torch.zeros((len(rows), dim), dtype=torch.float32)
    mask = torch.zeros(len(rows), dtype=torch.bool)
    for idx, row in enumerate(rows):
        if row is not None:
            result[idx] = row
            mask[idx] = True
    return result, mask

def pairwise_score(
    ctx: EvalContext, q_vec: torch.Tensor, q_mask: torch.Tensor,
    c_vec: torch.Tensor, c_mask: torch.Tensor,
) -> torch.Tensor:
    """Generic dot-product scoring given single vectors per patent."""
    scores = q_vec @ c_vec.T
    scores = scores.masked_fill(~q_mask.unsqueeze(1), float("-inf"))
    scores = scores.masked_fill(~c_mask.unsqueeze(0), float("-inf"))
    return apply_time_mask(scores, ctx)

def score_only_image(ctx: EvalContext, backbone: str) -> torch.Tensor:
    """Only-Image baseline: mean pairwise on drawing embeddings."""
    iq, ic = load_image_embeddings(ctx, backbone)
    qv, qm = _pairwise_mean_vector(iq)
    cv, cm = _pairwise_mean_vector(ic)
    return pairwise_score(ctx, qv, qm, cv, cm)

def score_mean_image(ctx: EvalContext, backbone: str) -> torch.Tensor:
    """mean_image baseline: mean-pool drawing tokens then cosine."""
    iq, ic = load_image_embeddings(ctx, backbone)
    qv, qm = _mean_embedding(iq)
    cv, cm = _mean_embedding(ic)
    return pairwise_score(ctx, qv, qm, cv, cm)

def score_max_image(ctx: EvalContext, backbone: str) -> torch.Tensor:
    """max_image baseline: max-pool drawing tokens then cosine."""
    iq, ic = load_image_embeddings(ctx, backbone)
    qv, qm = _max_embedding(iq)
    cv, cm = _max_embedding(ic)
    return pairwise_score(ctx, qv, qm, cv, cm)

def query_ap_at_k(
    ctx: EvalContext, scores: torch.Tensor, rel: str, k: int = 10
) -> list[float | None]:
    """Per-query AP@k for one rel type (primary/secondary/overall).

    `None` marks a query with no ground truth of this type, so the caller can
    keep the per-query lists aligned across methods — which the paired
    significance test relies on. Aggregate mAP goes through `scoring.ap_at_k`.
    """
    scores = apply_time_mask(scores.float(), ctx)
    order = torch.argsort(scores, dim=1, descending=True)[:, :k].cpu().tolist()
    ap_values: list[float | None] = []
    for qi, qid in enumerate(ctx.query_appnums):
        relevant = relevant_for(ctx.filtered_gt.get(str(qid), {}), rel)
        if not relevant:
            ap_values.append(None)
            continue
        hits, p_sum = 0, 0.0
        for rank, cand_idx in enumerate(order[qi], start=1):
            cand = ctx.candidate_appnums[cand_idx]
            if cand in relevant:
                hits += 1
                p_sum += hits / rank
        ap_values.append(p_sum / min(len(relevant), k))
    return ap_values
