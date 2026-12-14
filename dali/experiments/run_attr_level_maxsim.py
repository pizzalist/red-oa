"""Attribute-Level MaxSim (sim -> max -> mean) with Claude Sonnet 4.6 attributes.

The unit-level text late-interaction row of Table 2:
  - Encode each attribute sentence with the OpenCLIP text encoder (per backbone)
  - Score = mean_i max_j cos(q_attr_i, c_attr_j)  (core.score_single_set_maxsim)
  - Report mAP@10 / mAP@50

The pre-time-mask score matrix is cached under
`$DALI_CACHE/attr_level_maxsim_scores/{dataset}_{backbone}.pt`, so a run that
finds the shipped cache re-derives the row in seconds and never builds the CLIP
text encoder. Pass --force to re-encode from the attributes on the GPU, as the
shipped matrix was.

Sanity anchor: mAP@10 must reproduce Table 2's Attribute-Level MaxSim row
(103 L 16.08 / g 17.71, 102 L 18.88 / g 22.40).
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import open_clip

ROOT = Path(__file__).resolve().parent
PKG = ROOT.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(PKG))
import core  # noqa: E402
import paths

SONNET_DIR = paths.PRELOAD_DIR / "claude_sonnet_4_6_batch"
OUT_PATH = paths.RESULTS_DIR / "attr_level_maxsim_sonnet_map10_map50.json"
PRETRAINING = paths.OPENCLIP_PRETRAINED
SCORE_CACHE = paths.CACHE_ROOT / "attr_level_maxsim_scores"


def load_sonnet_attr_lists(dataset: str, mode: str, expected_appnums: list[str]) -> list[list[str]]:
    path = SONNET_DIR / f"{mode}_{dataset}_claude-sonnet-4-6_attributes.pkl"
    with path.open("rb") as f:
        obj = pickle.load(f)
    texts = obj["attribute_texts"]
    appnums = obj.get("appnums")
    if appnums:
        by_app = {str(a): t for a, t in zip(appnums, texts)}
        missing = [a for a in expected_appnums if a not in by_app]
        if missing:
            raise ValueError(f"{path}: missing {len(missing)} appnums; first={missing[:3]}")
        texts = [by_app[a] for a in expected_appnums]
    elif len(texts) != len(expected_appnums):
        raise ValueError(f"{path}: {len(texts)} texts but expected {len(expected_appnums)}")
    return [core.attribute_strings(x) for x in texts]


@torch.no_grad()
def encode_attr_lists(model, tokenizer, attr_lists: list[list[str]], device: torch.device, batch_size: int = 256) -> list[torch.Tensor]:
    flat: list[str] = []
    owners: list[int] = []
    for i, attrs in enumerate(attr_lists):
        for t in attrs:
            flat.append(t)
            owners.append(i)
    dim = int(getattr(model.visual, "output_dim", 0) or model.text_projection.shape[-1])
    out: list[list[torch.Tensor]] = [[] for _ in attr_lists]
    for s in range(0, len(flat), batch_size):
        chunk = flat[s : s + batch_size]
        tokens = tokenizer(chunk).to(device)
        feats = model.encode_text(tokens)
        feats = F.normalize(feats.float(), dim=-1).cpu()
        for off, feat in enumerate(feats):
            out[owners[s + off]].append(feat)
        if (s // batch_size) % 50 == 0:
            print(f"    encoded {min(s + batch_size, len(flat))}/{len(flat)}", flush=True)
    return [
        torch.stack(rows, dim=0).to(torch.float32) if rows else torch.zeros((0, dim), dtype=torch.float32)
        for rows in out
    ]


def ap_at_k(ctx: core.EvalContext, scores: torch.Tensor, rel: str, k: int) -> float | None:
    scores = core.apply_time_mask(scores.float(), ctx)
    order = torch.argsort(scores, dim=1, descending=True)[:, :k].cpu().tolist()
    values: list[float] = []
    for qi, qid in enumerate(ctx.query_appnums):
        relevant = core.relevant_for(ctx.filtered_gt.get(str(qid), {}), rel)
        if not relevant:
            continue
        hits, p_sum = 0, 0.0
        for rank, cand_idx in enumerate(order[qi], start=1):
            if ctx.candidate_appnums[cand_idx] in relevant:
                hits += 1
                p_sum += hits / rank
        values.append(p_sum / min(len(relevant), k))
    return float(np.mean(values) * 100) if values else None


def scores_or_load(
    dataset: str,
    backbone: str,
    ctx: core.EvalContext,
    device: torch.device,
    batch_size: int,
    force: bool,
) -> torch.Tensor:
    """Pre-time-mask MaxSim matrix; ap_at_k applies the mask itself."""
    path = SCORE_CACHE / f"{dataset}_{backbone}.pt"
    if path.exists() and not force:
        print(f"  Loading score cache: {path}", flush=True)
        return torch.load(path, map_location="cpu")

    q_attrs = load_sonnet_attr_lists(dataset, "query", ctx.query_appnums)
    c_attrs = load_sonnet_attr_lists(dataset, "target_candidate_pool", ctx.candidate_appnums)
    model, _, _ = open_clip.create_model_and_transforms(backbone, pretrained=PRETRAINING[backbone])
    model.eval().to(device)
    tokenizer = open_clip.get_tokenizer(backbone)
    print(f"  encoding query attrs ({sum(len(a) for a in q_attrs)} texts)...", flush=True)
    q_embs = encode_attr_lists(model, tokenizer, q_attrs, device, batch_size)
    print(f"  encoding candidate attrs ({sum(len(a) for a in c_attrs)} texts)...", flush=True)
    c_embs = encode_attr_lists(model, tokenizer, c_attrs, device, batch_size)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print("  scoring MaxSim...", flush=True)
    scores = core.score_single_set_maxsim(ctx, q_embs, c_embs, device)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(scores.cpu(), path)
    print(f"  Saved score cache: {path}", flush=True)
    return scores


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto", help="auto | cuda | cuda:N | cpu")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--force", action="store_true", help="re-encode even if a score cache exists")
    args = parser.parse_args()

    device = core.resolve_device(args.device)
    print(f"Using device: {device}", flush=True)

    results: dict[str, Any] = {"metric": "mAP@10 / mAP@50", "method": "Attribute-Level MaxSim (sim -> max -> mean)", "results": {}}
    for backbone in ["ViT-L-14", "ViT-g-14"]:
        for dataset in ["103", "102"]:
            print(f"\n--- §{dataset} {backbone} ---", flush=True)
            ctx = core.load_context(dataset)
            scores = scores_or_load(dataset, backbone, ctx, device, args.batch_size, args.force)
            rels = ["primary", "secondary", "overall"] if dataset == "103" else ["overall"]
            cell = {rel: {"mAP@10": ap_at_k(ctx, scores, rel, 10), "mAP@50": ap_at_k(ctx, scores, rel, 50)} for rel in rels}
            results["results"].setdefault(dataset, {})[backbone] = cell
            for rel, v in cell.items():
                print(f"  {rel:10s}: mAP@10={v['mAP@10']:.2f} mAP@50={v['mAP@50']:.2f}", flush=True)
            del scores
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(results, indent=2))
    print(f"\nSaved {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
