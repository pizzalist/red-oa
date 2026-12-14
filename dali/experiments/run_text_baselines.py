#!/usr/bin/env python3
"""Only-Text and Text+Image global baselines of Table 2, on Sonnet attributes.

Both rows pool the attribute sentences into one vector per design (mean of the
OpenCLIP text embeddings); Text+Image concatenates the pooled drawing embedding
before scoring.

Each pre-time-mask score matrix is cached under
`$DALI_CACHE/text_baseline_scores/{only_text,text_image}_{dataset}_{backbone}.pt`.
When both caches for a cell exist, the run needs neither the CLIP text encoder
nor the drawing embeddings and re-derives the rows in seconds. Pass --force to
re-encode from the attributes on the GPU, as the shipped matrices were.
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import core
import paths

PRETRAINING = paths.OPENCLIP_PRETRAINED

SONNET_DIR = paths.PRELOAD_DIR / "claude_sonnet_4_6_batch"
SCORE_CACHE = paths.CACHE_ROOT / "text_baseline_scores"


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
            raise ValueError(f"{path}: missing {len(missing)} appnums, first={missing[:3]}")
        texts = [by_app[a] for a in expected_appnums]
    elif len(texts) != len(expected_appnums):
        raise ValueError(f"{path}: {len(texts)} texts but expected {len(expected_appnums)}")
    return [core.attribute_strings(x) for x in texts]


@torch.no_grad()
def encode_attr_lists(model, tokenizer, attr_lists: list[list[str]], device: torch.device, batch_size: int) -> list[torch.Tensor]:
    flat_texts: list[str] = []
    owners: list[int] = []
    for i, attrs in enumerate(attr_lists):
        for text in attrs:
            flat_texts.append(text)
            owners.append(i)

    dim = int(getattr(model.visual, "output_dim", 0) or model.text_projection.shape[-1])
    out: list[list[torch.Tensor]] = [[] for _ in attr_lists]
    for start in range(0, len(flat_texts), batch_size):
        chunk = flat_texts[start : start + batch_size]
        tokens = tokenizer(chunk).to(device)
        feats = model.encode_text(tokens)
        feats = F.normalize(feats.float(), dim=-1).cpu()
        for offset, feat in enumerate(feats):
            out[owners[start + offset]].append(feat)
        print(f"  encoded {min(start + batch_size, len(flat_texts))}/{len(flat_texts)} texts", flush=True)

    tensors: list[torch.Tensor] = []
    for rows in out:
        if rows:
            tensors.append(torch.stack(rows, dim=0).to(torch.float32))
        else:
            tensors.append(torch.zeros((0, dim), dtype=torch.float32))
    return tensors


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


def cache_path(channel: str, dataset: str, backbone: str) -> Path:
    return SCORE_CACHE / f"{channel}_{dataset}_{backbone}.pt"


def run_cell(dataset: str, backbone: str, device: torch.device, batch_size: int, force: bool) -> dict[str, Any]:
    print(f"\n=== Sonnet global baselines §{dataset} {backbone} ===", flush=True)
    ctx = core.load_context(dataset)
    ot_path = cache_path("only_text", dataset, backbone)
    ti_path = cache_path("text_image", dataset, backbone)

    if ot_path.exists() and ti_path.exists() and not force:
        print(f"  Loading score caches: {ot_path.name}, {ti_path.name}", flush=True)
        only_text = torch.load(ot_path, map_location="cpu")
        text_image = torch.load(ti_path, map_location="cpu")
    else:
        q_attrs = load_sonnet_attr_lists(dataset, "query", ctx.query_appnums)
        c_attrs = load_sonnet_attr_lists(dataset, "target_candidate_pool", ctx.candidate_appnums)

        model, _, _ = open_clip.create_model_and_transforms(backbone, pretrained=PRETRAINING[backbone])
        model.eval().to(device)
        tokenizer = open_clip.get_tokenizer(backbone)

        print("  encoding query attributes", flush=True)
        q_text = encode_attr_lists(model, tokenizer, q_attrs, device, batch_size)
        print("  encoding candidate attributes", flush=True)
        c_text = encode_attr_lists(model, tokenizer, c_attrs, device, batch_size)

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

        qv, qm = core._pairwise_mean_vector(q_text)
        cv, cm = core._pairwise_mean_vector(c_text)
        only_text = core.pairwise_score(ctx, qv, qm, cv, cm)

        iq, ic = core.load_image_embeddings(ctx, backbone)
        qti, qtmi = core._concat_pairwise_mean(q_text, iq)
        cti, ctmi = core._concat_pairwise_mean(c_text, ic)
        text_image = core.pairwise_score(ctx, qti, qtmi, cti, ctmi)

        SCORE_CACHE.mkdir(parents=True, exist_ok=True)
        torch.save(only_text.cpu(), ot_path)
        torch.save(text_image.cpu(), ti_path)
        print(f"  Saved score caches under {SCORE_CACHE}", flush=True)

    return {
        "Only-Text (Sonnet global)": summarize(ctx, only_text),
        "Text+Image (Sonnet global)": summarize(ctx, text_image),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto", help="auto | cuda | cuda:N | cpu")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--force", action="store_true", help="re-encode even if score caches exist")
    args = parser.parse_args()

    device = core.resolve_device(args.device)
    print(f"device={device}", flush=True)
    out: dict[str, Any] = {"metric": "mAP@10 / mAP@50", "results": {}}
    for dataset in ["103", "102"]:
        out["results"][dataset] = {}
        for backbone in ["ViT-L-14", "ViT-g-14"]:
            out["results"][dataset][backbone] = run_cell(dataset, backbone, device, args.batch_size, args.force)

    out_path = paths.RESULTS_DIR / "sonnet_global_basic_baselines_map10_map50.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"\nSaved {out_path}", flush=True)
    print(json.dumps(out, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
