#!/usr/bin/env python3
"""Table 4: DALI with each LLM attribute extractor swapped in.

For each LLM / dataset / backbone:
  1. Load cached LLM attribute/component texts.
  2. Encode attributes as CLIP per-token embeddings and concatenate per patent.
  3. Compute text-token MaxSim (Attr-Level MaxSim).
  4. Fuse with cached image-patch MaxSim scores:
       DALI = z(Attr-Level MaxSim) + z(Image-Patch MaxSim)

The script is resumable; per-token and score caches are written under paths.CACHE_ROOT.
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
sys.path.insert(0, str(ROOT))
import core
import paths
from scoring import summarize

PRETRAINING = paths.OPENCLIP_PRETRAINED

LLM_SPECS = {
    "gpt4_1": {
        "label": "GPT-4.1",
        "type": "closed",
        "dir": paths.PRELOAD_DIR / "gpt4_1",
        "query_file": "query_{dataset}_gpt-4.1_attributes.pkl",
        "candidate_file": "target_candidate_pool_{dataset}_gpt-4.1_attributes.pkl",
        "query_key": "attribute_texts",
        "candidate_key": "attribute_texts",
    },
    "qwen35_35b_a3b": {
        "label": "Qwen3.5-35B-A3B",
        "type": "open",
        "dir": paths.PRELOAD_DIR / "qwen35_35b_a3b",
        "query_file": "query_{dataset}_qwen35-35b-a3b_attributes.pkl",
        "candidate_file": "target_candidate_pool_{dataset}_qwen35-35b-a3b_attributes.pkl",
        "query_key": "attribute_texts",
        "candidate_key": "attribute_texts",
    },
    "gemini_2_5_pro": {
        "label": "Gemini 2.5 Pro",
        "type": "closed",
        "dir": paths.PRELOAD_DIR / "gemini_2_5_pro_batch",
        "query_file": "query_{dataset}_gemini-2.5-pro_attributes.pkl",
        "candidate_file": "target_candidate_pool_{dataset}_gemini-2.5-pro_attributes.pkl",
        "query_key": "attribute_texts",
        "candidate_key": "attribute_texts",
    },
    "claude_sonnet_4_6": {
        "label": "Claude Sonnet 4.6",
        "type": "closed",
        "dir": paths.PRELOAD_DIR / "claude_sonnet_4_6_batch",
        "query_file": "query_{dataset}_claude-sonnet-4-6_attributes.pkl",
        "candidate_file": "target_candidate_pool_{dataset}_claude-sonnet-4-6_attributes.pkl",
        "query_key": "attribute_texts",
        "candidate_key": "attribute_texts",
    },
}

TOKEN_CACHE = paths.ATTR_TOKEN_CACHE
SCORE_CACHE = paths.ATTR_SCORE_CACHE
PATCH_SCORE_CACHE = paths.PATCH_SCORE_CACHE


def device_from_arg(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def safe_load_pickle(path: Path) -> Any:
    if path.suffix == ".pkl":
        try:
            return core.load_pickle_cpu(path)
        except Exception:
            with path.open("rb") as handle:
                return pickle.load(handle)
    raise ValueError(path)


def word_count(text: str) -> int:
    return len(str(text).replace("\n", " ").split())


def stats_for_attr_lists(attr_lists: list[list[str]]) -> dict[str, float]:
    counts = [len(x) for x in attr_lists]
    words = [word_count(s) for attrs in attr_lists for s in attrs]
    return {
        "docs": len(attr_lists),
        "attrs_mean": float(np.mean(counts)) if counts else 0.0,
        "attrs_std": float(np.std(counts)) if counts else 0.0,
        "words_per_attr_mean": float(np.mean(words)) if words else 0.0,
        "words_per_attr_std": float(np.std(words)) if words else 0.0,
    }


def spec_paths(llm: str, dataset: str, backbone: str) -> tuple[Path, Path]:
    spec = LLM_SPECS[llm]
    base = spec.get("dirs", {}).get(dataset) or spec["dir"]
    q = base / spec["query_file"].format(dataset=dataset, backbone=backbone)
    c = base / spec["candidate_file"].format(dataset=dataset, backbone=backbone)
    return q, c


def reorder_if_appnums(
    data: dict[str, Any],
    texts: list[Any],
    expected: list[str],
    label: str,
) -> list[Any]:
    appnums = data.get("appnums")
    if not appnums:
        if len(texts) != len(expected):
            raise ValueError(f"{label}: len(texts)={len(texts)} but expected {len(expected)}")
        return texts
    if list(appnums) == list(expected):
        return texts
    by_app = {str(a): t for a, t in zip(appnums, texts)}
    missing = [a for a in expected if a not in by_app]
    if missing:
        raise ValueError(f"{label}: missing {len(missing)} appnums, first={missing[:3]}")
    return [by_app[a] for a in expected]


def load_attribute_lists(llm: str, dataset: str, backbone: str, ctx: core.EvalContext) -> tuple[list[list[str]], list[list[str]], dict[str, Any]]:
    spec = LLM_SPECS[llm]
    q_path, c_path = spec_paths(llm, dataset, backbone)
    if not q_path.exists():
        raise FileNotFoundError(q_path)
    if not c_path.exists():
        raise FileNotFoundError(c_path)
    q_data = safe_load_pickle(q_path)
    c_data = safe_load_pickle(c_path)
    def pick_texts(data: dict[str, Any], preferred: str) -> list[Any]:
        for key in [preferred, "feature_texts", "attribute_texts"]:
            if key in data:
                return data[key]
        raise KeyError(f"none of {preferred}, feature_texts, attribute_texts found; keys={list(data.keys())}")

    q_texts = pick_texts(q_data, spec["query_key"])
    c_texts = pick_texts(c_data, spec["candidate_key"])
    q_texts = reorder_if_appnums(q_data, q_texts, ctx.query_appnums, f"{llm}/{dataset}/query")
    c_texts = reorder_if_appnums(c_data, c_texts, ctx.candidate_appnums, f"{llm}/{dataset}/candidate")
    q_attrs = [core.attribute_strings(x) for x in q_texts]
    c_attrs = [core.attribute_strings(x) for x in c_texts]
    return q_attrs, c_attrs, {"query_path": str(q_path), "candidate_path": str(c_path)}


@torch.no_grad()
def encode_per_token(model, tokenizer, texts: list[str], device: torch.device, batch: int) -> list[torch.Tensor]:
    out: list[torch.Tensor] = []
    for start in range(0, len(texts), batch):
        chunk = texts[start : start + batch]
        tokens = tokenizer(chunk).to(device)
        attn_mask = tokens != 0
        cast_dtype = model.transformer.get_cast_dtype()
        x = model.token_embedding(tokens).to(cast_dtype)
        x = x + model.positional_embedding.to(cast_dtype)
        x = model.transformer(x, attn_mask=model.attn_mask)
        x = model.ln_final(x)
        if model.text_projection is not None:
            if hasattr(model.text_projection, "weight"):
                x = model.text_projection(x)
            else:
                x = x @ model.text_projection
        x = F.normalize(x, dim=-1).to(torch.float32).cpu()
        attn_mask = attn_mask.cpu()
        for b in range(x.shape[0]):
            out.append(x[b, attn_mask[b]])
    return out


def empty_token_tensor(model) -> torch.Tensor:
    projection = model.text_projection
    if hasattr(projection, "out_features"):
        dim = projection.out_features
    elif hasattr(projection, "shape"):
        dim = projection.shape[-1]
    else:
        dim = model.ln_final.normalized_shape[0]
    return torch.zeros((0, int(dim)), dtype=torch.float32)


def per_doc_tokens(model, tokenizer, attr_lists: list[list[str]], device: torch.device, batch: int) -> list[torch.Tensor]:
    out: list[torch.Tensor] = []
    for idx, attrs in enumerate(attr_lists):
        if not attrs:
            out.append(empty_token_tensor(model))
            continue
        per_attr = encode_per_token(model, tokenizer, attrs, device, batch)
        out.append(torch.cat(per_attr, dim=0))
        if (idx + 1) % 1000 == 0:
            print(f"    encoded docs {idx + 1}/{len(attr_lists)}", flush=True)
    return out


def token_cache_paths(llm: str, dataset: str, backbone: str) -> tuple[Path, Path]:
    base = TOKEN_CACHE / llm
    base.mkdir(parents=True, exist_ok=True)
    return (
        base / f"query_{dataset}_{backbone}_per_token.pkl",
        base / f"candidate_{dataset}_{backbone}_per_token.pkl",
    )


def encode_or_load_tokens(
    llm: str,
    dataset: str,
    backbone: str,
    q_attrs: list[list[str]],
    c_attrs: list[list[str]],
    device: torch.device,
    batch: int,
    force: bool,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    q_cache, c_cache = token_cache_paths(llm, dataset, backbone)
    if q_cache.exists() and c_cache.exists() and not force:
        print(f"  Loading token cache: {q_cache.name}, {c_cache.name}", flush=True)
        with q_cache.open("rb") as f:
            q_tok = pickle.load(f)
        with c_cache.open("rb") as f:
            c_tok = pickle.load(f)
        return q_tok, c_tok

    print(f"  Building CLIP {backbone} for {llm}", flush=True)
    model, _, _ = open_clip.create_model_and_transforms(backbone, pretrained=PRETRAINING[backbone])
    model.eval().to(device)
    tokenizer = open_clip.get_tokenizer(backbone)
    print("  Encoding query tokens", flush=True)
    q_tok = per_doc_tokens(model, tokenizer, q_attrs, device, batch)
    print("  Encoding candidate tokens", flush=True)
    c_tok = per_doc_tokens(model, tokenizer, c_attrs, device, batch)
    with q_cache.open("wb") as f:
        pickle.dump(q_tok, f)
    with c_cache.open("wb") as f:
        pickle.dump(c_tok, f)
    print(f"  Saved token cache: {q_cache}, {c_cache}", flush=True)
    del model
    torch.cuda.empty_cache() if device.type == "cuda" else None
    return q_tok, c_tok


def score_cache_path(llm: str, dataset: str, backbone: str) -> Path:
    base = SCORE_CACHE / llm
    base.mkdir(parents=True, exist_ok=True)
    return base / f"{dataset}_{backbone}.pt"


def clip_colbert_scores(
    q_tok: list[torch.Tensor],
    c_tok: list[torch.Tensor],
    ctx: core.EvalContext,
    device: torch.device,
    chunk: int,
) -> torch.Tensor:
    n_q, n_c = len(q_tok), len(c_tok)
    dim = next(c.shape[1] for c in c_tok if c.numel() > 0)
    scores = torch.full((n_q, n_c), float("-inf"), dtype=torch.float32)
    for cs in range(0, n_c, chunk):
        ce = min(cs + chunk, n_c)
        cb = c_tok[cs:ce]
        lens = [c.shape[0] for c in cb]
        max_len = max(lens) if lens else 0
        if max_len == 0:
            continue
        cp = torch.zeros((len(cb), max_len, dim), dtype=torch.float32)
        cm = torch.zeros((len(cb), max_len), dtype=torch.bool)
        for j, c in enumerate(cb):
            if c.shape[0] == 0:
                continue
            cp[j, : c.shape[0]] = c
            cm[j, : c.shape[0]] = True
        cp = cp.to(device)
        cm = cm.to(device)
        for qi, q in enumerate(q_tok):
            if q.shape[0] == 0:
                continue
            qg = q.to(device)
            sim = torch.einsum("md,cpd->mcp", qg, cp)
            sim = sim.masked_fill(~cm.unsqueeze(0), float("-inf"))
            scores[qi, cs:ce] = sim.max(dim=2).values.mean(dim=0).cpu()
        print(f"  ColBERT chunk {ce}/{n_c}", flush=True)
    return core.apply_time_mask(scores, ctx)


def colbert_score_or_load(
    llm: str,
    dataset: str,
    backbone: str,
    q_tok: list[torch.Tensor],
    c_tok: list[torch.Tensor],
    ctx: core.EvalContext,
    device: torch.device,
    chunk: int,
    force: bool,
) -> torch.Tensor:
    path = score_cache_path(llm, dataset, backbone)
    if path.exists() and not force:
        print(f"  Loading ColBERT score cache: {path}", flush=True)
        return torch.load(path, map_location="cpu")
    print("  Scoring text-token MaxSim", flush=True)
    scores = clip_colbert_scores(q_tok, c_tok, ctx, device, chunk)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(scores, path)
    print(f"  Saved ColBERT score cache: {path}", flush=True)
    return scores


def metrics(ctx: core.EvalContext, scores: torch.Tensor) -> dict[str, dict[str, float | None]]:
    """mAP@10 and mAP@50 — the two cutoffs the paper reports, for every row."""
    return summarize(ctx, scores)


def run_cell(
    llm: str,
    dataset: str,
    backbone: str,
    device: torch.device,
    encode_batch: int,
    score_chunk: int,
    force_tokens: bool,
    force_scores: bool,
) -> dict[str, Any]:
    print(f"\n=== {LLM_SPECS[llm]['label']} §{dataset} {backbone} ===", flush=True)
    ctx = core.load_context(dataset)
    q_attrs, c_attrs, meta = load_attribute_lists(llm, dataset, backbone, ctx)
    meta["query_stats"] = stats_for_attr_lists(q_attrs)
    meta["candidate_stats"] = stats_for_attr_lists(c_attrs)
    q_cache, c_cache = token_cache_paths(llm, dataset, backbone)
    meta["token_cache"] = {"query": str(q_cache), "candidate": str(c_cache)}
    print(
        f"  Attr stats q={meta['query_stats']['attrs_mean']:.2f}/{meta['query_stats']['words_per_attr_mean']:.1f} "
        f"c={meta['candidate_stats']['attrs_mean']:.2f}/{meta['candidate_stats']['words_per_attr_mean']:.1f}",
        flush=True,
    )
    score_path = score_cache_path(llm, dataset, backbone)
    if score_path.exists() and not force_scores:
        print(f"  Loading ColBERT score cache: {score_path}", flush=True)
        colbert = torch.load(score_path, map_location="cpu")
    else:
        q_tok, c_tok = encode_or_load_tokens(llm, dataset, backbone, q_attrs, c_attrs, device, encode_batch, force_tokens)
        colbert = colbert_score_or_load(llm, dataset, backbone, q_tok, c_tok, ctx, device, score_chunk, force_scores)
    patch_path = PATCH_SCORE_CACHE / f"{dataset}_{backbone}.pt"
    if not patch_path.exists():
        raise FileNotFoundError(
            f"missing image-patch score cache {patch_path} — produce it with "
            f"`python experiments/run_image_patch_maxsim.py --datasets {dataset} "
            f"--backbones {backbone}` first"
        )
    patch = torch.load(patch_path, map_location="cpu")
    fused = core.zscore_per_query(colbert) + core.zscore_per_query(patch)
    cell = {
        "llm_label": LLM_SPECS[llm]["label"],
        "llm_type": LLM_SPECS[llm]["type"],
        "meta": meta,
        "metrics": {
            "Attr-Level MaxSim": metrics(ctx, colbert),
            "Image-Patch MaxSim": metrics(ctx, patch),
            "DALI": metrics(ctx, fused),
        },
    }
    def fmt(m: dict[str, float | None]) -> str:
        return f"{m['mAP@10']:.2f}/{m['mAP@50']:.2f}"

    print(f"  DALI overall mAP@10/@50 = {fmt(cell['metrics']['DALI']['overall'])}", flush=True)
    if dataset == "103":
        print(f"  primary={fmt(cell['metrics']['DALI']['primary'])} "
              f"secondary={fmt(cell['metrics']['DALI']['secondary'])}", flush=True)
    return cell


def write_markdown(payload: dict[str, Any], path: Path) -> None:
    lines = [
        "# LLM Extractor Ablation Under DALI",
        "",
        "Final-method version of the LLM extractor ablation. Scores use:",
        "",
        "`DALI = z(text-token MaxSim) + z(image-patch MaxSim)`",
        "",
        "Values are `mAP@10 / mAP@50`.",
        "",
        "## Main Table",
        "",
        "| LLM | Type | §103 ViT-L | §103 ViT-g | §102 ViT-L | §102 ViT-g |",
        "|---|---|---:|---:|---:|---:|",
    ]
    llm_order = payload["config"]["llms"]
    for llm in llm_order:
        spec = LLM_SPECS[llm]
        row = [spec["label"], spec["type"]]
        for dataset, backbone in [("103", "ViT-L-14"), ("103", "ViT-g-14"), ("102", "ViT-L-14"), ("102", "ViT-g-14")]:
            cell = payload.get("results", {}).get(llm, {}).get(dataset, {}).get(backbone)
            if not cell or "metrics" not in cell:
                row.append("—")
            else:
                m = cell["metrics"]["DALI"]["overall"]
                row.append(f"{m['mAP@10']:.2f} / {m['mAP@50']:.2f}")
        lines.append(f"| {row[0]} | {row[1]} | {row[2]} | {row[3]} | {row[4]} | {row[5]} |")

    lines.extend([
        "",
        "## Attribute Granularity Stats",
        "",
        "Format: query attrs mean / candidate attrs mean; query words-per-attr / candidate words-per-attr.",
        "",
        "| LLM | §103 attrs | §103 words/attr | §102 attrs | §102 words/attr |",
        "|---|---:|---:|---:|---:|",
    ])
    for llm in llm_order:
        spec = LLM_SPECS[llm]
        vals = []
        for dataset in ["103", "102"]:
            cell = payload.get("results", {}).get(llm, {}).get(dataset, {}).get("ViT-L-14")
            if not cell or "meta" not in cell:
                vals.extend(["—", "—"])
                continue
            q = cell["meta"]["query_stats"]
            c = cell["meta"]["candidate_stats"]
            vals.extend([
                f"{q['attrs_mean']:.2f} / {c['attrs_mean']:.2f}",
                f"{q['words_per_attr_mean']:.1f} / {c['words_per_attr_mean']:.1f}",
            ])
        lines.append(f"| {spec['label']} | {vals[0]} | {vals[1]} | {vals[2]} | {vals[3]} |")

    lines.extend([
        "",
        "## §103 Primary / Secondary Breakdown",
        "",
        "| LLM | Backbone | Primary | Secondary | Overall |",
        "|---|---|---:|---:|---:|",
    ])
    for llm in llm_order:
        spec = LLM_SPECS[llm]
        for backbone in ["ViT-L-14", "ViT-g-14"]:
            cell = payload.get("results", {}).get(llm, {}).get("103", {}).get(backbone)
            if not cell or "metrics" not in cell:
                continue
            m = cell["metrics"]["DALI"]
            cells = " | ".join(
                f"{m[rel]['mAP@10']:.2f} / {m[rel]['mAP@50']:.2f}"
                for rel in ("primary", "secondary", "overall")
            )
            lines.append(f"| {spec['label']} | {backbone} | {cells} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    # Default sweep = the four extractor rows of Table 4, in table order.
    parser.add_argument("--llms", nargs="+", choices=list(LLM_SPECS),
                        default=["qwen35_35b_a3b", "gemini_2_5_pro", "gpt4_1", "claude_sonnet_4_6"])
    parser.add_argument("--datasets", nargs="+", default=["103", "102"])
    parser.add_argument("--backbones", nargs="+", default=["ViT-L-14", "ViT-g-14"])
    parser.add_argument("--device", default="auto")
    parser.add_argument("--encode-batch", type=int, default=32)
    parser.add_argument("--score-chunk", type=int, default=64)
    parser.add_argument("--force-tokens", action="store_true")
    parser.add_argument("--force-scores", action="store_true")
    parser.add_argument("--output", type=Path, default=paths.RESULTS_DIR / "llm_token_stage1_ablation.json")
    args = parser.parse_args()
    paths.ensure_dirs(args.output.parent)

    device = device_from_arg(args.device)
    print(f"Using device: {device}", flush=True)
    payload: dict[str, Any] = {
        "method": "LLM extractor ablation under DALI",
        "score_definition": "z(text-token MaxSim) + z(image-patch MaxSim)",
        "config": {
            "llms": args.llms,
            "datasets": args.datasets,
            "backbones": args.backbones,
            "device": str(device),
            "encode_batch": args.encode_batch,
            "score_chunk": args.score_chunk,
        },
        "results": {},
    }
    for llm in args.llms:
        payload["results"].setdefault(llm, {})
        for dataset in args.datasets:
            payload["results"][llm].setdefault(dataset, {})
            for backbone in args.backbones:
                try:
                    payload["results"][llm][dataset][backbone] = run_cell(
                        llm=llm,
                        dataset=dataset,
                        backbone=backbone,
                        device=device,
                        encode_batch=args.encode_batch,
                        score_chunk=args.score_chunk,
                        force_tokens=args.force_tokens,
                        force_scores=args.force_scores,
                    )
                    args.output.parent.mkdir(parents=True, exist_ok=True)
                    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
                    write_markdown(payload, args.output.with_suffix(".md"))
                except Exception as exc:
                    import traceback

                    traceback.print_exc()
                    payload["results"][llm][dataset][backbone] = {"error": repr(exc)}
                    args.output.parent.mkdir(parents=True, exist_ok=True)
                    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
                    write_markdown(payload, args.output.with_suffix(".md"))
    print(f"\nSaved {args.output}", flush=True)
    print(f"Saved {args.output.with_suffix('.md')}", flush=True)


if __name__ == "__main__":
    main()
