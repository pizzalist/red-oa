"""Image-Patch MaxSim (sim -> max -> mean): image↔image patch-level late interaction.

For each (query, candidate) drawing pair (multi-view):
  - Flatten all patches across all views: (V_q × 256, D) and (V_c × 256, D)
  - L2 normalize each patch
  - Score = mean_i max_j (q_patch_i · c_patch_j)

This is the strongest image-only late-interaction baseline and the image branch of Ours.
Reads per-patch embeddings from paths.PATCH_TOKEN_CACHE/{dataset}/.
"""
from __future__ import annotations
import argparse, json, pickle, sys
from pathlib import Path
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
PKG = ROOT.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(PKG))
import core
import paths
from scoring import summarize

PATCH_CACHE = paths.PATCH_TOKEN_CACHE


def flatten_normalize(patches_list, dtype=torch.float16):
    """Return list of (n_patches, D) fp16 L2-normalized tensors, on CPU."""
    out = []
    for p in patches_list:
        if p is None or p.numel() == 0:
            out.append(None)
            continue
        f = p.reshape(-1, p.shape[-1]).to(torch.float32)
        f = F.normalize(f, dim=-1).to(dtype)
        out.append(f)
    return out


def patch_maxsim_score(q_list, c_list, device, chunk=32):
    """Compute (n_q, n_c) score matrix using mean-max patch late interaction."""
    n_q, n_c = len(q_list), len(c_list)
    D = next(p.shape[1] for p in c_list if p is not None)
    scores = torch.full((n_q, n_c), float("-inf"), dtype=torch.float32)

    for qi, q in enumerate(q_list):
        if q is None or q.numel() == 0:
            continue
        qg = q.to(device)  # (Mq, D) fp16
        # Stream candidates
        for cs in range(0, n_c, chunk):
            ce = min(cs + chunk, n_c)
            cb = c_list[cs:ce]
            lens = [c.shape[0] if c is not None else 0 for c in cb]
            mp = max(lens) if lens else 0
            if mp == 0:
                continue
            cp = torch.zeros((len(cb), mp, D), dtype=qg.dtype)
            cm = torch.zeros((len(cb), mp), dtype=torch.bool)
            for j, c in enumerate(cb):
                if c is None: continue
                cp[j, :c.shape[0]] = c
                cm[j, :c.shape[0]] = True
            cp = cp.to(device)
            cm = cm.to(device)
            # sim: (Mq, n_chunk, mp)
            sim = torch.einsum("md,cpd->mcp", qg, cp)
            sim = sim.masked_fill(~cm.unsqueeze(0), float("-inf"))
            # max over candidate patches: (Mq, n_chunk)
            mx = sim.max(dim=2).values
            # mean over query patches: (n_chunk,)
            sc = mx.float().mean(dim=0).cpu()
            scores[qi, cs:ce] = sc
            del cp, cm, sim, mx
        if qi % 20 == 0:
            print(f"  q {qi}/{n_q}", flush=True)
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["103", "102"])
    parser.add_argument("--backbones", nargs="+", default=["ViT-L-14", "ViT-g-14"])
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    device = core.resolve_device(args.device)
    print(f"Using device: {device}", flush=True)

    results = {}
    for ds in args.datasets:
        ctx = core.load_context(ds)
        results[ds] = {}
        for bb in args.backbones:
            print(f"\n=== Image-Patch MaxSim §{ds} {bb} ===", flush=True)
            print("  Loading patches...", flush=True)
            q_path = PATCH_CACHE / ds / f"query_{bb}_patches.pkl"
            c_path = PATCH_CACHE / ds / f"target_candidate_pool_{bb}_patches.pkl"
            for p in (q_path, c_path):
                if not p.exists():
                    sys.exit(f"missing patch token cache {p} — produce it with "
                             f"`python extract_patch_tokens.py --backbones {bb}` first")
            q_d = pickle.load(q_path.open("rb"))
            c_d = pickle.load(c_path.open("rb"))
            print(f"  q docs: {len(q_d['patches'])}, c docs: {len(c_d['patches'])}", flush=True)
            print("  Flattening + normalizing query...", flush=True)
            q_list = flatten_normalize(q_d["patches"])
            print("  Flattening + normalizing candidates...", flush=True)
            c_list = flatten_normalize(c_d["patches"])
            del q_d, c_d
            import gc; gc.collect()
            print("  Scoring (this takes a while)...", flush=True)
            scores = patch_maxsim_score(q_list, c_list, device, chunk=32)
            scores = core.apply_time_mask(scores, ctx)
            m = summarize(ctx, scores)
            results[ds][bb] = m
            for rel, vals in m.items():
                if vals["mAP@10"] is None:
                    print(f"  {rel:10s}: —")
                else:
                    print(f"  {rel:10s}: mAP@10={vals['mAP@10']:.2f} "
                          f"mAP@50={vals['mAP@50']:.2f}", flush=True)
            # Save raw scores for later fusion with the text branch (DALI)
            score_path = paths.PATCH_SCORE_CACHE / f"{ds}_{bb}.pt"
            score_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(scores, score_path)
            print(f"  Saved scores: {score_path}", flush=True)

    out_path = paths.RESULTS_DIR / "clip_patch_maxsim_eval.json"
    paths.ensure_dirs(out_path.parent)
    json.dump(results, out_path.open("w"), indent=2)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
