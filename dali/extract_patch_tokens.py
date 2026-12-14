#!/usr/bin/env python3
"""Extract raw image patch tokens for every query and candidate drawing.

Forwards each drawing through the OpenCLIP visual encoder once and saves the
per-patent patch tokens (after ``visual.proj``, L2-normalized) in fp16. The
cached tokens are the image branch consumed by ``run_image_patch_maxsim.py``
and ``run_dali.py`` — the encoder never needs to run again afterwards.

Reads drawings from ``paths.pair_dir(rejection)``:
  query_patents/DRW_images_crops/<appnum>/*.png
  target_candidate_pool_deeppatent2_20/DRW_images_crops/<appnum>/Segmentednew/*.png

Writes ``paths.PATCH_TOKEN_CACHE/{rejection}/{mode}_{backbone}_patches.pkl``
as {"patches": list[(n_drawings, n_patches, dim) fp16 tensor | None],
    "appnums": list[str], "backbone": str}. Checkpoints every
``--save-every`` patents, so an interrupted run resumes where it stopped.
"""
from __future__ import annotations

import argparse
import gc
import os
import pickle
import sys
import time
from pathlib import Path

import torch
import tqdm
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))

import paths

CACHE_DIR = paths.PATCH_TOKEN_CACHE

MAX_N_DRW = 10
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

PRETRAINING = paths.OPENCLIP_PRETRAINED


def cache_path(rejection: str, mode: str, backbone: str) -> Path:
    out = CACHE_DIR / rejection
    out.mkdir(parents=True, exist_ok=True)
    return out / f"{mode}_{backbone}_patches.pkl"


def list_drawings(rejection: str, mode: str) -> list[tuple[str, list[str]]]:
    pair = paths.pair_dir(rejection)
    if mode == "query":
        image_root = pair / "query_patents" / "DRW_images_crops"
    else:
        image_root = pair / "target_candidate_pool_deeppatent2_20" / "DRW_images_crops"
    appnums = sorted(os.listdir(image_root))
    out = []
    for appnum in appnums:
        sub = image_root / appnum
        if mode == "query":
            files = sorted(p for p in sub.glob("*.png"))
        else:
            seg = sub / "Segmentednew"
            files = sorted(p for p in seg.glob("*.png")) if seg.exists() else []
        out.append((appnum, [str(p) for p in files][:MAX_N_DRW]))
    return out


def load_clip_visual(backbone: str):
    """Load OpenCLIP model + preprocess; only the visual encoder is used."""
    import open_clip
    model, _, preprocess = open_clip.create_model_and_transforms(
        backbone, pretrained=PRETRAINING[backbone]
    )
    model.eval().to(DEVICE)
    return model, preprocess


def extract_patches_for_drawings(
    image_paths: list[str], preprocess, model
) -> torch.Tensor | None:
    """Returns (n_drawings, n_patches, dim) tensor, fp16, on CPU."""
    valid_imgs = []
    for path in image_paths:
        try:
            img = Image.open(path)
            if img.mode != "RGB":
                img = img.convert("RGB")
            valid_imgs.append(img)
        except Exception as e:
            print(f"  IMG LOAD FAIL {path}: {e}", flush=True)
    if not valid_imgs:
        return None

    pixel_values = torch.stack([preprocess(img) for img in valid_imgs]).to(DEVICE)
    with torch.no_grad():
        visual = model.visual
        outputs = visual.forward_intermediates(
            pixel_values, indices=1, output_fmt="NLC", normalize_intermediates=True
        )
        tokens = outputs["image_intermediates"][-1]  # (N, L, hidden)
        proj = getattr(visual, "proj", None)
        if proj is not None:
            tokens = tokens @ proj  # (N, L, contrastive_dim)
        tokens = tokens / (tokens.norm(dim=-1, keepdim=True) + 1e-8)
    return tokens.detach().to(torch.float16).cpu()


def process_split(backbone: str, rejection: str, mode: str, save_every: int = 100):
    out_path = cache_path(rejection, mode, backbone)
    print(f"\n=== {backbone} §{rejection} {mode} → {out_path.name} ===", flush=True)

    if out_path.exists():
        with out_path.open("rb") as f:
            existing = pickle.load(f)
        patches_list = list(existing.get("patches", []))
        appnums_done = list(existing.get("appnums", []))
        print(f"  Resume: {len(patches_list)} cached", flush=True)
    else:
        patches_list, appnums_done = [], []

    drawings_data = list_drawings(rejection, mode)
    n = len(drawings_data)
    print(f"  Total patents: {n}", flush=True)

    while len(patches_list) < n:
        patches_list.append(None)
        appnums_done.append("")

    model, preprocess = load_clip_visual(backbone)

    indices_to_process = [i for i, _ in enumerate(drawings_data) if patches_list[i] is None]
    print(f"  Indices to process: {len(indices_to_process)}", flush=True)
    if not indices_to_process:
        print("  Nothing to do.")
        return

    t0 = time.time()
    n_processed = 0
    for i in tqdm.tqdm(indices_to_process, desc=f"{rejection}/{mode}/{backbone}"):
        appnum, drawings = drawings_data[i]
        if not drawings:
            patches_list[i] = None  # mark missing
            appnums_done[i] = appnum
            n_processed += 1
            continue
        patches = extract_patches_for_drawings(drawings, preprocess, model)
        patches_list[i] = patches
        appnums_done[i] = appnum
        n_processed += 1

        if n_processed % save_every == 0 or n_processed == len(indices_to_process):
            tmp = out_path.with_suffix(".tmp")
            with tmp.open("wb") as f:
                pickle.dump({
                    "patches": patches_list,
                    "appnums": appnums_done,
                    "backbone": backbone,
                }, f, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(tmp, out_path)
            elapsed = time.time() - t0
            rate = n_processed / elapsed if elapsed > 0 else 0.0
            eta = (len(indices_to_process) - n_processed) / rate if rate > 0 else 0.0
            print(f"  [{n_processed}/{len(indices_to_process)}] {rate:.2f} it/s ETA {eta/60:.1f}min", flush=True)

        if n_processed > 0 and n_processed % 200 == 0 and DEVICE.type == "cuda":
            torch.cuda.empty_cache()

    del model
    gc.collect()
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbones", nargs="+", default=["ViT-L-14", "ViT-g-14"])
    parser.add_argument("--splits", nargs="*", default=None,
                        help="e.g. 103/query 103/target_candidate_pool")
    parser.add_argument("--save-every", type=int, default=100)
    args = parser.parse_args()

    all_splits = [
        ("103", "query"),
        ("103", "target_candidate_pool"),
        ("102", "query"),
        ("102", "target_candidate_pool"),
    ]
    if args.splits:
        wanted = {tuple(s.split("/")) for s in args.splits}
        splits = [s for s in all_splits if s in wanted]
    else:
        splits = all_splits

    for backbone in args.backbones:
        for rejection, mode in splits:
            try:
                process_split(backbone, rejection, mode, save_every=args.save_every)
            except Exception:
                import traceback; traceback.print_exc()
                return
    print("\nAll done.")


if __name__ == "__main__":
    main()
