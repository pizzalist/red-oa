#!/usr/bin/env python3
"""Build the multi-view drawing embeddings from the raw ReD-OA images.

For each patent, up to ``MAX_N_DRW`` figure crops are encoded with the
OpenCLIP visual encoder (global image embedding, L2-normalized), giving one
(n_drawings, dim) tensor per patent. The per-split list of tensors — ordered
by sorted application number, matching ``core.load_context`` — is
written to ``paths.FP32_CACHE_DIR/{rejection}/{mode}_drw_embedding_{backbone}.pkl``,
the file every image baseline and the Text+Image row read.

Reads drawings from ``paths.pair_dir(rejection)`` (see extraction/dataset.py
for the expected layout). Skips splits whose output file already exists.
"""
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import torch
import tqdm
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "extraction"))

import paths
from extraction.dataset import OfficeActionDataset

MAX_N_DRW = 10
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

PRETRAINING = paths.OPENCLIP_PRETRAINED


def load_clip(backbone: str):
    import open_clip
    model, _, preprocess = open_clip.create_model_and_transforms(
        backbone, pretrained=PRETRAINING[backbone]
    )
    model.eval().to(DEVICE)
    return model, preprocess


def encode_drawings(image_paths: list[str], preprocess, model) -> torch.Tensor | None:
    """(n_valid_drawings, dim) L2-normalized global embeddings, or None."""
    imgs = []
    for path in image_paths:
        try:
            img = Image.open(path)
            if img.mode != "RGB":
                img = img.convert("RGB")
            imgs.append(img)
        except Exception as e:
            print(f"  IMG LOAD FAIL {path}: {e}", flush=True)
    if not imgs:
        return None
    pixel_values = torch.stack([preprocess(img) for img in imgs]).to(DEVICE)
    with torch.no_grad():
        features = model.encode_image(pixel_values)
    features = features / features.norm(dim=-1, keepdim=True)
    return features.cpu()


def process_split(backbone: str, rejection: str, mode: str) -> None:
    out_dir = paths.FP32_CACHE_DIR / rejection
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{mode}_drw_embedding_{backbone}.pkl"
    if out_path.exists():
        print(f"skip (exists): {out_path}", flush=True)
        return

    dataset = OfficeActionDataset(
        mode=mode, rejection_type=rejection, dataset_dir=paths.BENCHMARK_DIR
    )
    model, preprocess = load_clip(backbone)

    embeddings = []
    for item in tqdm.tqdm(dataset, desc=f"{rejection}/{mode}/{backbone}"):
        embeddings.append(
            encode_drawings(item["drawings"][:MAX_N_DRW], preprocess, model)
        )

    with out_path.open("wb") as f:
        pickle.dump(embeddings, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"wrote {out_path} ({len(embeddings)} patents)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbones", nargs="+", default=["ViT-L-14", "ViT-g-14"])
    parser.add_argument("--datasets", nargs="+", default=["102", "103"])
    parser.add_argument("--modes", nargs="+",
                        default=["query", "target_candidate_pool"])
    args = parser.parse_args()

    for backbone in args.backbones:
        for rejection in args.datasets:
            for mode in args.modes:
                process_split(backbone, rejection, mode)


if __name__ == "__main__":
    main()
