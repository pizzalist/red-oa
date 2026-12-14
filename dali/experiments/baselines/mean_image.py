"""Image (mean -> sim): mean-pool drawing images, then compute cosine similarity."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

import core

NAME = "Image (mean -> sim)"
CATEGORY = "simple_baseline"


def score(ctx: core.EvalContext, backbone: str, device=None) -> "torch.Tensor":
    return core.score_mean_image(ctx, backbone)
