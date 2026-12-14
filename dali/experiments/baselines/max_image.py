"""Image (max -> sim): element-wise max-pool drawing images, then cosine."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

import core

NAME = "Image (max -> sim)"
CATEGORY = "simple_baseline"


def score(ctx: core.EvalContext, backbone: str, device=None) -> "torch.Tensor":
    return core.score_max_image(ctx, backbone)
