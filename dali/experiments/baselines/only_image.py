"""Image (sim -> mean): mean of all query-candidate drawing-image similarities."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

import core

NAME = "Image (sim -> mean)"
CATEGORY = "simple_baseline"


def score(ctx: core.EvalContext, backbone: str, device=None) -> "torch.Tensor":
    return core.score_only_image(ctx, backbone)
