"""Image-Level MaxSim (sim -> max -> mean): image-level drawing late interaction."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

import core

NAME = "Image-Level MaxSim (sim -> max -> mean)"
CATEGORY = "single_channel"


def score(ctx: core.EvalContext, backbone: str, device) -> "torch.Tensor":
    return core.score_channel(ctx, backbone, "View-MaxSim", device)
