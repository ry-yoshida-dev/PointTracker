from dataclasses import dataclass

import torch


@dataclass(frozen=True, eq=False)
class AllTrackerWindowFlows:
    """
    Dense estimates of one window from its anchor frame, with the coarse state the next window starts from.

    Attributes
    ----------
    flows : torch.Tensor
        ``(x, y)`` displacement of every pixel of the anchor frame to each frame, in padded model pixels, shape
        (S, 2, H, W).
    visibilities : torch.Tensor
        Probability that each anchor pixel is visible on each frame, shape (S, H, W).
    confidences : torch.Tensor
        Probability that each flow is accurate, shape (S, H, W).
    coarse_flows : torch.Tensor
        Refined flows at the feature resolution, in feature cells, shape (S, 2, h, w).
    coarse_logits : torch.Tensor
        Refined visibility and confidence logits at the feature resolution, shape (S, 2, h, w).
    """

    flows: torch.Tensor
    visibilities: torch.Tensor
    confidences: torch.Tensor
    coarse_flows: torch.Tensor
    coarse_logits: torch.Tensor
