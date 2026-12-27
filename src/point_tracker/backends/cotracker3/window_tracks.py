from dataclasses import dataclass

import torch


@dataclass(frozen=True, eq=False)
class CoTracker3WindowTracks:
    """
    Refined tracks of one sliding window, as logits in model coordinates.

    Attributes
    ----------
    start : int
        Index of the first frame of the window.
    coordinates : torch.Tensor
        ``(x, y)`` model coordinates, shape (S, N, 2).
    visibility_logits : torch.Tensor
        Visibility logits, shape (S, N).
    confidence_logits : torch.Tensor
        Confidence logits, shape (S, N).
    """

    start: int
    coordinates: torch.Tensor
    visibility_logits: torch.Tensor
    confidence_logits: torch.Tensor
