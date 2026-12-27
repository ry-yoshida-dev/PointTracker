from dataclasses import dataclass

import torch


@dataclass(frozen=True, eq=False)
class TapNextStepPrediction:
    """
    Predictions of TAPNext on one frame.

    Attributes
    ----------
    tracks : torch.Tensor
        ``(y, x)`` model coordinates of each query, shape (Q, 2).
    track_logits : torch.Tensor
        Logits of the coordinate bins, y bins then x bins, shape (Q, 2 * bins).
    visible_logits : torch.Tensor
        Visibility logits, shape (Q,).
    """

    tracks: torch.Tensor
    track_logits: torch.Tensor
    visible_logits: torch.Tensor
