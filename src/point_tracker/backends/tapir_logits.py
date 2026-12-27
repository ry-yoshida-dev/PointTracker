from dataclasses import dataclass

import torch


@dataclass(frozen=True, eq=False)
class TapirLogits:
    """
    Tracks of TAPIR with the logits of its two heads, points first.

    Attributes
    ----------
    tracks : torch.Tensor
        ``(x, y)`` model coordinates, shape (N, F, 2).
    occlusion_logits : torch.Tensor
        Higher where a point is more likely occluded, shape (N, F).
    expected_distance_logits : torch.Tensor
        Higher where a track is more likely far from the truth, shape (N, F).
    """

    tracks: torch.Tensor
    occlusion_logits: torch.Tensor
    expected_distance_logits: torch.Tensor

    @property
    def visibility_scores(self) -> torch.Tensor:
        """
        Probability that each point is visible and well tracked, as the authors score it.

        Returns
        -------
        torch.Tensor
            ``(1 - sigmoid(occlusion)) * (1 - sigmoid(expected_distance))``, shape (N, F).
        """
        return (1.0 - torch.sigmoid(self.occlusion_logits)) * (1.0 - torch.sigmoid(self.expected_distance_logits))
