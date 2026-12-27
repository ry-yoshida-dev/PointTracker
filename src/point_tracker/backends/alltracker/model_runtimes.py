from typing import ClassVar

import torch

from ..model_runtimes import ModelRuntimes
from .window_flows import AllTrackerWindowFlows


class AllTrackerModelRuntimes(ModelRuntimes):
    """
    The two models of an AllTracker checkpoint with the calls the tracking logic makes of them.

    Attributes
    ----------
    ENCODER : str
        Role of the model from padded frames to feature maps.
    WINDOW_REFINER : str
        Role of the model from an anchor frame and a window to dense flows, visibility and confidence.
    """

    ENCODER: ClassVar[str] = "encoder"
    WINDOW_REFINER: ClassVar[str] = "window_refiner"

    def encode(self, frames: torch.Tensor, batch_size: int) -> torch.Tensor:
        """
        Encode padded frames in batches.

        Parameters
        ----------
        frames : torch.Tensor
            RGB values in ``[0, 255]``, shape (F, 3, H, W), sides multiples of 64.
        batch_size : int
            Frames per call of the encoder.

        Returns
        -------
        torch.Tensor
            Feature maps, shape (F, C, H / 8, W / 8), on the CPU in float32.
        """
        return self.run_in_batches(self.ENCODER, "frames", frames, batch_size)["feature_maps"].float().cpu()

    def refine(
        self,
        anchor_feature_map: torch.Tensor,
        window_feature_maps: torch.Tensor,
        coarse_flows: torch.Tensor,
        coarse_logits: torch.Tensor,
    ) -> AllTrackerWindowFlows:
        """
        Estimate dense tracks of the anchor frame over a window.

        Parameters
        ----------
        anchor_feature_map : torch.Tensor
            Feature map of the anchor frame, shape (C, h, w).
        window_feature_maps : torch.Tensor
            Feature maps of the window, shape (S, C, h, w).
        coarse_flows : torch.Tensor
            Initial coarse flows, shape (S, 2, h, w).
        coarse_logits : torch.Tensor
            Initial coarse logits, shape (S, 2, h, w).

        Returns
        -------
        AllTrackerWindowFlows
            Estimates of the window, on the CPU in float32.
        """
        outputs: dict[str, torch.Tensor] = self.runtimes[self.WINDOW_REFINER].run_tensors(
            {
                "anchor_feature_map": anchor_feature_map,
                "window_feature_maps": window_feature_maps,
                "coarse_flows": coarse_flows,
                "coarse_logits": coarse_logits,
            }
        )
        return AllTrackerWindowFlows(
            flows=outputs["flows"].float().cpu(),
            visibilities=outputs["visibilities"].float().cpu(),
            confidences=outputs["confidences"].float().cpu(),
            coarse_flows=outputs["refined_coarse_flows"].float().cpu(),
            coarse_logits=outputs["refined_coarse_logits"].float().cpu(),
        )
