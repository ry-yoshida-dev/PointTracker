from dataclasses import dataclass
from typing import ClassVar

import torch
from inference_engine import GraphRuntime

from ...graphs import BatchedGraph
from .refined_window import RefinedWindow


@dataclass(frozen=True, eq=False)
class AllTrackerGraphRuntimes:
    """
    The two AllTracker graphs, run by any runtime, with the calls the tracking logic makes of them.

    Attributes
    ----------
    encoder : GraphRuntime
        Padded frames to feature maps.
    refiner : GraphRuntime
        Dense flows, visibility and confidence from an anchor frame over a window of frames.
    """

    ENCODER_ROLE: ClassVar[str] = "encoder"
    REFINER_ROLE: ClassVar[str] = "window_refiner"

    encoder: GraphRuntime
    refiner: GraphRuntime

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
        return BatchedGraph(self.encoder, "frames", batch_size).run(frames)["feature_maps"].float().cpu()

    def refine(
        self,
        anchor_feature_map: torch.Tensor,
        window_feature_maps: torch.Tensor,
        coarse_flows: torch.Tensor,
        coarse_logits: torch.Tensor,
    ) -> RefinedWindow:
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
        RefinedWindow
            Estimates of the window, on the CPU in float32.
        """
        outputs: dict[str, torch.Tensor] = self.refiner.run_tensors(
            {
                "anchor_feature_map": anchor_feature_map,
                "window_feature_maps": window_feature_maps,
                "coarse_flows": coarse_flows,
                "coarse_logits": coarse_logits,
            }
        )
        return RefinedWindow(
            flows=outputs["flows"].float().cpu(),
            visibilities=outputs["visibilities"].float().cpu(),
            confidences=outputs["confidences"].float().cpu(),
            coarse_flows=outputs["refined_coarse_flows"].float().cpu(),
            coarse_logits=outputs["refined_coarse_logits"].float().cpu(),
        )
