from dataclasses import dataclass

import torch
from inference_engine import GraphRuntime

from ...graphs import BatchedGraph
from .tensor_name import AllTrackerTensorName
from .window_flows import AllTrackerWindowFlows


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
        return (
            BatchedGraph(self.encoder, AllTrackerTensorName.FRAMES, batch_size)
            .run(frames)[AllTrackerTensorName.FEATURE_MAPS]
            .float()
            .cpu()
        )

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
        outputs: dict[str, torch.Tensor] = self.refiner.run_tensors(
            {
                AllTrackerTensorName.ANCHOR_FEATURE_MAP: anchor_feature_map,
                AllTrackerTensorName.WINDOW_FEATURE_MAPS: window_feature_maps,
                AllTrackerTensorName.COARSE_FLOWS: coarse_flows,
                AllTrackerTensorName.COARSE_LOGITS: coarse_logits,
            }
        )
        return AllTrackerWindowFlows(
            flows=outputs[AllTrackerTensorName.FLOWS].float().cpu(),
            visibilities=outputs[AllTrackerTensorName.VISIBILITIES].float().cpu(),
            confidences=outputs[AllTrackerTensorName.CONFIDENCES].float().cpu(),
            coarse_flows=outputs[AllTrackerTensorName.REFINED_COARSE_FLOWS].float().cpu(),
            coarse_logits=outputs[AllTrackerTensorName.REFINED_COARSE_LOGITS].float().cpu(),
        )
