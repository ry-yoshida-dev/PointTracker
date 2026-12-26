from dataclasses import dataclass
from typing import ClassVar

import torch
from inference_engine import GraphRuntime

from ...graphs import BatchedGraph


@dataclass(frozen=True, eq=False)
class CoTracker3GraphRuntimes:
    """
    The three CoTracker3 graphs, run by any runtime, with the calls the tracking logic makes of them.

    Attributes
    ----------
    encoder : GraphRuntime
        ``FrameEncoder``: frames at the model resolution to normalized feature maps.
    sampler : GraphRuntime
        ``TrackFeatureSampler``: support features of the queries on their frames.
    refiner : GraphRuntime
        ``WindowRefiner``: iterative refinement of tracks over a window of frames.
    """

    ENCODER_ROLE: ClassVar[str] = "encoder"
    SAMPLER_ROLE: ClassVar[str] = "track_feature_sampler"
    REFINER_ROLE: ClassVar[str] = "window_refiner"

    encoder: GraphRuntime
    sampler: GraphRuntime
    refiner: GraphRuntime

    def encode(self, frames: torch.Tensor, batch_size: int) -> torch.Tensor:
        """
        Encode frames in batches.

        Parameters
        ----------
        frames : torch.Tensor
            Values in ``[0, 255]`` at the model resolution, shape (F, 3, h, w).
        batch_size : int
            Frames per call of the encoder.

        Returns
        -------
        torch.Tensor
            Feature maps, shape (F, C, h / 4, w / 4).
        """
        return BatchedGraph(self.encoder, "frames", batch_size).run(frames)["feature_maps"]

    def sample(
        self, feature_maps: torch.Tensor, query_frames: torch.Tensor, query_coordinates: torch.Tensor
    ) -> torch.Tensor:
        """
        Sample the support features of queries.

        Parameters
        ----------
        feature_maps : torch.Tensor
            Feature maps of a window, shape (S, C, h, w).
        query_frames : torch.Tensor
            Frame of each query within the window, int64, shape (N,).
        query_coordinates : torch.Tensor
            ``(x, y)`` model coordinates of each query, shape (N, 2).

        Returns
        -------
        torch.Tensor
            Support features, shape (L, N, P, C).
        """
        return self.sampler.run_tensors(
            {"feature_maps": feature_maps, "query_frames": query_frames, "query_coordinates": query_coordinates}
        )["track_support"]

    def refine(
        self,
        feature_maps: torch.Tensor,
        track_support: torch.Tensor,
        coordinates: torch.Tensor,
        visibility_logits: torch.Tensor,
        confidence_logits: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Refine tracks over a window.

        Parameters
        ----------
        feature_maps : torch.Tensor
            Feature maps of the window, shape (S, C, h, w).
        track_support : torch.Tensor
            Support features of every track, zero for tracks not started in the window, shape (L, N, P, C).
        coordinates : torch.Tensor
            Initial ``(x, y)`` model coordinates, shape (S, N, 2).
        visibility_logits : torch.Tensor
            Initial visibility logits, shape (S, N).
        confidence_logits : torch.Tensor
            Initial confidence logits, shape (S, N).

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]
            Refined coordinates (S, N, 2), visibility logits (S, N) and confidence logits (S, N), on the CPU in
            float32.
        """
        outputs: dict[str, torch.Tensor] = self.refiner.run_tensors(
            {
                "feature_maps": feature_maps,
                "track_support": track_support,
                "coordinates": coordinates,
                "visibility_logits": visibility_logits,
                "confidence_logits": confidence_logits,
            }
        )
        return (
            outputs["refined_coordinates"].float().cpu(),
            outputs["refined_visibility_logits"].float().cpu(),
            outputs["refined_confidence_logits"].float().cpu(),
        )
