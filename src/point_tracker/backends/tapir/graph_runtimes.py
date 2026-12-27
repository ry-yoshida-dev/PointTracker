from collections.abc import Mapping
from dataclasses import dataclass

import torch
from image_size import ImageSize
from inference_engine import GraphRuntime

from ...graphs import BatchedGraph
from ..tapir_logits import TapirLogits
from .graph_role import TapirGraphRole
from .tensor_name import TapirTensorName


@dataclass(frozen=True, eq=False)
class TapirGraphRuntimes:
    """
    The TAPIR graphs, run by any runtime, with the calls the tracking logic makes of them.

    The encoder, query sampler and track refiner take feature grids of a fixed size, so they come once per feature
    level resolution, under names suffixed with it.

    Attributes
    ----------
    graphs : Mapping[str, GraphRuntime]
        Every graph by its recorded name (``TapirGraphRole``).
    """

    graphs: Mapping[str, GraphRuntime]

    def encode(self, size: ImageSize, frames: torch.Tensor, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Encode frames of one level in batches.

        Parameters
        ----------
        size : ImageSize
            Level resolution of the frames.
        frames : torch.Tensor
            RGB values in ``[-1, 1]``, shape (F, 3, height, width).
        batch_size : int
            Frames per call of the encoder.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            Low resolution features (F, h / 8, w / 8, 256) and high resolution features (F, h / 4, w / 4, 128).
        """
        outputs: dict[str, torch.Tensor] = BatchedGraph(
            self.graphs[TapirGraphRole.ENCODER.at(size)], TapirTensorName.FRAMES, batch_size
        ).run(frames)
        return outputs[TapirTensorName.LOW_RESOLUTION_FEATURES], outputs[TapirTensorName.HIGH_RESOLUTION_FEATURES]

    def sample(
        self, size: ImageSize, features: tuple[torch.Tensor, torch.Tensor], query_points: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Sample the features of queries on their frames.

        Parameters
        ----------
        size : ImageSize
            Level resolution of the features.
        features : tuple[torch.Tensor, torch.Tensor]
            Low and high resolution features of the level.
        query_points : torch.Tensor
            ``[t, y, x]`` of each query in model coordinates, shape (N, 3).

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            Low (N, 256) and high (N, 128) resolution query features.
        """
        outputs: dict[str, torch.Tensor] = self.graphs[TapirGraphRole.QUERY_SAMPLER.at(size)].run_tensors(
            {
                TapirTensorName.LOW_RESOLUTION_FEATURES: features[0],
                TapirTensorName.HIGH_RESOLUTION_FEATURES: features[1],
                TapirTensorName.QUERY_POINTS: query_points,
            }
        )
        low_resolution: torch.Tensor = outputs[TapirTensorName.LOW_RESOLUTION_QUERY_FEATURES]
        high_resolution: torch.Tensor = outputs[TapirTensorName.HIGH_RESOLUTION_QUERY_FEATURES]
        return low_resolution, high_resolution

    def estimate(
        self,
        low_resolution_features: torch.Tensor,
        low_resolution_query_features: torch.Tensor,
        query_points: torch.Tensor,
    ) -> TapirLogits:
        """
        Estimate initial tracks from the cost volume of the initial level.

        Parameters
        ----------
        low_resolution_features : torch.Tensor
            Low resolution features of the initial level, shape (F, h, w, 256).
        low_resolution_query_features : torch.Tensor
            Low resolution query features of the initial level, shape (N, 256).
        query_points : torch.Tensor
            ``[t, y, x]`` of each query in model coordinates, shape (N, 3).

        Returns
        -------
        TapirLogits
            Initial tracks, pinned to the queries on their frames.
        """
        outputs: dict[str, torch.Tensor] = self.graphs[TapirGraphRole.INITIAL_ESTIMATOR].run_tensors(
            {
                TapirTensorName.LOW_RESOLUTION_FEATURES: low_resolution_features,
                TapirTensorName.LOW_RESOLUTION_QUERY_FEATURES: low_resolution_query_features,
                TapirTensorName.QUERY_POINTS: query_points,
            }
        )
        return TapirLogits(
            outputs[TapirTensorName.TRACKS],
            outputs[TapirTensorName.OCCLUSION_LOGITS],
            outputs[TapirTensorName.EXPECTED_DISTANCE_LOGITS],
        )

    def refine(
        self,
        size: ImageSize,
        features: tuple[torch.Tensor, torch.Tensor],
        query_features: tuple[torch.Tensor, torch.Tensor],
        tracks: torch.Tensor,
        initial: TapirLogits,
    ) -> TapirLogits:
        """
        Refine tracks on one refinement level.

        Parameters
        ----------
        size : ImageSize
            Level resolution.
        features : tuple[torch.Tensor, torch.Tensor]
            Low and high resolution features of the level.
        query_features : tuple[torch.Tensor, torch.Tensor]
            Low and high resolution query features of the level.
        tracks : torch.Tensor
            Tracks refined so far, shape (N, F, 2).
        initial : TapirLogits
            Logits of the initial estimate, which every level starts from.

        Returns
        -------
        TapirLogits
            Refined tracks and logits.
        """
        outputs: dict[str, torch.Tensor] = self.graphs[TapirGraphRole.TRACK_REFINER.at(size)].run_tensors(
            {
                TapirTensorName.LOW_RESOLUTION_FEATURES: features[0],
                TapirTensorName.HIGH_RESOLUTION_FEATURES: features[1],
                TapirTensorName.LOW_RESOLUTION_QUERY_FEATURES: query_features[0],
                TapirTensorName.HIGH_RESOLUTION_QUERY_FEATURES: query_features[1],
                TapirTensorName.TRACKS: tracks,
                TapirTensorName.OCCLUSION_LOGITS: initial.occlusion_logits,
                TapirTensorName.EXPECTED_DISTANCE_LOGITS: initial.expected_distance_logits,
            }
        )
        return TapirLogits(
            outputs[TapirTensorName.REFINED_TRACKS],
            outputs[TapirTensorName.REFINED_OCCLUSION_LOGITS],
            outputs[TapirTensorName.REFINED_EXPECTED_DISTANCE_LOGITS],
        )
