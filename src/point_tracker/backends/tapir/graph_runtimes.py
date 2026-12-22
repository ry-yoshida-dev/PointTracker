from collections.abc import Mapping
from dataclasses import dataclass
from typing import ClassVar

import torch
from inference_engine import GraphRuntime

from ...graphs import BatchedGraph
from .level_size import LevelSize
from .logits import TapirLogits


@dataclass(frozen=True, eq=False)
class TapirGraphRuntimes:
    """
    The TAPIR graphs, run by any runtime, with the calls the tracking logic makes of them.

    The encoder, query sampler and track refiner take feature grids of a fixed size, so they come once per feature
    level resolution, under roles suffixed with it.

    Attributes
    ----------
    graphs : Mapping[str, GraphRuntime]
        Every graph by role.
    """

    INITIAL_ESTIMATOR_ROLE: ClassVar[str] = "initial_estimator"

    graphs: Mapping[str, GraphRuntime]

    @staticmethod
    def encoder_role(size: LevelSize) -> str:
        """
        Role of the feature encoder of a level resolution.

        Parameters
        ----------
        size : LevelSize
            Level resolution.

        Returns
        -------
        str
            ``encoder_<height>x<width>``.
        """
        return f"encoder_{size.suffix}"

    @staticmethod
    def sampler_role(size: LevelSize) -> str:
        """
        Role of the query sampler of a level resolution.

        Parameters
        ----------
        size : LevelSize
            Level resolution.

        Returns
        -------
        str
            ``query_sampler_<height>x<width>``.
        """
        return f"query_sampler_{size.suffix}"

    @staticmethod
    def refiner_role(size: LevelSize) -> str:
        """
        Role of the track refiner of a refinement level resolution.

        Parameters
        ----------
        size : LevelSize
            Level resolution.

        Returns
        -------
        str
            ``track_refiner_<height>x<width>``.
        """
        return f"track_refiner_{size.suffix}"

    def encode(self, size: LevelSize, frames: torch.Tensor, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Encode frames of one level in batches.

        Parameters
        ----------
        size : LevelSize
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
        outputs: dict[str, torch.Tensor] = BatchedGraph(self.graphs[self.encoder_role(size)], "frames", batch_size).run(
            frames
        )
        return outputs["low_resolution_features"], outputs["high_resolution_features"]

    def sample(
        self, size: LevelSize, features: tuple[torch.Tensor, torch.Tensor], query_points: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Sample the features of queries on their frames.

        Parameters
        ----------
        size : LevelSize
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
        outputs: dict[str, torch.Tensor] = self.graphs[self.sampler_role(size)].run_tensors(
            {
                "low_resolution_features": features[0],
                "high_resolution_features": features[1],
                "query_points": query_points,
            }
        )
        return outputs["low_resolution_query_features"], outputs["high_resolution_query_features"]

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
        outputs: dict[str, torch.Tensor] = self.graphs[self.INITIAL_ESTIMATOR_ROLE].run_tensors(
            {
                "low_resolution_features": low_resolution_features,
                "low_resolution_query_features": low_resolution_query_features,
                "query_points": query_points,
            }
        )
        return TapirLogits(outputs["tracks"], outputs["occlusion_logits"], outputs["expected_distance_logits"])

    def refine(
        self,
        size: LevelSize,
        features: tuple[torch.Tensor, torch.Tensor],
        query_features: tuple[torch.Tensor, torch.Tensor],
        tracks: torch.Tensor,
        initial: TapirLogits,
    ) -> TapirLogits:
        """
        Refine tracks on one refinement level.

        Parameters
        ----------
        size : LevelSize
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
        outputs: dict[str, torch.Tensor] = self.graphs[self.refiner_role(size)].run_tensors(
            {
                "low_resolution_features": features[0],
                "high_resolution_features": features[1],
                "low_resolution_query_features": query_features[0],
                "high_resolution_query_features": query_features[1],
                "tracks": tracks,
                "occlusion_logits": initial.occlusion_logits,
                "expected_distance_logits": initial.expected_distance_logits,
            }
        )
        return TapirLogits(
            outputs["refined_tracks"], outputs["refined_occlusion_logits"], outputs["refined_expected_distance_logits"]
        )
