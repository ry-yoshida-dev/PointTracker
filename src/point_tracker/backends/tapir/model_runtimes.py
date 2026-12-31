from typing import ClassVar

import torch
from image_tools import ImageSize

from ..model_runtimes import ModelRuntimes
from ..tapir_logits import TapirLogits


class TapirModelRuntimes(ModelRuntimes):
    """
    The models of a TAPIR checkpoint with the calls the tracking logic makes of them.

    The encoder, query sampler and track refiner take feature grids of a fixed size, so they come once per feature
    level resolution, under names suffixed with it.

    Attributes
    ----------
    ENCODER : str
        Role of the model from frames to features, once per resolution.
    QUERY_SAMPLER : str
        Role of the model sampling the features of the queries on their frames, once per resolution.
    INITIAL_ESTIMATOR : str
        Role of the model giving initial tracks from the cost volume of the initial level.
    TRACK_REFINER : str
        Role of the model refining tracks on one level, once per resolution.
    """

    ENCODER: ClassVar[str] = "encoder"
    QUERY_SAMPLER: ClassVar[str] = "query_sampler"
    INITIAL_ESTIMATOR: ClassVar[str] = "initial_estimator"
    TRACK_REFINER: ClassVar[str] = "track_refiner"

    @staticmethod
    def get_role(role: str, size: ImageSize) -> str:
        """
        Name the model of a role that takes feature grids of one resolution.

        Parameters
        ----------
        role : str
            Role with one model per resolution.
        size : ImageSize
            Resolution of the feature level.

        Returns
        -------
        str
            Role with the resolution, e.g. ``encoder_256x256``.
        """
        return f"{role}_{size.height}x{size.width}"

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
        outputs: dict[str, torch.Tensor] = self.run_in_batches(
            self.get_role(self.ENCODER, size), "frames", frames, batch_size
        )
        return outputs["low_resolution_features"], outputs["high_resolution_features"]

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
        outputs: dict[str, torch.Tensor] = self.runtimes[self.get_role(self.QUERY_SAMPLER, size)].run_tensors(
            {
                "low_resolution_features": features[0],
                "high_resolution_features": features[1],
                "query_points": query_points,
            }
        )
        low_resolution: torch.Tensor = outputs["low_resolution_query_features"]
        high_resolution: torch.Tensor = outputs["high_resolution_query_features"]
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
        outputs: dict[str, torch.Tensor] = self.runtimes[self.INITIAL_ESTIMATOR].run_tensors(
            {
                "low_resolution_features": low_resolution_features,
                "low_resolution_query_features": low_resolution_query_features,
                "query_points": query_points,
            }
        )
        return TapirLogits(
            outputs["tracks"],
            outputs["occlusion_logits"],
            outputs["expected_distance_logits"],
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
        outputs: dict[str, torch.Tensor] = self.runtimes[self.get_role(self.TRACK_REFINER, size)].run_tensors(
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
            outputs["refined_tracks"],
            outputs["refined_occlusion_logits"],
            outputs["refined_expected_distance_logits"],
        )
