from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as functional
from array_type import Float64Array
from image_container import ImageBatch
from image_tools import ImageSize

from ...queries import QueryPoints
from ..estimate import TrackEstimate
from ..offline_model import OfflineTrackingModel
from ..tapir_logits import TapirLogits
from ..tapnet_frame_adapter import TapnetFrameAdapter
from .feature_levels import TapirFeatureLevels
from .model_runtimes import TapirModelRuntimes


@dataclass(frozen=True, eq=False)
class TapirOfflineTrackingModel(OfflineTrackingModel):
    """
    TAPIR and BootsTAPIR over a whole video.

    Each point is tracked on its own over every frame, before its query frame too, whatever the direction: an
    initial estimate from the cost volume of the initial level, refined on each refinement level in turn, the
    result being the mean over the refinement levels, as in the authors' model. The visibility score is the
    probability of being visible and well tracked.

    Attributes
    ----------
    models : TapirModelRuntimes
        Models of the checkpoint.
    model_size : ImageSize
        Size frames are resized to, which is also the coordinate space.
    levels : TapirFeatureLevels
        Resolutions of the feature levels.
    frame_batch_size : int
        Frames per call of the encoder.
    point_batch_size : int
        Points per call of the query sampler, initial estimator and track refiner.
    """

    default_visibility_threshold = 0.5

    models: TapirModelRuntimes
    model_size: ImageSize
    levels: TapirFeatureLevels
    frame_batch_size: int
    point_batch_size: int

    def track(self, frames: ImageBatch, queries: QueryPoints, is_bidirectional: bool) -> TrackEstimate:
        """
        Track every point through the whole video.

        Parameters
        ----------
        frames : ImageBatch
            RGB frames of the video, all of one size.
        queries : QueryPoints
            Points with their query frames.
        is_bidirectional : bool
            Ignored: every frame is estimated.

        Returns
        -------
        TrackEstimate
            Estimate of every point on every frame.
        """
        if not len(queries):
            return TrackEstimate.untracked(0, len(frames), 0)
        frame_adapter: TapnetFrameAdapter = TapnetFrameAdapter(
            image_size=TapnetFrameAdapter.size_of(frames), model_size=self.model_size, coordinate_size=self.model_size
        )
        model_frames: torch.Tensor = frame_adapter.prepare(frames)
        features: dict[ImageSize, tuple[torch.Tensor, torch.Tensor]] = {
            size: self.models.encode(size, self._resized(model_frames, size), self.frame_batch_size)
            for size in self.levels.distinct
        }
        model_coordinates: Float64Array = frame_adapter.to_model(queries.coordinates)
        query_points: torch.Tensor = torch.from_numpy(
            np.column_stack([queries.frame_indices, model_coordinates[:, 1], model_coordinates[:, 0]])
        ).float()
        chunks: list[TapirLogits] = [
            self._track_points(features, query_points[start : start + self.point_batch_size])
            for start in range(0, len(queries), self.point_batch_size)
        ]
        tracks: Float64Array = torch.cat([chunk.tracks for chunk in chunks]).transpose(0, 1).double().cpu().numpy()
        scores: Float64Array = (
            torch.cat([chunk.visibility_scores for chunk in chunks]).transpose(0, 1).double().cpu().numpy()
        )
        return TrackEstimate(
            first_frame_index=0,
            coordinates=frame_adapter.to_frame(tracks),
            visibility_scores=scores,
        )

    def _track_points(
        self, features: dict[ImageSize, tuple[torch.Tensor, torch.Tensor]], query_points: torch.Tensor
    ) -> TapirLogits:
        query_features: dict[ImageSize, tuple[torch.Tensor, torch.Tensor]] = {
            size: self.models.sample(size, level_features, query_points) for size, level_features in features.items()
        }
        initial_size: ImageSize = self.levels.initial
        initial: TapirLogits = self.models.estimate(
            features[initial_size][0], query_features[initial_size][0], query_points
        )
        tracks: torch.Tensor = initial.tracks
        refined: list[TapirLogits] = []
        for size in self.levels.refinements:
            level: TapirLogits = self.models.refine(size, features[size], query_features[size], tracks, initial)
            refined.append(level)
            tracks = level.tracks
        return TapirLogits(
            tracks=torch.stack([level.tracks for level in refined]).mean(dim=0).float().cpu(),
            occlusion_logits=torch.stack([level.occlusion_logits for level in refined]).mean(dim=0).float().cpu(),
            expected_distance_logits=torch.stack([level.expected_distance_logits for level in refined])
            .mean(dim=0)
            .float()
            .cpu(),
        )

    @staticmethod
    def _resized(frames: torch.Tensor, size: ImageSize) -> torch.Tensor:
        if frames.shape[2:] == (size.height, size.width):
            return frames
        return functional.interpolate(frames, size=(size.height, size.width), mode="bilinear", align_corners=False)
