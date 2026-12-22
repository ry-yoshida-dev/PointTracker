from typing import ClassVar

import numpy as np
import torch
import torch.nn.functional as functional
from array_type import Float64Array

from ...frames import VideoFrames
from ...image_size import ImageSize
from ...options import TrackingDirection
from ...queries import QueryPoints
from ...resizing import TapnetModelFrame
from ...result import TrackEstimate
from ..video_tracking_model import VideoTrackingModel
from .feature_levels import FeatureLevels
from .graph_runtimes import TapirGraphRuntimes
from .level_size import LevelSize
from .logits import TapirLogits


class TapirVideoTrackingModel(VideoTrackingModel):
    """
    TAPIR and BootsTAPIR over a whole video.

    Each point is tracked on its own over every frame, before its query frame too, whatever the direction: an
    initial estimate from the cost volume of the initial level, refined on each refinement level in turn, the
    result being the mean over the refinement levels, as in the authors' model. The visibility score is the
    probability of being visible and well tracked.
    """

    VISIBILITY_THRESHOLD: ClassVar[float] = 0.5

    def __init__(
        self,
        graphs: TapirGraphRuntimes,
        model_size: ImageSize,
        levels: FeatureLevels,
        frame_batch_size: int,
        point_batch_size: int,
    ) -> None:
        """
        Run a TAPIR checkpoint on its graphs.

        Parameters
        ----------
        graphs : TapirGraphRuntimes
            Graphs of the checkpoint.
        model_size : ImageSize
            Size frames are resized to, which is also the coordinate space.
        levels : FeatureLevels
            Resolutions of the feature levels.
        frame_batch_size : int
            Frames per call of the encoder.
        point_batch_size : int
            Points per call of the query sampler, initial estimator and track refiner.
        """
        self._graphs: TapirGraphRuntimes = graphs
        self._model_size: ImageSize = model_size
        self._levels: FeatureLevels = levels
        self._frame_batch_size: int = frame_batch_size
        self._point_batch_size: int = point_batch_size

    @property
    def default_visibility_threshold(self) -> float:
        """
        Visibility probability from which the authors count a point as visible.

        Returns
        -------
        float
            0.5.
        """
        return self.VISIBILITY_THRESHOLD

    def track(self, frames: VideoFrames, queries: QueryPoints, direction: TrackingDirection) -> TrackEstimate:
        """
        Track every point through the whole video.

        Parameters
        ----------
        frames : VideoFrames
            Frames of the video.
        queries : QueryPoints
            Points with their query frames.
        direction : TrackingDirection
            Ignored: every frame is estimated.

        Returns
        -------
        TrackEstimate
            Estimate of every point on every frame.
        """
        if not len(queries):
            return TrackEstimate.untracked(0, len(frames), 0)
        model_frame: TapnetModelFrame = TapnetModelFrame(
            image_size=frames.image_size, model_size=self._model_size, coordinate_size=self._model_size
        )
        model_frames: torch.Tensor = model_frame.prepare(frames)
        features: dict[LevelSize, tuple[torch.Tensor, torch.Tensor]] = {
            size: self._graphs.encode(size, self._resized(model_frames, size), self._frame_batch_size)
            for size in self._levels.distinct
        }
        model_coordinates: Float64Array = model_frame.to_model(queries.coordinates)
        query_points: torch.Tensor = torch.from_numpy(
            np.column_stack([queries.frame_indices, model_coordinates[:, 1], model_coordinates[:, 0]])
        ).float()
        chunks: list[TapirLogits] = [
            self._track_points(features, query_points[start : start + self._point_batch_size])
            for start in range(0, len(queries), self._point_batch_size)
        ]
        tracks: Float64Array = torch.cat([chunk.tracks for chunk in chunks]).transpose(0, 1).double().cpu().numpy()
        scores: Float64Array = (
            torch.cat([chunk.visibility_scores for chunk in chunks]).transpose(0, 1).double().cpu().numpy()
        )
        return TrackEstimate(
            first_frame_index=0,
            coordinates=model_frame.to_frame(tracks),
            visibility_scores=scores,
        )

    def _track_points(
        self, features: dict[LevelSize, tuple[torch.Tensor, torch.Tensor]], query_points: torch.Tensor
    ) -> TapirLogits:
        query_features: dict[LevelSize, tuple[torch.Tensor, torch.Tensor]] = {
            size: self._graphs.sample(size, level_features, query_points) for size, level_features in features.items()
        }
        initial_size: LevelSize = self._levels.initial
        initial: TapirLogits = self._graphs.estimate(
            features[initial_size][0], query_features[initial_size][0], query_points
        )
        tracks: torch.Tensor = initial.tracks
        refined: list[TapirLogits] = []
        for size in self._levels.refinements:
            level: TapirLogits = self._graphs.refine(size, features[size], query_features[size], tracks, initial)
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
    def _resized(frames: torch.Tensor, size: LevelSize) -> torch.Tensor:
        if frames.shape[2:] == (size.height, size.width):
            return frames
        return functional.interpolate(frames, size=(size.height, size.width), mode="bilinear", align_corners=False)
