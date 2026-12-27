from typing import ClassVar

import numpy as np
import torch
from array_type import Float64Array, Int64Array
from image_size import ImageSize

from ...direction import TrackingDirection
from ...frames import VideoFrames
from ...queries import QueryPoints
from ...result import TrackEstimate
from ..video_model import VideoTrackingModel
from .checkpoint_configuration import CoTracker3CheckpointConfiguration
from .graph_runtimes import CoTracker3GraphRuntimes
from .model_frame import CoTracker3ModelFrame
from .support_grid import CoTracker3SupportGrid


class CoTracker3VideoTrackingModel(VideoTrackingModel):
    """
    Offline CoTracker3: refines every point over the whole video in one window.

    The model attends to every frame at once, so points are tracked before their query frame too, whatever the
    direction. The visibility score is the visibility probability; on its own query frame a point keeps its queried
    position and counts as surely visible, as in the authors' predictor.
    """

    VISIBILITY_THRESHOLD: ClassVar[float] = 0.9

    def __init__(
        self,
        graphs: CoTracker3GraphRuntimes,
        configuration: CoTracker3CheckpointConfiguration,
        support_grid_size: int,
        frame_batch_size: int,
    ) -> None:
        """
        Run the offline checkpoint on its graphs.

        Parameters
        ----------
        graphs : CoTracker3GraphRuntimes
            Graphs of the checkpoint.
        configuration : CoTracker3CheckpointConfiguration
            Configuration of the checkpoint.
        support_grid_size : int
            Side of the grid of context points tracked from the first frame; 0 adds none.
        frame_batch_size : int
            Frames per call of the encoder.
        """
        self._graphs: CoTracker3GraphRuntimes = graphs
        self._model_size: ImageSize = configuration.model_size
        self._support_points: Float64Array = CoTracker3SupportGrid(support_grid_size).points(
            configuration.model_height, configuration.model_width
        )
        self._frame_batch_size: int = frame_batch_size

    @property
    def default_visibility_threshold(self) -> float:
        """
        Visibility probability from which the authors count a point as visible.

        Returns
        -------
        float
            0.9.
        """
        return self.VISIBILITY_THRESHOLD

    def track(self, frames: VideoFrames, queries: QueryPoints, direction: TrackingDirection) -> TrackEstimate:
        """
        Track the points through the whole video in one window.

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
        model_frame: CoTracker3ModelFrame = CoTracker3ModelFrame(
            image_size=frames.image_size, model_size=self._model_size
        )
        point_count: int = len(queries)
        query_frames: Int64Array = np.concatenate(
            [queries.frame_indices, np.zeros((len(self._support_points),), dtype=np.int64)]
        )
        model_coordinates: Float64Array = np.concatenate(
            [model_frame.to_model(queries.coordinates), self._support_points]
        )
        feature_maps: torch.Tensor = self._graphs.encode(model_frame.prepare(frames), self._frame_batch_size)
        query_frames_tensor: torch.Tensor = torch.from_numpy(query_frames)
        coordinates_tensor: torch.Tensor = torch.from_numpy(model_coordinates).float()
        track_support: torch.Tensor = self._graphs.sample(feature_maps, query_frames_tensor, coordinates_tensor)
        frame_count, track_count = len(frames), len(query_frames)
        refined, visibility_logits, _ = self._graphs.refine(
            feature_maps,
            track_support,
            coordinates_tensor[None].expand(frame_count, track_count, 2).contiguous(),
            torch.zeros(frame_count, track_count),
            torch.zeros(frame_count, track_count),
        )
        coordinates: Float64Array = model_frame.to_frame(refined[:, :point_count].double().numpy())
        scores: Float64Array = torch.sigmoid(visibility_logits[:, :point_count]).double().numpy()
        columns: Int64Array = np.arange(point_count, dtype=np.int64)
        coordinates[queries.frame_indices, columns] = queries.coordinates
        scores[queries.frame_indices, columns] = 1.0
        return TrackEstimate(first_frame_index=0, coordinates=coordinates, visibility_scores=scores)
