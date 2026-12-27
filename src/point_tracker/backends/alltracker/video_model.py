import numpy as np
import torch
from array_type import BoolArray, Float64Array
from image_size import ImageSize

from ...direction import TrackingDirection
from ...frames import VideoFrames
from ...queries import QueryPoints
from ...result import TrackEstimate
from ..video_model import VideoTrackingModel
from .anchor_run import AllTrackerAnchorRun
from .checkpoint_configuration import AllTrackerCheckpointConfiguration
from .graph_runtimes import AllTrackerGraphRuntimes
from .model_frame import AllTrackerModelFrame


class AllTrackerVideoTrackingModel(VideoTrackingModel):
    """
    AllTracker over a whole video, as the authors' demo tracks the pixels of a query frame.

    Points sharing a query frame are tracked together: forward over the frames from it, and, in both directions,
    backward over the reversed frames up to it. Every frame is encoded once. The visibility score is the product of
    the visibility and confidence probabilities, as in the authors' evaluation.
    """

    def __init__(
        self,
        graphs: AllTrackerGraphRuntimes,
        configuration: AllTrackerCheckpointConfiguration,
        model_size: ImageSize | None,
        frame_batch_size: int,
    ) -> None:
        """
        Run an AllTracker checkpoint on its graphs.

        Parameters
        ----------
        graphs : AllTrackerGraphRuntimes
            Graphs of the checkpoint.
        configuration : AllTrackerCheckpointConfiguration
            Configuration of the checkpoint.
        model_size : ImageSize | None
            Size frames are resized to; ``None`` follows the authors' demo.
        frame_batch_size : int
            Frames per call of the encoder.
        """
        self._graphs: AllTrackerGraphRuntimes = graphs
        self._configuration: AllTrackerCheckpointConfiguration = configuration
        self._model_size: ImageSize | None = model_size
        self._frame_batch_size: int = frame_batch_size

    @property
    def default_visibility_threshold(self) -> float:
        """
        Score from which the authors' evaluation counts a point as visible.

        Returns
        -------
        float
            0.6.
        """
        return AllTrackerCheckpointConfiguration.VISIBILITY_THRESHOLD

    def track(self, frames: VideoFrames, queries: QueryPoints, direction: TrackingDirection) -> TrackEstimate:
        """
        Track the points of each query frame forward, and backward in both directions.

        Parameters
        ----------
        frames : VideoFrames
            Frames of the video.
        queries : QueryPoints
            Points with their query frames.
        direction : TrackingDirection
            ``FORWARD`` leaves frames before each query frame untracked.

        Returns
        -------
        TrackEstimate
            Estimate of every point on every frame.
        """
        frame_count: int = len(frames)
        estimate: TrackEstimate = TrackEstimate.untracked(0, frame_count, len(queries))
        if not len(queries):
            return estimate
        model_frame: AllTrackerModelFrame = AllTrackerModelFrame.for_frames(frames.image_size, self._model_size)
        feature_maps: torch.Tensor = self._graphs.encode(model_frame.prepare(frames), self._frame_batch_size)
        model_coordinates: Float64Array = model_frame.to_model(queries.coordinates)
        for query_frame in np.unique(queries.frame_indices).tolist():
            columns: BoolArray = queries.frame_indices == query_frame
            points: Float64Array = model_coordinates[columns]
            forward: TrackEstimate = self._run(feature_maps[query_frame:], points)
            estimate.coordinates[query_frame:, columns] = model_frame.to_frame(forward.coordinates)
            estimate.visibility_scores[query_frame:, columns] = forward.visibility_scores
            if direction is TrackingDirection.BIDIRECTIONAL and query_frame > 0:
                backward: TrackEstimate = self._run(feature_maps[: query_frame + 1].flip(0), points)
                estimate.coordinates[:query_frame, columns] = model_frame.to_frame(backward.coordinates[:0:-1])
                estimate.visibility_scores[:query_frame, columns] = backward.visibility_scores[:0:-1]
        return estimate

    def _run(self, feature_maps: torch.Tensor, points: Float64Array) -> TrackEstimate:
        run: AllTrackerAnchorRun = AllTrackerAnchorRun(self._graphs, self._configuration, feature_maps[0], points)
        estimates: list[TrackEstimate] = [run.push(feature_map) for feature_map in feature_maps]
        estimates.append(run.finish())
        return TrackEstimate.concatenate(estimates, 0, run.point_count)
