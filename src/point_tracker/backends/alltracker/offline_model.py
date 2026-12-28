from dataclasses import dataclass

import numpy as np
import torch
from array_type import BoolArray, Float64Array
from image_container import ImageBatch
from image_tools import ImageSize

from ...queries import QueryPoints
from ..estimate import TrackEstimate
from ..offline_model import OfflineTrackingModel
from .anchor_run import AllTrackerAnchorRun
from .checkpoint_configuration import AllTrackerCheckpointConfiguration
from .frame_adapter import AllTrackerFrameAdapter
from .model_runtimes import AllTrackerModelRuntimes


@dataclass(frozen=True, eq=False)
class AllTrackerOfflineTrackingModel(OfflineTrackingModel):
    """
    AllTracker over a whole video, as the authors' demo tracks the pixels of a query frame.

    Points sharing a query frame are tracked together: forward over the frames from it, and, in both directions,
    backward over the reversed frames up to it. Every frame is encoded once. The visibility score is the product of
    the visibility and confidence probabilities, visible from 0.6, as in the authors' evaluation.

    Attributes
    ----------
    models : AllTrackerModelRuntimes
        Models of the checkpoint.
    configuration : AllTrackerCheckpointConfiguration
        Configuration of the checkpoint.
    model_size : ImageSize | None
        Size frames are resized to; ``None`` follows the authors' demo.
    frame_batch_size : int
        Frames per call of the encoder.
    """

    default_visibility_threshold = 0.6

    models: AllTrackerModelRuntimes
    configuration: AllTrackerCheckpointConfiguration
    model_size: ImageSize | None
    frame_batch_size: int

    def track(self, frames: ImageBatch, queries: QueryPoints, is_bidirectional: bool) -> TrackEstimate:
        """
        Track the points of each query frame forward, and backward in both directions.

        Parameters
        ----------
        frames : ImageBatch
            RGB frames of the video, all of one size.
        queries : QueryPoints
            Points with their query frames.
        is_bidirectional : bool
            False leaves frames before each query frame untracked.

        Returns
        -------
        TrackEstimate
            Estimate of every point on every frame.
        """
        frame_count: int = len(frames)
        estimate: TrackEstimate = TrackEstimate.untracked(0, frame_count, len(queries))
        if not len(queries):
            return estimate
        image_size: ImageSize = AllTrackerFrameAdapter.size_of(frames)
        frame_adapter: AllTrackerFrameAdapter = AllTrackerFrameAdapter.for_frames(image_size, self.model_size)
        feature_maps: torch.Tensor = self.models.encode(frame_adapter.prepare(frames), self.frame_batch_size)
        model_coordinates: Float64Array = frame_adapter.to_model(queries.coordinates)
        for query_frame in np.unique(queries.frame_indices).tolist():
            columns: BoolArray = queries.frame_indices == query_frame
            points: Float64Array = model_coordinates[columns]
            forward: TrackEstimate = self._run(feature_maps[query_frame:], points)
            estimate.coordinates[query_frame:, columns] = frame_adapter.to_frame(forward.coordinates)
            estimate.visibility_scores[query_frame:, columns] = forward.visibility_scores
            if is_bidirectional and query_frame > 0:
                backward: TrackEstimate = self._run(feature_maps[: query_frame + 1].flip(0), points)
                estimate.coordinates[:query_frame, columns] = frame_adapter.to_frame(backward.coordinates[:0:-1])
                estimate.visibility_scores[:query_frame, columns] = backward.visibility_scores[:0:-1]
        return estimate

    def _run(self, feature_maps: torch.Tensor, points: Float64Array) -> TrackEstimate:
        run: AllTrackerAnchorRun = AllTrackerAnchorRun(self.models, self.configuration, feature_maps[0], points)
        estimates: list[TrackEstimate] = [run.push(feature_map) for feature_map in feature_maps]
        estimates.append(run.finish())
        return TrackEstimate.concatenate(estimates, 0, run.point_count)
