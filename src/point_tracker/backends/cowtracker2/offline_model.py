from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import torch
from array_type import BoolArray, Float64Array
from cowtracker2.graphs import ClipTracks, FrameScaling, VideoTracker
from image_container import ImageBatch

from ...queries import QueryPoints
from ..estimate import TrackEstimate
from ..offline_model import OfflineTrackingModel
from .checkpoint_configuration import CowTracker2CheckpointConfiguration


@dataclass(frozen=True, eq=False)
class CowTracker2OfflineTrackingModel(OfflineTrackingModel):
    """
    CoWTracker2 over a whole video, tracked by the video tracker of the ``cowtracker2`` package.

    A point nothing can be tracked for, queried on the last frame of a forward run or in a video of one frame, is given
    its queried position there, as visible and not moving.

    Attributes
    ----------
    video_tracker : VideoTracker
        Tracker holding the models, with its support points and windows.
    configuration : CowTracker2CheckpointConfiguration
        Configuration of the checkpoint.
    """

    default_visibility_threshold = 0.6
    is_motion_estimated: ClassVar[bool] = True

    video_tracker: VideoTracker
    configuration: CowTracker2CheckpointConfiguration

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
            Estimate of every point on every frame, with motion scores.
        """
        estimate: TrackEstimate = (
            self._run(frames, queries, is_bidirectional)
            if len(frames) > 1
            else TrackEstimate.untracked(0, len(frames), len(queries), is_motion_estimated=True)
        )
        points = np.arange(len(queries))
        is_untracked: BoolArray = np.isnan(estimate.coordinates[queries.frame_indices, points]).any(axis=1)
        rows, columns = queries.frame_indices[is_untracked], points[is_untracked]
        estimate.coordinates[rows, columns] = queries.coordinates[is_untracked]
        estimate.visibility_scores[rows, columns] = 1.0
        return estimate

    def _run(self, frames: ImageBatch, queries: QueryPoints, is_bidirectional: bool) -> TrackEstimate:
        scaling: FrameScaling = FrameScaling(
            (frames.sizes.item(0, 1), frames.sizes.item(0, 0)),
            (self.configuration.model_height, self.configuration.model_width),
        )
        query_points: Float64Array = scaling.to_input(queries.coordinates)
        tracks: ClipTracks = self.video_tracker.track(
            scaling.resize(frames.pixels.permute(0, 2, 3, 1).cpu().numpy()),
            torch.from_numpy(queries.frame_indices),
            torch.from_numpy(query_points),
            is_bidirectional,
        )
        return TrackEstimate(
            first_frame_index=0,
            coordinates=scaling.to_frame(tracks.points.double().numpy()),
            visibility_scores=tracks.visibility.double().numpy(),
            motion_scores=tracks.motion.double().numpy(),
        )
