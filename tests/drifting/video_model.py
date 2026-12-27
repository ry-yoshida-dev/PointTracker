import numpy as np
from array_type import Float64Array

from point_tracker import (
    TrackEstimate,
    TrackingDirection,
    VideoFrames,
    VideoTrackingModel,
)
from point_tracker.queries import QueryPoints

from .motion import DRIFT, SCORE


class DriftingVideoTrackingModel(VideoTrackingModel):
    """Offline model tracking in both directions: position = query + (t - query_frame) * DRIFT."""

    @property
    def default_visibility_threshold(self) -> float:
        return 0.5

    def track(self, frames: VideoFrames, queries: QueryPoints, direction: TrackingDirection) -> TrackEstimate:
        offsets: Float64Array = (np.arange(len(frames))[:, None] - queries.frame_indices[None, :]).astype(np.float64)
        coordinates: Float64Array = queries.coordinates[None] + offsets[..., None] * DRIFT
        return TrackEstimate(
            first_frame_index=0, coordinates=coordinates, visibility_scores=np.full(offsets.shape, SCORE)
        )
