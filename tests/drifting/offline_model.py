import numpy as np
from array_type import Float64Array
from image_container import ImageBatch

from point_tracker import (
    OfflineTrackingModel,
    TrackEstimate,
)
from point_tracker.queries import QueryPoints

from .motion import DRIFT, SCORE


class DriftingOfflineTrackingModel(OfflineTrackingModel):
    """Offline model tracking in both directions: position = query + (t - query_frame) * DRIFT."""

    default_visibility_threshold: float = 0.5

    def track(self, frames: ImageBatch, queries: QueryPoints, is_bidirectional: bool) -> TrackEstimate:
        offsets: Float64Array = (np.arange(len(frames))[:, None] - queries.frame_indices[None, :]).astype(np.float64)
        coordinates: Float64Array = queries.coordinates[None] + offsets[..., None] * DRIFT
        return TrackEstimate(
            first_frame_index=0, coordinates=coordinates, visibility_scores=np.full(offsets.shape, SCORE)
        )
