import numpy as np
from array_type import BoolArray, Float64Array, Int64Array
from image_container import ImageBatch

from point_tracker import (
    OnlineTrackingModel,
    TrackEstimate,
)

from .motion import DRIFT, SCORE


class DelayedDriftingOnlineTrackingModel(OnlineTrackingModel):
    """Online model that settles each frame only after ``delay`` later frames."""

    def __init__(self, delay: int) -> None:
        self._delay: int = delay
        self._query_frames: list[int] = []
        self._query_coordinates: list[Float64Array] = []
        self._frame_count: int = 0
        self._settled_count: int = 0

    def track(self, frame: ImageBatch, new_coordinates: Float64Array) -> TrackEstimate:
        self._query_frames.extend([self._frame_count] * len(new_coordinates))
        self._query_coordinates.extend(new_coordinates)
        self._frame_count += 1
        return self._settle(self._frame_count - self._delay)

    def finish(self) -> TrackEstimate:
        return self._settle(self._frame_count)

    def _settle(self, end: int) -> TrackEstimate:
        start: int = self._settled_count
        end = max(end, start)
        self._settled_count = end
        query_frames: Int64Array = np.array(self._query_frames, dtype=np.int64)
        query_coordinates: Float64Array = np.array(self._query_coordinates, dtype=np.float64).reshape(-1, 2)
        offsets: Float64Array = (np.arange(start, end)[:, None] - query_frames[None, :]).astype(np.float64)
        coordinates: Float64Array = query_coordinates[None] + offsets[..., None] * DRIFT
        is_before: BoolArray = offsets < 0
        coordinates[is_before] = np.nan
        scores: Float64Array = np.where(is_before, 0.0, SCORE)
        return TrackEstimate(first_frame_index=start, coordinates=coordinates, visibility_scores=scores)
