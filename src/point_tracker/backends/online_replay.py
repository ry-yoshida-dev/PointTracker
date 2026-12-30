from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial

import numpy as np
from array_type import Int64Array
from image_container import ImageBatch

from ..queries import QueryPoints
from .estimate import TrackEstimate
from .offline_model import OfflineTrackingModel
from .online_model import OnlineTrackingModel


@dataclass(frozen=True, eq=False)
class OnlineReplayTrackingModel(OfflineTrackingModel):
    """
    Tracks a whole video with an online model by feeding it the frames in order.

    Each point joins on its query frame, so the forward pass gives every frame from the query frame on.
    For bidirectional tracking, a second run over the reversed video gives the frames before each query frame.

    Attributes
    ----------
    open_online_model : Callable[[], OnlineTrackingModel]
        Opens the online model for a new video, without frames and points.
    default_visibility_threshold : float
        Visibility score from which a point counts as visible, as the model's authors use it.
    is_replayed_from_first_frame : bool
        Whether a run starts on the first frame of the video, for models that track more than the queried points from
        there on, such as a support grid; otherwise it starts on the first query frame.
    """

    open_online_model: Callable[[], OnlineTrackingModel]
    default_visibility_threshold: float
    is_replayed_from_first_frame: bool = False

    def track(self, frames: ImageBatch, queries: QueryPoints, is_bidirectional: bool) -> TrackEstimate:
        """
        Replay the video forward, and backward for bidirectional tracking.

        Parameters
        ----------
        frames : ImageBatch
            RGB frames of the video, all of one size.
        queries : QueryPoints
            Points with their query frames.
        is_bidirectional : bool
            Whether frames before each query frame are tracked too.

        Returns
        -------
        TrackEstimate
            Estimate of every point on every frame; NaN before the query frame when tracking forward only.
        """
        images: list[ImageBatch] = [frames[index : index + 1] for index in range(len(frames))]
        estimate: TrackEstimate = self._replay(images, queries)
        if not is_bidirectional:
            return estimate
        return estimate.with_backward(queries, partial(self._replay, images[::-1]))

    def _replay(self, frames: Sequence[ImageBatch], queries: QueryPoints) -> TrackEstimate:
        frame_count, point_count = len(frames), len(queries)
        estimate: TrackEstimate = TrackEstimate.untracked(0, frame_count, point_count)
        if not point_count:
            return estimate
        order: Int64Array = np.argsort(queries.frame_indices, kind="stable").astype(np.int64)
        ordered: QueryPoints = queries.take(order)
        bounds: Int64Array = np.searchsorted(ordered.frame_indices, np.arange(frame_count + 1)).astype(np.int64)
        start: int = 0 if self.is_replayed_from_first_frame else int(ordered.frame_indices[0])
        tracker: OnlineTrackingModel = self.open_online_model()
        settled: list[TrackEstimate] = [
            tracker.track(frames[index], ordered.coordinates[bounds[index] : bounds[index + 1]])
            for index in range(start, frame_count)
        ]
        settled.append(tracker.finish())
        for part in settled:
            rows: slice = slice(start + part.first_frame_index, start + part.first_frame_index + part.frame_count)
            columns: Int64Array = order[: part.point_count]
            estimate.coordinates[rows, columns] = part.coordinates
            estimate.visibility_scores[rows, columns] = part.visibility_scores
        return estimate
