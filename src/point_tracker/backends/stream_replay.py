from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

import numpy as np
from array_type import Int64Array

from ..frames import VideoFrames
from ..queries import QueryPoints
from .estimate import TrackEstimate
from .stream_state import StreamTrackingState
from .video_model import VideoTrackingModel


@dataclass(frozen=True, eq=False)
class StreamReplayVideoTrackingModel(VideoTrackingModel):
    """
    Tracks a whole video with a streaming model by feeding it the frames in order.

    Each point joins the stream on its query frame, so the forward pass gives every frame from the query frame on.
    For bidirectional tracking, a second stream over the reversed video gives the frames before each query frame.

    Attributes
    ----------
    open_stream : Callable[[], StreamTrackingState]
        Opens the state of a new stream, without frames and points.
    default_visibility_threshold : float
        Visibility score from which a point counts as visible, as the model's authors use it.
    """

    open_stream: Callable[[], StreamTrackingState]
    default_visibility_threshold: float

    def track(self, frames: VideoFrames, queries: QueryPoints, is_bidirectional: bool) -> TrackEstimate:
        """
        Replay the video forward, and backward for bidirectional tracking.

        Parameters
        ----------
        frames : VideoFrames
            Frames of the video.
        queries : QueryPoints
            Points with their query frames.
        is_bidirectional : bool
            Whether frames before each query frame are tracked too.

        Returns
        -------
        TrackEstimate
            Estimate of every point on every frame; NaN before the query frame when tracking forward only.
        """
        estimate: TrackEstimate = self._replay(frames, queries)
        if not is_bidirectional:
            return estimate
        return estimate.with_backward(queries, partial(self._replay, frames.reversed()))

    def _replay(self, frames: VideoFrames, queries: QueryPoints) -> TrackEstimate:
        frame_count, point_count = len(frames), len(queries)
        estimate: TrackEstimate = TrackEstimate.untracked(0, frame_count, point_count)
        if not point_count:
            return estimate
        order: Int64Array = np.argsort(queries.frame_indices, kind="stable").astype(np.int64)
        ordered: QueryPoints = queries.take(order)
        bounds: Int64Array = np.searchsorted(ordered.frame_indices, np.arange(frame_count + 1)).astype(np.int64)
        start: int = int(ordered.frame_indices[0])
        state: StreamTrackingState = self.open_stream()
        settled: list[TrackEstimate] = [
            state.push(frames.pixels[index], ordered.coordinates[bounds[index] : bounds[index + 1]])
            for index in range(start, frame_count)
        ]
        settled.append(state.finish())
        for part in settled:
            rows: slice = slice(start + part.first_frame_index, start + part.first_frame_index + part.frame_count)
            columns: Int64Array = order[: part.point_count]
            estimate.coordinates[rows, columns] = part.coordinates
            estimate.visibility_scores[rows, columns] = part.visibility_scores
        return estimate
