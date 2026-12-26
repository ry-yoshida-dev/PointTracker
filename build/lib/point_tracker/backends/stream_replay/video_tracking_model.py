import numpy as np
from array_type import BoolArray, Int64Array

from ...frames import VideoFrames
from ...options import TrackingDirection
from ...queries import QueryPoints
from ...result import TrackEstimate
from ..stream_tracking_model import StreamTrackingModel
from ..stream_tracking_state import StreamTrackingState
from ..video_tracking_model import VideoTrackingModel


class StreamReplayVideoTrackingModel(VideoTrackingModel):
    """
    Tracks a whole video with a streaming model by feeding it the frames in order.

    Each point joins the stream on its query frame, so the forward pass gives every frame from the query frame on.
    For bidirectional tracking, a second stream over the reversed video gives the frames before each query frame.
    """

    def __init__(self, stream_model: StreamTrackingModel) -> None:
        """
        Wrap a streaming model.

        Parameters
        ----------
        stream_model : StreamTrackingModel
            Streaming model to replay the video with.
        """
        self._stream_model: StreamTrackingModel = stream_model

    @property
    def default_visibility_threshold(self) -> float:
        """
        Visibility threshold of the streaming model.

        Returns
        -------
        float
            Threshold in ``[0, 1]``.
        """
        return self._stream_model.default_visibility_threshold

    def track(self, frames: VideoFrames, queries: QueryPoints, direction: TrackingDirection) -> TrackEstimate:
        """
        Replay the video forward, and backward for bidirectional tracking.

        Parameters
        ----------
        frames : VideoFrames
            Frames of the video.
        queries : QueryPoints
            Points with their query frames.
        direction : TrackingDirection
            Whether frames before each query frame are tracked too.

        Returns
        -------
        TrackEstimate
            Estimate of every point on every frame; NaN before the query frame when tracking forward only.
        """
        estimate: TrackEstimate = self._replay(frames, queries)
        is_late: BoolArray = queries.frame_indices > 0
        if direction is TrackingDirection.FORWARD or not bool(is_late.any()):
            return estimate
        columns: Int64Array = np.flatnonzero(is_late).astype(np.int64)
        late: QueryPoints = queries.take(columns)
        backward: TrackEstimate = self._replay(frames.reversed(), late.reversed(len(frames)))
        return estimate.with_backward(backward, columns, late.frame_indices)

    def _replay(self, frames: VideoFrames, queries: QueryPoints) -> TrackEstimate:
        frame_count, point_count = len(frames), len(queries)
        estimate: TrackEstimate = TrackEstimate.untracked(0, frame_count, point_count)
        if not point_count:
            return estimate
        order: Int64Array = np.argsort(queries.frame_indices, kind="stable").astype(np.int64)
        ordered: QueryPoints = queries.take(order)
        bounds: Int64Array = np.searchsorted(ordered.frame_indices, np.arange(frame_count + 1)).astype(np.int64)
        start: int = int(ordered.frame_indices[0])
        state: StreamTrackingState = self._stream_model.start()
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
