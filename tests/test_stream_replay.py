import numpy as np

from point_tracker import TrackingDirection, VideoFrames
from point_tracker.backends.stream_replay import StreamReplayVideoTrackingModel
from point_tracker.queries import QueryPoints

from .drifting_models import DelayedDriftingModel

QUERIES: QueryPoints = QueryPoints(
    frame_indices=np.array([3, 0, 3], dtype=np.int64),
    coordinates=np.array([[10.0, 1.0], [20.0, 2.0], [30.0, 3.0]]),
)


def test_forward_replay_starts_each_point_on_its_query_frame(frames: VideoFrames) -> None:
    estimate = StreamReplayVideoTrackingModel(DelayedDriftingModel(2)).track(frames, QUERIES, TrackingDirection.FORWARD)
    times = np.arange(len(frames), dtype=np.float64)
    np.testing.assert_allclose(estimate.coordinates[:, 1, 0], 20.0 + times)
    np.testing.assert_allclose(estimate.coordinates[3:, 0, 0], 10.0 + times[3:] - 3)
    assert bool(np.isnan(estimate.coordinates[:3, 0]).all())
    assert estimate.visibility_scores[:3, 0].max() == 0.0


def test_bidirectional_replay_fills_frames_before_the_query_backwards(frames: VideoFrames) -> None:
    estimate = StreamReplayVideoTrackingModel(DelayedDriftingModel(1)).track(
        frames, QUERIES, TrackingDirection.BIDIRECTIONAL
    )
    times = np.arange(len(frames), dtype=np.float64)
    # The reversed stream drifts towards earlier frames, so positions before the query grow backwards in time.
    expected = np.where(times < 3, 30.0 + (3 - times), 30.0 + (times - 3))
    np.testing.assert_allclose(estimate.coordinates[:, 2, 0], expected)
    assert not bool(np.isnan(estimate.coordinates).any())
