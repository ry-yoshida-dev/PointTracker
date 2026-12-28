from functools import partial

import numpy as np
from array_type import Float64Array
from image_container import ImageBatch

from point_tracker import TrackEstimate
from point_tracker.backends.online_replay import OnlineReplayTrackingModel
from point_tracker.queries import QueryPoints

from .drifting import DelayedDriftingOnlineTrackingModel

QUERIES: QueryPoints = QueryPoints(
    frame_indices=np.array([3, 0, 3], dtype=np.int64),
    coordinates=np.array([[10.0, 1.0], [20.0, 2.0], [30.0, 3.0]]),
)


def test_forward_replay_starts_each_point_on_its_query_frame(frames: ImageBatch) -> None:
    estimate: TrackEstimate = OnlineReplayTrackingModel(partial(DelayedDriftingOnlineTrackingModel, 2), 0.5).track(
        frames, QUERIES, is_bidirectional=False
    )
    times: Float64Array = np.arange(len(frames), dtype=np.float64)
    np.testing.assert_allclose(estimate.coordinates[:, 1, 0], 20.0 + times)
    np.testing.assert_allclose(estimate.coordinates[3:, 0, 0], 10.0 + times[3:] - 3)
    assert bool(np.isnan(estimate.coordinates[:3, 0]).all())
    assert estimate.visibility_scores[:3, 0].max() == 0.0


def test_bidirectional_replay_fills_frames_before_the_query_backwards(frames: ImageBatch) -> None:
    estimate: TrackEstimate = OnlineReplayTrackingModel(partial(DelayedDriftingOnlineTrackingModel, 1), 0.5).track(
        frames, QUERIES, is_bidirectional=True
    )
    times: Float64Array = np.arange(len(frames), dtype=np.float64)
    # The reversed run drifts towards earlier frames, so positions before the query grow backwards in time.
    expected: Float64Array = np.where(times < 3, 30.0 + (3 - times), 30.0 + (times - 3))
    np.testing.assert_allclose(estimate.coordinates[:, 2, 0], expected)
    assert not bool(np.isnan(estimate.coordinates).any())
