import numpy as np
import pytest
from image_container import ImageBatch
from image_tools import ImageSize
from PIL import Image

from point_tracker import CoordinatesPointSelector, OnlinePointTracker, PointFrame, PointTracks

from .conftest import FRAME_HEIGHT, FRAME_WIDTH, SETTLING_DELAY


def test_tracker_settles_frames_after_the_delay(online_tracker: OnlinePointTracker, frames: ImageBatch) -> None:
    settled: list[PointFrame] = []
    for index in range(len(frames)):
        selector: CoordinatesPointSelector | None = (
            CoordinatesPointSelector.from_coordinates([(5.0, 5.0)]) if index in (0, 3) else None
        )
        new_frames: tuple[PointFrame, ...] = online_tracker.track(frames[index], selector)
        assert len(new_frames) == (1 if index >= SETTLING_DELAY else 0)
        settled.extend(new_frames)
    settled.extend(online_tracker.finish())
    assert [frame.frame_index for frame in settled] == list(range(len(frames)))
    np.testing.assert_array_equal(online_tracker.point_ids, [0, 1])
    np.testing.assert_array_equal(online_tracker.query_frame_indices, [0, 3])
    tracks: PointTracks = PointTracks.from_frames(settled, online_tracker.query_frame_indices)
    np.testing.assert_array_equal(tracks.query_frame_indices, [0, 3])
    np.testing.assert_allclose(tracks.coordinates[-1], settled[-1].coordinates)
    last: PointFrame = settled[-1]
    np.testing.assert_allclose(last.coordinates[:, 0], [5.0 + 5, 5.0 + 2])
    early: PointFrame = settled[1]
    assert len(early) == 2
    assert bool(np.isnan(early.coordinates[1]).all()) and not bool(early.is_visible[1])


def test_finished_tracker_rejects_frames(online_tracker: OnlinePointTracker, frames: ImageBatch) -> None:
    online_tracker.track(frames[0])
    online_tracker.finish()
    assert online_tracker.is_finished
    with pytest.raises(ValueError, match="finished"):
        online_tracker.track(frames[1])


def test_tracker_rejects_other_frame_size(online_tracker: OnlinePointTracker, frames: ImageBatch) -> None:
    online_tracker.track(frames[0])
    with pytest.raises(ValueError, match="frames must be"):
        online_tracker.track(Image.new("RGB", (3, 3)))


def test_tracker_for_a_new_video_starts_without_frames_and_points(
    online_tracker: OnlinePointTracker, frames: ImageBatch
) -> None:
    selector: CoordinatesPointSelector = CoordinatesPointSelector.from_coordinates([(5.0, 5.0)])
    online_tracker.track(frames[0], selector)

    other: OnlinePointTracker = online_tracker.for_new_video()
    other.track(Image.new("RGB", (3, 3)))

    assert (online_tracker.frame_count, len(online_tracker.point_ids)) == (1, 1)
    assert (other.frame_count, len(other.point_ids)) == (1, 0)
    assert other.license is online_tracker.license
    assert other.visibility_threshold == online_tracker.visibility_threshold


def test_a_video_without_frames_finishes_without_results(online_tracker: OnlinePointTracker) -> None:
    assert online_tracker.image_size is None and not online_tracker.is_finished
    assert online_tracker.finish() == ()
    with pytest.raises(ValueError, match="finished"):
        online_tracker.finish()


def test_a_rejected_query_leaves_the_tracker_as_it_was(online_tracker: OnlinePointTracker, frames: ImageBatch) -> None:
    online_tracker.track(frames[0], CoordinatesPointSelector.from_coordinates([(5.0, 5.0)]))
    with pytest.raises(ValueError, match="lie in"):
        online_tracker.track(frames[1], CoordinatesPointSelector.from_coordinates([(-1.0, 5.0)]))

    assert online_tracker.image_size == ImageSize(width=FRAME_WIDTH, height=FRAME_HEIGHT)
    assert (online_tracker.frame_count, len(online_tracker.point_ids)) == (1, 1)
