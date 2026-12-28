import numpy as np
import pytest
from PIL import Image

from point_tracker import CoordinatesPointSelector, PointFrame, PointTracker, PointTracks, TrackingStream, VideoFrames

from .conftest import STREAM_DELAY


def test_stream_settles_frames_after_the_delay(tracker: PointTracker, frames: VideoFrames) -> None:
    stream: TrackingStream = tracker.start_stream()
    settled: list[PointFrame] = []
    for index, pixels in enumerate(frames):
        selector: CoordinatesPointSelector | None = (
            CoordinatesPointSelector.from_coordinates([(5.0, 5.0)]) if index in (0, 3) else None
        )
        new_frames: tuple[PointFrame, ...] = stream.push(Image.fromarray(pixels), selector)
        assert len(new_frames) == (1 if index >= STREAM_DELAY else 0)
        settled.extend(new_frames)
    settled.extend(stream.finish())
    assert [frame.frame_index for frame in settled] == list(range(len(frames)))
    np.testing.assert_array_equal(stream.point_ids, [0, 1])
    np.testing.assert_array_equal(stream.query_frame_indices, [0, 3])
    tracks: PointTracks = PointTracks.from_frames(settled, stream.query_frame_indices)
    np.testing.assert_array_equal(tracks.query_frame_indices, [0, 3])
    np.testing.assert_allclose(tracks.coordinates[-1], settled[-1].coordinates)
    last: PointFrame = settled[-1]
    np.testing.assert_allclose(last.coordinates[:, 0], [5.0 + 5, 5.0 + 2])
    early: PointFrame = settled[1]
    assert len(early) == 2
    assert bool(np.isnan(early.coordinates[1]).all()) and not bool(early.is_visible[1])


def test_finished_stream_rejects_frames(tracker: PointTracker, frames: VideoFrames) -> None:
    stream: TrackingStream = tracker.start_stream()
    stream.push(Image.fromarray(frames.pixels[0]))
    stream.finish()
    assert stream.is_finished
    with pytest.raises(ValueError, match="finished"):
        stream.push(Image.fromarray(frames.pixels[1]))


def test_stream_rejects_other_frame_size(tracker: PointTracker, frames: VideoFrames) -> None:
    stream: TrackingStream = tracker.start_stream()
    stream.push(Image.fromarray(frames.pixels[0]))
    with pytest.raises(ValueError, match="stream frames"):
        stream.push(Image.new("RGB", (3, 3)))
