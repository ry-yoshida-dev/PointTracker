import dataclasses

import numpy as np
import pytest
from image_container import ChannelOrder, ImageBatch
from image_tools import ImageSize
from PIL import Image

from point_tracker import (
    CoordinatesPointSelector,
    GridPointSelector,
    OfflinePointTracker,
    PointTracks,
    PointTrajectory,
    TrackEstimate,
)
from point_tracker.queries import QueryPoints

from .drifting import SCORE, DriftingOfflineTrackingModel

POINT: CoordinatesPointSelector = CoordinatesPointSelector.from_coordinates([(1.0, 1.0)])


class RecordingOfflineTrackingModel(DriftingOfflineTrackingModel):
    """Drifting model that keeps the video it is given."""

    def track(self, frames: ImageBatch, queries: QueryPoints, is_bidirectional: bool) -> TrackEstimate:
        self.video: ImageBatch = frames
        return super().track(frames, queries, is_bidirectional)


def test_points_are_numbered_in_the_order_of_the_selectors(
    offline_tracker: OfflinePointTracker, frames: ImageBatch
) -> None:
    tracks: PointTracks = offline_tracker.track(
        frames, {3: CoordinatesPointSelector.from_coordinates([(5.0, 5.0), (2.0, 2.0)]), 0: POINT}
    )
    np.testing.assert_array_equal(tracks.point_ids, [0, 1, 2])
    np.testing.assert_array_equal(tracks.query_frame_indices, [3, 3, 0])
    np.testing.assert_allclose(tracks.coordinates[3, :2], [[5.0, 5.0], [2.0, 2.0]])


def test_bidirectional_tracks_every_frame(offline_tracker: OfflinePointTracker, frames: ImageBatch) -> None:
    tracks: PointTracks = offline_tracker.track(frames, {2: CoordinatesPointSelector.from_coordinates([(10.0, 4.0)])})
    trajectory: PointTrajectory = tracks.trajectory(0)
    np.testing.assert_allclose(trajectory.coordinates[:, 0], 10.0 + np.arange(len(frames)) - 2)
    assert trajectory.query_frame_index == 2
    assert bool(trajectory.is_visible.all())
    np.testing.assert_allclose(trajectory.visibility_scores, SCORE)


def test_forward_hides_frames_before_the_query(offline_tracker: OfflinePointTracker, frames: ImageBatch) -> None:
    tracks: PointTracks = offline_tracker.track(frames, {2: POINT}, is_bidirectional=False)
    assert bool(np.isnan(tracks.coordinates[:2]).all())
    assert not bool(tracks.is_visible[:2].any())
    assert bool(tracks.is_visible[2:].all())


def test_no_selector_tracks_no_point(offline_tracker: OfflinePointTracker, frames: ImageBatch) -> None:
    tracks: PointTracks = offline_tracker.track(frames, {})
    assert len(tracks) == 0 and tracks.frame_count == len(frames)


def test_points_below_the_visibility_threshold_are_hidden(
    offline_tracker: OfflinePointTracker, frames: ImageBatch
) -> None:
    strict: OfflinePointTracker = dataclasses.replace(offline_tracker, visibility_threshold=0.9)
    assert not bool(strict.track(frames, {0: POINT}).is_visible.any())


@pytest.mark.parametrize("frame_index", [-1, 6])
def test_out_of_range_frame_is_rejected(
    offline_tracker: OfflinePointTracker, frames: ImageBatch, frame_index: int
) -> None:
    with pytest.raises(ValueError, match="frame indices"):
        offline_tracker.track(frames, {frame_index: GridPointSelector.with_spacing(5.0)})


def test_images_of_any_kind_are_gathered_as_rgb(offline_tracker: OfflinePointTracker) -> None:
    model: RecordingOfflineTrackingModel = RecordingOfflineTrackingModel()
    red: Image.Image = Image.new("RGB", (4, 2), (255, 0, 0))
    blue_first: ImageBatch = ImageBatch.from_inputs([red], channel_order=ChannelOrder.BGR)

    tracks: PointTracks = dataclasses.replace(offline_tracker, model=model).track([red, blue_first[0]], {0: POINT})

    assert tracks.image_size == ImageSize(width=4, height=2)
    assert model.video.pixels[:, :, 0, 0].tolist() == [[255, 0, 0], [255, 0, 0]]


def test_videos_that_are_not_rgb_frames_of_one_size_are_rejected(offline_tracker: OfflinePointTracker) -> None:
    image: Image.Image = Image.new("RGB", (4, 2))
    with pytest.raises(ValueError, match="at least one frame"):
        offline_tracker.track([], {})
    with pytest.raises(ValueError, match="same size"):
        offline_tracker.track([image, Image.new("RGB", (3, 2))], {0: POINT})
    with pytest.raises(ValueError, match="RGB"):
        offline_tracker.track(ImageBatch.from_inputs([image], channel_order=ChannelOrder.BGR), {0: POINT})
