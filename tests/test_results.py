import numpy as np
import pytest
from array_type import Float64Array, UInt8Array
from image_container import ImageBatch
from image_tools import ImageSize
from PIL import Image

from point_tracker import (
    CoordinatesPointSelector,
    OfflinePointTracker,
    PointFrame,
    PointTracks,
    QueryPoints,
    TrackEstimate,
    TrackRenderer,
)

from .conftest import FRAME_HEIGHT, FRAME_WIDTH


def tracks_of(offline_tracker: OfflinePointTracker, frames: ImageBatch) -> PointTracks:
    return offline_tracker.track(frames, {1: CoordinatesPointSelector.from_coordinates([(5.0, 5.0), (8.0, 20.0)])})


def test_select_and_frames(offline_tracker: OfflinePointTracker, frames: ImageBatch) -> None:
    tracks: PointTracks = tracks_of(offline_tracker, frames)
    selected: PointTracks = tracks.select(np.array([1]))
    np.testing.assert_array_equal(selected.point_ids, [1])
    assert len(list(tracks)) == len(frames)
    assert tracks.frame(2).visible().point_ids.tolist() == [0, 1]
    with pytest.raises(KeyError):
        tracks.select(np.array([7]))
    with pytest.raises(IndexError):
        tracks.frame(len(frames))


def test_points_conversion(offline_tracker: OfflinePointTracker, frames: ImageBatch) -> None:
    tracks: PointTracks = tracks_of(offline_tracker, frames)
    np.testing.assert_allclose(tracks.frame(1).to_points().value, [[5.0, 5.0], [8.0, 20.0]])
    assert len(tracks.trajectory(0).to_points()) == len(frames)


def test_visible_point_needs_coordinates(frames: ImageBatch) -> None:
    with pytest.raises(ValueError, match="visible point"):
        PointTracks(
            point_ids=np.array([0]),
            query_frame_indices=np.array([0]),
            coordinates=np.full((1, 1, 2), np.nan),
            visibility_scores=np.ones((1, 1)),
            is_visible=np.ones((1, 1), dtype=bool),
            image_size=ImageSize(width=FRAME_WIDTH, height=FRAME_HEIGHT),
        )


def test_renderer_draws_visible_points(offline_tracker: OfflinePointTracker, frames: ImageBatch) -> None:
    tracks: PointTracks = tracks_of(offline_tracker, frames)
    blank: Image.Image = Image.new("RGB", (FRAME_WIDTH, FRAME_HEIGHT))
    drawing: UInt8Array = TrackRenderer(trail_length=3).render(blank, tracks, 3)
    assert drawing.any()
    assert not np.asarray(blank).any()


def estimate_of(first_frame_index: int, x: list[list[float]]) -> TrackEstimate:
    values: Float64Array = np.array(x)
    return TrackEstimate(
        first_frame_index=first_frame_index,
        coordinates=np.repeat(values[..., None], 2, axis=2),
        visibility_scores=np.ones(values.shape),
    )


def test_concatenate_pads_points_missing_from_early_estimates() -> None:
    joined: TrackEstimate = TrackEstimate.concatenate(
        [estimate_of(2, [[1.0]]), TrackEstimate.untracked(3, 0, 1), estimate_of(3, [[2.0, 3.0]])],
        first_frame_index=0,
        point_count=2,
    )

    assert joined.first_frame_index == 2
    np.testing.assert_array_equal(joined.coordinates[1, :, 0], [2.0, 3.0])
    np.testing.assert_array_equal(joined.visibility_scores, [[1.0, 0.0], [1.0, 1.0]])
    assert joined.coordinates[0, 0, 0] == 1.0 and bool(np.isnan(joined.coordinates[0, 1]).all())


def test_concatenate_of_nothing_is_empty() -> None:
    empty: TrackEstimate = TrackEstimate.concatenate([], first_frame_index=4, point_count=3)

    assert (empty.first_frame_index, empty.frame_count, empty.point_count) == (4, 0, 3)


def test_concatenate_rejects_gaps_and_extra_points() -> None:
    with pytest.raises(ValueError, match="consecutive"):
        TrackEstimate.concatenate([estimate_of(0, [[1.0]]), estimate_of(2, [[1.0]])], 0, 1)
    with pytest.raises(ValueError, match="more than"):
        TrackEstimate.concatenate([estimate_of(0, [[1.0, 2.0]])], 0, 1)


def test_with_backward_fills_frames_before_each_query_frame() -> None:
    forward: TrackEstimate = estimate_of(0, [[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])
    # The reversed run holds point 1 only; its row r is frame 2 - r.
    backward: TrackEstimate = estimate_of(0, [[20.0], [21.0], [22.0]])

    queries: QueryPoints = QueryPoints(frame_indices=np.array([0, 2]), coordinates=np.zeros((2, 2)))
    reversed_queries: list[QueryPoints] = []

    def track_reversed(late: QueryPoints) -> TrackEstimate:
        reversed_queries.append(late)
        return backward

    joined: TrackEstimate = forward.with_backward(queries, track_reversed)

    np.testing.assert_array_equal(joined.coordinates[..., 0], [[0.0, 22.0], [1.0, 21.0], [2.0, 2.0]])
    assert [late.frame_indices.tolist() for late in reversed_queries] == [[0]]
    first: QueryPoints = QueryPoints(frame_indices=np.array([0, 0]), coordinates=np.zeros((2, 2)))
    assert forward.with_backward(first, track_reversed) is forward and len(reversed_queries) == 1


def test_select_rejects_repeated_points(offline_tracker: OfflinePointTracker, frames: ImageBatch) -> None:
    tracks: PointTracks = tracks_of(offline_tracker, frames)

    np.testing.assert_array_equal(tracks.select(np.array([1, 0])).point_ids, [1, 0])
    with pytest.raises(ValueError):
        tracks.select(np.array([1, 1]))


def test_from_frames_gives_late_points_no_position(frames: ImageBatch) -> None:
    def frame_of(index: int, point_count: int) -> PointFrame:
        return PointFrame(
            frame_index=index,
            point_ids=np.arange(point_count),
            coordinates=np.full((point_count, 2), float(index)),
            visibility_scores=np.ones(point_count),
            is_visible=np.ones(point_count, dtype=bool),
            image_size=ImageSize(width=FRAME_WIDTH, height=FRAME_HEIGHT),
        )

    tracks: PointTracks = PointTracks.from_frames([frame_of(0, 1), frame_of(1, 2)], np.array([0, 1]))

    np.testing.assert_array_equal(tracks.coordinates[:, 0, 0], [0.0, 1.0])
    assert bool(np.isnan(tracks.coordinates[0, 1]).all()) and not bool(tracks.is_visible[0, 1])
    with pytest.raises(ValueError, match="numbered"):
        PointTracks.from_frames([frame_of(1, 1)], np.array([0]))
    with pytest.raises(ValueError, match="other points"):
        PointTracks.from_frames([frame_of(0, 2), frame_of(1, 1)], np.array([0]))
