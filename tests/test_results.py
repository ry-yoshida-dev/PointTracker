import dataclasses
from typing import TYPE_CHECKING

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

if TYPE_CHECKING:
    from _typeshed import DataclassInstance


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


def moving_estimate_of(first_frame_index: int, motion_scores: list[list[float]]) -> TrackEstimate:
    scores: Float64Array = np.array(motion_scores)
    return dataclasses.replace(estimate_of(first_frame_index, scores.tolist()), motion_scores=scores)


def test_estimates_keep_motion_scores_when_joined() -> None:
    late: TrackEstimate = moving_estimate_of(1, [[0.3, 0.4]])
    joined: TrackEstimate = TrackEstimate.concatenate([moving_estimate_of(0, [[0.2]]), late], 0, 2)
    queries: QueryPoints = QueryPoints(frame_indices=np.array([0, 1]), coordinates=np.zeros((2, 2)))

    both: TrackEstimate = joined.with_backward(queries, lambda _: moving_estimate_of(0, [[0.8], [0.9]]))

    np.testing.assert_array_equal(joined.motion_scores, [[0.2, 0.0], [0.3, 0.4]])
    np.testing.assert_array_equal(both.motion_scores, [[0.2, 0.9], [0.3, 0.4]])
    assert TrackEstimate.concatenate([estimate_of(0, [[1.0]])], 0, 1).motion_scores is None
    with pytest.raises(ValueError, match="motion scores"):
        TrackEstimate.concatenate([estimate_of(0, [[1.0]]), late], 0, 2)
    with pytest.raises(ValueError, match="motion scores"):
        joined.with_backward(queries, lambda _: estimate_of(0, [[1.0], [1.0]]))


def test_motion_scores_before_the_query_come_from_the_reversed_video() -> None:
    forward: TrackEstimate = moving_estimate_of(0, [[0.0], [0.1], [0.2]])
    query: QueryPoints = QueryPoints(frame_indices=np.array([2]), coordinates=np.zeros((1, 2)))

    both: TrackEstimate = forward.with_backward(query, lambda _: moving_estimate_of(0, [[0.7], [0.8], [0.9]]))

    np.testing.assert_array_equal(both.motion_scores, [[0.9], [0.8], [0.2]])


def moving_tracks() -> PointTracks:
    coordinates: Float64Array = np.zeros((2, 3, 2))
    coordinates[0, 2] = np.nan
    return PointTracks(
        point_ids=np.array([0, 1, 2]),
        query_frame_indices=np.array([0, 0, 1]),
        coordinates=coordinates,
        visibility_scores=np.zeros((2, 3)),
        is_visible=np.array([[False, True, False], [False, True, False]]),
        image_size=ImageSize(width=FRAME_WIDTH, height=FRAME_HEIGHT),
        motion_scores=np.array([[0.0, 0.1, 0.0], [0.5, 0.2, 0.9]]),
    )


def test_tracks_keep_motion_scores_when_selected_and_gathered() -> None:
    tracks: PointTracks = moving_tracks()

    np.testing.assert_array_equal(tracks.select(np.array([2, 0])).motion_scores, [[0.0, 0.0], [0.9, 0.5]])
    np.testing.assert_array_equal(tracks.frame(1).visible().motion_scores, [0.2])
    np.testing.assert_array_equal(tracks.trajectory(2).motion_scores, [0.0, 0.9])
    np.testing.assert_array_equal(
        PointTracks.from_frames(list(tracks), tracks.query_frame_indices).motion_scores, tracks.motion_scores
    )
    with pytest.raises(ValueError, match="motion scores"):
        PointTracks.from_frames(
            [dataclasses.replace(tracks.frame(0), motion_scores=None), tracks.frame(1)], tracks.query_frame_indices
        )


def test_is_moving_applies_a_threshold_to_tracked_points() -> None:
    tracks: PointTracks = moving_tracks()

    assert tracks.is_moving().tolist() == [[False, False, False], [True, False, True]]
    assert tracks.is_moving(0.0).tolist() == [[True, True, False], [True, True, True]]
    assert tracks.frame(1).is_moving(0.6).tolist() == [False, False, True]
    assert tracks.trajectory(0).is_moving().tolist() == [False, True]


def test_motion_scores_are_checked(offline_tracker: OfflinePointTracker, frames: ImageBatch) -> None:
    unscored: PointTracks = tracks_of(offline_tracker, frames)

    assert unscored.motion_scores is None and unscored.frame(0).motion_scores is None
    with pytest.raises(ValueError, match="does not estimate"):
        unscored.is_moving()
    for motion_scores in (np.zeros((2, 2)), np.full((2, 3), 1.5)):
        with pytest.raises(ValueError, match="motion_scores must"):
            dataclasses.replace(moving_tracks(), motion_scores=motion_scores)


def require_rejection(valid: "DataclassInstance", changes: dict[str, object], message: str) -> None:
    dataclasses.replace(valid)
    with pytest.raises(ValueError, match=message):
        dataclasses.replace(valid, **changes)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"first_frame_index": -1}, "first_frame_index must not be negative"),
        ({"coordinates": np.zeros((1, 2, 3))}, "coordinates must have shape"),
        ({"coordinates": np.zeros((2, 2))}, "coordinates must have shape"),
        ({"visibility_scores": np.zeros((2, 1))}, "visibility_scores must have shape"),
        ({"visibility_scores": np.array([[0.5, 1.1]])}, "visibility_scores must be in"),
        ({"visibility_scores": np.array([[-0.1, 0.5]])}, "visibility_scores must be in"),
        ({"motion_scores": np.zeros((1, 3))}, "motion_scores must have shape"),
        ({"motion_scores": np.array([[0.5, 1.1]])}, "motion_scores must be in"),
        ({"motion_scores": np.array([[-0.1, 0.5]])}, "motion_scores must be in"),
    ],
)
def test_malformed_estimates_are_rejected(changes: dict[str, object], message: str) -> None:
    require_rejection(estimate_of(0, [[1.0, 2.0]]), changes, message)


def test_an_estimate_sees_points_from_the_threshold_on() -> None:
    estimate: TrackEstimate = TrackEstimate(
        first_frame_index=0,
        coordinates=np.array([[[1.0, 1.0], [1.0, 1.0], [np.nan, np.nan]]]),
        visibility_scores=np.array([[0.5, 0.49, 1.0]]),
    )

    assert estimate.is_visible(0.5).tolist() == [[True, False, False]]


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"frame_index": -1}, "frame_index must not be negative"),
        ({"point_ids": np.array([[0, 1, 2]])}, "point_ids must have shape"),
        ({"point_ids": np.array([0, 1])}, "point_ids must have shape"),
        ({"coordinates": np.zeros((3, 3))}, "point_ids must have shape"),
        ({"visibility_scores": np.zeros(2)}, "must have shape"),
        ({"is_visible": np.zeros(2, dtype=np.bool_)}, "must have shape"),
    ],
)
def test_malformed_frames_are_rejected(changes: dict[str, object], message: str) -> None:
    require_rejection(moving_tracks().frame(0), changes, message)


def test_frames_keep_the_requested_points() -> None:
    frame: PointFrame = moving_tracks().frame(0)

    kept: PointFrame = frame.select(np.array([True, False, True]))

    assert kept.point_ids.tolist() == [0, 2] and len(kept) == 2
    # Point 2 has no position yet and point 0 is not visible.
    assert len(frame.to_points()) == 1 and len(frame.to_points(is_visible_only=False)) == 2
    assert repr(frame) == "PointFrame(frame_index=0, points=3, visible=1)"
    with pytest.raises(ValueError, match="is_kept must have shape"):
        frame.select(np.array([True]))


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"coordinates": np.zeros((2, 3, 3))}, "coordinates must have shape"),
        ({"coordinates": np.zeros((2, 3))}, "coordinates must have shape"),
        ({"point_ids": np.array([0, 1])}, "point_ids and query_frame_indices"),
        ({"query_frame_indices": np.array([0, 1])}, "point_ids and query_frame_indices"),
        ({"visibility_scores": np.zeros((3, 2))}, "visibility_scores and is_visible"),
        ({"is_visible": np.zeros((3, 2), dtype=np.bool_)}, "visibility_scores and is_visible"),
        ({"point_ids": np.array([0, 1, 1])}, "unique"),
        ({"query_frame_indices": np.array([0, 0, 2])}, "query_frame_indices must be in"),
        ({"query_frame_indices": np.array([0, 0, -1])}, "query_frame_indices must be in"),
        ({"visibility_scores": np.full((2, 3), 1.1)}, "visibility_scores must be in"),
        ({"visibility_scores": np.full((2, 3), -0.1)}, "visibility_scores must be in"),
    ],
)
def test_malformed_tracks_are_rejected(changes: dict[str, object], message: str) -> None:
    require_rejection(moving_tracks(), changes, message)


def test_only_tracked_frames_and_points_can_be_read() -> None:
    tracks: PointTracks = moving_tracks()

    assert tracks.trajectory(2).query_frame_index == 1 and len(tracks.trajectory(2)) == 2
    assert repr(tracks) == "PointTracks(frames=2, points=3, image_size=(40, 30))"
    with pytest.raises(KeyError, match="point 3"):
        tracks.trajectory(3)
    with pytest.raises(IndexError):
        tracks.frame(-1)
    with pytest.raises(ValueError, match="at least one frame"):
        PointTracks.from_frames([], np.array([0]))


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"coordinates": np.zeros((2, 3))}, "coordinates must have shape"),
        ({"coordinates": np.zeros(2)}, "coordinates must have shape"),
        ({"visibility_scores": np.zeros(3)}, "must have shape"),
        ({"query_frame_index": 2}, "query_frame_index must be in"),
        ({"query_frame_index": -1}, "query_frame_index must be in"),
    ],
)
def test_malformed_trajectories_are_rejected(changes: dict[str, object], message: str) -> None:
    require_rejection(moving_tracks().trajectory(1), changes, message)
