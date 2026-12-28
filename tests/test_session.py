import numpy as np
import pytest
from array_type import Int64Array

from point_tracker import (
    CoordinatesPointSelector,
    GridPointSelector,
    PointTracker,
    PointTracks,
    PointTrajectory,
    TrackingSession,
    VideoFrames,
)

from .drifting import SCORE, DriftingVideoTrackingModel


def test_points_get_consecutive_ids(tracker: PointTracker, frames: VideoFrames) -> None:
    session: TrackingSession = tracker.start_session(frames)
    first: Int64Array = session.add_points(0, CoordinatesPointSelector.from_coordinates([(1.0, 1.0), (2.0, 2.0)]))
    second: Int64Array = session.add_points(3, CoordinatesPointSelector.from_coordinates([(5.0, 5.0)]))
    np.testing.assert_array_equal(first, [0, 1])
    np.testing.assert_array_equal(second, [2])


def test_bidirectional_tracks_every_frame(tracker: PointTracker, frames: VideoFrames) -> None:
    session: TrackingSession = tracker.start_session(frames)
    session.add_points(2, CoordinatesPointSelector.from_coordinates([(10.0, 4.0)]))
    tracks: PointTracks = session.track(is_bidirectional=True)
    trajectory: PointTrajectory = tracks.trajectory(0)
    np.testing.assert_allclose(trajectory.coordinates[:, 0], 10.0 + np.arange(len(frames)) - 2)
    assert trajectory.query_frame_index == 2
    assert bool(trajectory.is_visible.all())
    np.testing.assert_allclose(trajectory.visibility_scores, SCORE)


def test_forward_hides_frames_before_the_query(tracker: PointTracker, frames: VideoFrames) -> None:
    session: TrackingSession = tracker.start_session(frames)
    session.add_points(2, CoordinatesPointSelector.from_coordinates([(10.0, 4.0)]))
    tracks: PointTracks = session.track(is_bidirectional=False)
    assert bool(np.isnan(tracks.coordinates[:2]).all())
    assert not bool(tracks.is_visible[:2].any())
    assert bool(tracks.is_visible[2:].all())


def test_remove_points_keeps_the_others(tracker: PointTracker, frames: VideoFrames) -> None:
    session: TrackingSession = tracker.start_session(frames)
    session.add_points(0, GridPointSelector.with_spacing(10.0))
    session.remove_points(np.array([0, 2]))
    tracks: PointTracks = session.track()
    assert 0 not in tracks.point_ids and 2 not in tracks.point_ids
    assert len(tracks) == len(session.point_ids)
    with pytest.raises(KeyError):
        session.remove_points(np.array([0]))


def test_empty_session_tracks_no_point(tracker: PointTracker, frames: VideoFrames) -> None:
    tracks: PointTracks = tracker.start_session(frames).track()
    assert len(tracks) == 0 and tracks.frame_count == len(frames)


def test_visibility_threshold_override(tracker: PointTracker, frames: VideoFrames) -> None:
    import dataclasses

    strict: PointTracker = PointTracker(
        dataclasses.replace(tracker.settings, visibility_threshold=0.9),
        DriftingVideoTrackingModel(),
        tracker.license,
    )
    tracks: PointTracks = strict.track(frames, CoordinatesPointSelector.from_coordinates([(1.0, 1.0)]))
    assert not bool(tracks.is_visible.any())
    with pytest.raises(ValueError, match="cannot stream"):
        strict.start_stream()


def test_out_of_range_frame_is_rejected(tracker: PointTracker, frames: VideoFrames) -> None:
    with pytest.raises(ValueError, match="frame_index"):
        tracker.start_session(frames).add_points(len(frames), GridPointSelector.with_spacing(5.0))
