import numpy as np
import pytest
from array_type import BoolArray, Float64Array, UInt8Array
from image_container import ChannelOrder, ImageContainer
from image_container.containers.array.container import ArrayImageContainer
from image_container.containers.pil.container import PILImageContainer
from image_container.containers.tensor.container import TensorImageContainer
from image_tools import ImageSize
from PIL import Image

from point_tracker import PointTracks, TrackRenderer

SIZE: ImageSize = ImageSize(width=60, height=40)
BLANK: Image.Image = Image.new("RGB", (SIZE.width, SIZE.height))
LAST_FRAME: int = 3


def tracks_of(coordinates: Float64Array, is_visible: BoolArray) -> PointTracks:
    point_count: int = coordinates.shape[1]
    return PointTracks(
        point_ids=np.arange(point_count, dtype=np.int64),
        query_frame_indices=np.zeros(point_count, dtype=np.int64),
        coordinates=coordinates,
        visibility_scores=is_visible.astype(np.float64),
        is_visible=is_visible,
        image_size=SIZE,
    )


def moving_point(is_visible: list[bool]) -> PointTracks:
    """One point moving right by 10 pixels per frame from (10, 20)."""
    coordinates: Float64Array = np.array([[[10.0 + 10.0 * frame, 20.0]] for frame in range(len(is_visible))])
    return tracks_of(coordinates, np.array(is_visible)[:, None])


def is_drawn(drawing: UInt8Array, x: int, y: int = 20) -> bool:
    return bool(drawing[y, x].any())


def test_visible_point_has_a_filled_marker_and_a_trail() -> None:
    drawing: UInt8Array = TrackRenderer().render(BLANK, moving_point([True] * 4), LAST_FRAME)

    assert drawing.shape == (SIZE.height, SIZE.width, 3) and drawing.dtype == np.uint8
    assert is_drawn(drawing, 40) and is_drawn(drawing, 25) and is_drawn(drawing, 10)
    np.testing.assert_array_equal(drawing[20, 40], drawing[21, 41])
    assert not is_drawn(drawing, 50)


def test_trail_spans_the_last_frames() -> None:
    tracks: PointTracks = moving_point([True] * 4)

    short: UInt8Array = TrackRenderer(trail_length=1).render(BLANK, tracks, LAST_FRAME)
    assert is_drawn(short, 32) and not is_drawn(short, 25)
    assert not is_drawn(TrackRenderer(trail_length=0).render(BLANK, tracks, LAST_FRAME), 32)


def test_trail_needs_two_visible_positions() -> None:
    drawing: UInt8Array = TrackRenderer().render(BLANK, moving_point([True, False, False, False]), LAST_FRAME)

    assert not drawing.any()


def test_trail_skips_occluded_positions() -> None:
    coordinates: Float64Array = np.array([[[10.0, 20.0]], [[20.0, 5.0]], [[30.0, 20.0]]])
    drawing: UInt8Array = TrackRenderer().render(
        BLANK, tracks_of(coordinates, np.array([[True], [False], [True]])), frame_index=2
    )

    assert is_drawn(drawing, 20) and not is_drawn(drawing, 20, 5)


def test_occluded_point_is_hollow_and_only_drawn_when_asked() -> None:
    tracks: PointTracks = moving_point([False] * 4)

    assert not TrackRenderer(point_radius=5).render(BLANK, tracks, LAST_FRAME).any()
    drawing: UInt8Array = TrackRenderer(point_radius=5, is_occluded_drawn=True).render(BLANK, tracks, LAST_FRAME)
    assert is_drawn(drawing, 45) and not is_drawn(drawing, 40)


def test_untracked_point_is_skipped() -> None:
    drawing: UInt8Array = TrackRenderer(is_occluded_drawn=True).render(
        BLANK, tracks_of(np.full((1, 1, 2), np.nan), np.zeros((1, 1), dtype=np.bool_)), frame_index=0
    )

    assert not drawing.any()


def test_tracks_without_points_leave_the_frame() -> None:
    frame: Image.Image = Image.new("RGB", BLANK.size, (1, 2, 3))
    empty: PointTracks = tracks_of(np.zeros((1, 0, 2)), np.zeros((1, 0), dtype=np.bool_))

    np.testing.assert_array_equal(TrackRenderer().render(frame, empty, 0), np.asarray(frame))


def test_point_keeps_its_color_on_every_frame_and_input() -> None:
    renderer: TrackRenderer = TrackRenderer()
    tracks: PointTracks = moving_point([True] * 4)
    bgr: ArrayImageContainer | PILImageContainer | TensorImageContainer = ImageContainer.register(
        image=np.zeros((SIZE.height, SIZE.width, 3), dtype=np.uint8), channel_order=ChannelOrder.BGR
    )

    first: UInt8Array = renderer.render(BLANK, tracks, 0)
    last: UInt8Array = renderer.render(bgr, tracks, LAST_FRAME)
    np.testing.assert_array_equal(first[20, 10], last[20, 40])


def test_frame_is_not_modified() -> None:
    frame: Image.Image = BLANK.copy()
    TrackRenderer().render(frame, moving_point([True] * 4), LAST_FRAME)

    assert not np.asarray(frame).any()


def test_wrong_frames_and_sizes_are_rejected() -> None:
    tracks: PointTracks = moving_point([True] * 4)

    with pytest.raises(IndexError, match="frame_index"):
        TrackRenderer().render(BLANK, tracks, 4)
    with pytest.raises(ValueError, match="60x40"):
        TrackRenderer().render(Image.new("RGB", (40, 60)), tracks, 0)
    with pytest.raises(ValueError, match="must be positive"):
        TrackRenderer(point_radius=0)
    with pytest.raises(ValueError, match="trail_length"):
        TrackRenderer(trail_length=-1)
