import numpy as np
import pytest
from array_type import BoolArray, Float64Array
from geometry import Box2D, Box2DFormat
from image_container import BinaryImage
from image_tools import ImageSize

from point_tracker import CoordinatesPointSelector, DensePointSelector, GridLayout, GridPointSelector, MaskPointSelector
from point_tracker.queries import QueryPoints

SIZE: ImageSize = ImageSize(width=10, height=6)


def test_grid_layout_places_points_from_the_margin() -> None:
    points: Float64Array = GridLayout(spacing=4.0).points(SIZE)
    np.testing.assert_allclose(np.unique(points[:, 0]), [2.0, 6.0])
    np.testing.assert_allclose(np.unique(points[:, 1]), [2.0])


def test_grid_layout_without_room_is_empty() -> None:
    assert GridLayout(spacing=1.0, margin=5.0).points(SIZE).shape == (0, 2)


def test_grid_query_keeps_points_in_region() -> None:
    region: Box2D = Box2D.register(value=np.array([0.0, 0.0, 3.0, 5.0]), box2d_format=Box2DFormat.XYXY)
    points: Float64Array = GridPointSelector.with_spacing(1.0, margin=0.0, region=region).resolve(SIZE)
    assert len(points) == 4 * 6
    assert points[:, 0].max() == 3.0


def test_mask_query_keeps_points_in_mask() -> None:
    mask: BoolArray = np.zeros((SIZE.height, SIZE.width), dtype=bool)
    mask[:, 5:] = True
    points: Float64Array = MaskPointSelector.with_spacing(BinaryImage(value=mask), 1.0, margin=0.0).resolve(SIZE)
    assert len(points) == 5 * 6
    assert points[:, 0].min() == 5.0


def test_mask_query_rejects_other_size() -> None:
    with pytest.raises(ValueError, match="mask"):
        MaskPointSelector.with_spacing(BinaryImage(value=np.ones((2, 2), dtype=bool)), 1.0).resolve(SIZE)


def test_dense_query_covers_every_strided_pixel() -> None:
    points: Float64Array = DensePointSelector(stride=2).resolve(SIZE)
    assert len(points) == 5 * 3
    np.testing.assert_allclose(points[1], [2.0, 0.0])


def test_coordinates_query_rejects_points_off_the_frame() -> None:
    with pytest.raises(ValueError, match="lie in"):
        CoordinatesPointSelector.from_coordinates([(10.0, 0.0)]).resolve(SIZE)


def test_invalid_layouts_are_rejected() -> None:
    with pytest.raises(ValueError):
        GridLayout(spacing=0.0)
    with pytest.raises(ValueError):
        DensePointSelector(stride=0)
    with pytest.raises(ValueError, match="margin"):
        GridLayout(spacing=1.0, margin=-0.5)


def test_grid_layout_with_room_for_one_point_places_it() -> None:
    np.testing.assert_allclose(GridLayout(spacing=3.0, margin=2.0).points(ImageSize(width=5, height=5)), [[2.0, 2.0]])


def test_coordinates_must_be_finite() -> None:
    for value in (float("nan"), float("inf")):
        with pytest.raises(ValueError, match="finite"):
            CoordinatesPointSelector.from_coordinates([(1.0, value)])


def test_query_points_reversed_renumbers_frames() -> None:
    queries: QueryPoints = QueryPoints(frame_indices=np.array([0, 3]), coordinates=np.array([[1.0, 2.0], [3.0, 4.0]]))

    reversed_queries: QueryPoints = queries.reversed(5)

    np.testing.assert_array_equal(reversed_queries.frame_indices, [4, 1])
    np.testing.assert_array_equal(reversed_queries.coordinates, queries.coordinates)
    with pytest.raises(ValueError, match="below"):
        queries.reversed(3)
