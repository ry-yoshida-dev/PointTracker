import numpy as np
import pytest
import torch
from array_type import Float64Array
from image_size import ImageSize

from point_tracker import VideoFrames
from point_tracker.backends.cotracker3.model_frame import CoTracker3ModelFrame


def test_cotracker_model_frame_keeps_corner_pixels_and_round_trips() -> None:
    model_frame: CoTracker3ModelFrame = CoTracker3ModelFrame(
        image_size=ImageSize(width=41, height=21), model_size=ImageSize(width=81, height=11)
    )
    coordinates: Float64Array = np.array([[0.0, 0.0], [40.0, 20.0], [10.0, 5.0]])

    model: Float64Array = model_frame.to_model(coordinates)

    np.testing.assert_allclose(model[:2], [[0.0, 0.0], [80.0, 10.0]])
    np.testing.assert_allclose(model_frame.to_frame(model), coordinates)


def test_cotracker_model_frame_accepts_one_pixel_frames() -> None:
    model_frame: CoTracker3ModelFrame = CoTracker3ModelFrame(
        image_size=ImageSize(width=1, height=1), model_size=ImageSize(width=8, height=4)
    )

    resized: torch.Tensor = model_frame.prepare(VideoFrames(pixels=np.full((2, 1, 1, 3), 7, dtype=np.uint8)))

    assert resized.shape == (2, 3, 4, 8) and bool((resized == 7).all())
    assert np.isfinite(model_frame.to_frame(model_frame.to_model(np.zeros((1, 2))))).all()


def test_model_frame_rejects_frames_of_another_size() -> None:
    model_frame: CoTracker3ModelFrame = CoTracker3ModelFrame(
        image_size=ImageSize(width=4, height=4), model_size=ImageSize(width=8, height=8)
    )

    with pytest.raises(ValueError):
        model_frame.prepare(VideoFrames(pixels=np.zeros((1, 5, 4, 3), dtype=np.uint8)))
