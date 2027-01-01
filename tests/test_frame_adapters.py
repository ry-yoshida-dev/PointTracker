import numpy as np
import pytest
import torch
from array_type import Float64Array
from image_container import ChannelOrder, ImageBatch
from image_tools import ImageSize

from point_tracker.backends.cotracker3.frame_adapter import CoTracker3FrameAdapter


def test_cotracker_frame_adapter_keeps_corner_pixels_and_round_trips() -> None:
    frame_adapter: CoTracker3FrameAdapter = CoTracker3FrameAdapter(
        image_size=ImageSize(width=41, height=21), model_size=ImageSize(width=81, height=11)
    )
    coordinates: Float64Array = np.array([[0.0, 0.0], [40.0, 20.0], [10.0, 5.0]])

    model: Float64Array = frame_adapter.to_model(coordinates)

    np.testing.assert_allclose(model[:2], [[0.0, 0.0], [80.0, 10.0]])
    np.testing.assert_allclose(frame_adapter.to_frame(model), coordinates)


def test_cotracker_frame_adapter_accepts_one_pixel_frames() -> None:
    frame_adapter: CoTracker3FrameAdapter = CoTracker3FrameAdapter(
        image_size=ImageSize(width=1, height=1), model_size=ImageSize(width=8, height=4)
    )

    resized: torch.Tensor = frame_adapter.prepare(
        ImageBatch.from_tensor(torch.full((2, 3, 1, 1), 7, dtype=torch.uint8))
    )

    assert resized.shape == (2, 3, 4, 8) and bool((resized == 7).all())
    assert np.isfinite(frame_adapter.to_frame(frame_adapter.to_model(np.zeros((1, 2))))).all()


def test_frame_adapter_rejects_frames_of_another_size() -> None:
    frame_adapter: CoTracker3FrameAdapter = CoTracker3FrameAdapter(
        image_size=ImageSize(width=4, height=4), model_size=ImageSize(width=8, height=8)
    )

    with pytest.raises(ValueError):
        frame_adapter.prepare(ImageBatch.from_tensor(torch.zeros((1, 3, 5, 4), dtype=torch.uint8)))


def test_frame_adapter_rejects_bgr_frames() -> None:
    frame_adapter: CoTracker3FrameAdapter = CoTracker3FrameAdapter(
        image_size=ImageSize(width=4, height=4), model_size=ImageSize(width=8, height=8)
    )
    frames: ImageBatch = ImageBatch.from_tensor(
        torch.zeros((1, 3, 4, 4), dtype=torch.uint8), channel_order=ChannelOrder.BGR
    )

    with pytest.raises(ValueError, match="RGB"):
        frame_adapter.prepare(frames)
