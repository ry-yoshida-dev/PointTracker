from collections.abc import Mapping
from functools import partial

import numpy as np
import pytest
import torch
from array_type import Float64Array
from image_container import ImageBatch
from image_tools import ImageSize
from license_kit import License

from point_tracker import (
    CoordinatesPointSelector,
    OnlinePointTracker,
    PointFrame,
    TrackEstimate,
)
from point_tracker.backends.alltracker.checkpoint_configuration import AllTrackerCheckpointConfiguration
from point_tracker.backends.alltracker.frame_adapter import AllTrackerFrameAdapter
from point_tracker.backends.alltracker.model_runtimes import AllTrackerModelRuntimes
from point_tracker.backends.alltracker.offline_model import AllTrackerOfflineTrackingModel
from point_tracker.backends.alltracker.online_model import AllTrackerOnlineTrackingModel
from point_tracker.queries import QueryPoints

from .function_model import FunctionModel

pytest.importorskip("alltracker")

WIDTH: int = 40
HEIGHT: int = 24
CONFIGURATION: AllTrackerCheckpointConfiguration = AllTrackerCheckpointConfiguration(
    window_frame_count=4, window_step=2, iteration_count=1
)
MODEL_SIZE: ImageSize = ImageSize(width=WIDTH, height=HEIGHT)


def encode(inputs: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Feature maps hold the value of their frame, which the tests set to its index."""
    frames: torch.Tensor = inputs["frames"]
    values: torch.Tensor = frames.mean(dim=(1, 2, 3))
    return {"feature_maps": values[:, None, None, None].expand(-1, 1, frames.shape[2] // 8, frames.shape[3] // 8)}


def refine(inputs: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Every pixel moves by (frame index - anchor index) in x and y; everything is visible and confident."""
    window, anchor = inputs["window_feature_maps"], inputs["anchor_feature_map"]
    offsets: torch.Tensor = window.mean(dim=(1, 2, 3)) - anchor.mean()
    count, height, width = window.shape[0], window.shape[2] * 8, window.shape[3] * 8
    return {
        "flows": offsets[:, None, None, None].expand(count, 2, height, width),
        "visibilities": torch.ones(count, height, width),
        "confidences": torch.ones(count, height, width),
        "refined_coarse_flows": inputs["coarse_flows"] + 1.0,
        "refined_coarse_logits": inputs["coarse_logits"],
    }


class StubModels:
    def __init__(self) -> None:
        self.encoder: FunctionModel = FunctionModel(("frames",), ("feature_maps",), encode)
        self.refiner: FunctionModel = FunctionModel(
            ("anchor_feature_map", "window_feature_maps", "coarse_flows", "coarse_logits"),
            ("flows", "visibilities", "confidences", "refined_coarse_flows", "refined_coarse_logits"),
            refine,
        )
        self.runtimes: AllTrackerModelRuntimes = AllTrackerModelRuntimes(
            {"encoder": self.encoder, "window_refiner": self.refiner}
        )


def indexed_frames(count: int) -> ImageBatch:
    indices: torch.Tensor = torch.arange(count, dtype=torch.uint8)
    return ImageBatch.from_tensor(indices[:, None, None, None].repeat(1, 3, HEIGHT, WIDTH))


def test_frame_adapter_pads_and_maps_coordinates_back() -> None:
    frame_adapter: AllTrackerFrameAdapter = AllTrackerFrameAdapter.for_frames(
        ImageSize(width=80, height=48), MODEL_SIZE
    )
    coordinates: Float64Array = np.array([[0.0, 0.0], [79.0, 47.0]])
    frames: ImageBatch = ImageBatch.from_tensor(torch.zeros((1, 3, 48, 80), dtype=torch.uint8))

    assert frame_adapter.prepare(frames).shape == (1, 3, 64, 64)
    np.testing.assert_allclose(frame_adapter.to_frame(frame_adapter.to_model(coordinates)), coordinates)


def test_frame_adapter_follows_the_demo_size() -> None:
    frame_adapter: AllTrackerFrameAdapter = AllTrackerFrameAdapter.for_frames(ImageSize(width=1920, height=1080), None)

    assert frame_adapter.model_size == ImageSize(width=1024, height=576)


@pytest.mark.parametrize("frame_count", [1, 3, 4, 7, 10])
def test_offline_tracks_both_directions_from_each_query_frame(frame_count: int) -> None:
    models: StubModels = StubModels()
    model: AllTrackerOfflineTrackingModel = AllTrackerOfflineTrackingModel(
        models.runtimes, CONFIGURATION, MODEL_SIZE, frame_batch_size=3
    )
    query_frame: int = frame_count // 2
    queries: QueryPoints = QueryPoints(
        frame_indices=np.array([0, query_frame], dtype=np.int64), coordinates=np.array([[5.0, 6.0], [20.0, 10.0]])
    )

    estimate: TrackEstimate = model.track(indexed_frames(frame_count), queries, is_bidirectional=True)

    offsets: Float64Array = np.arange(frame_count, dtype=np.float64)
    np.testing.assert_allclose(estimate.coordinates[:, 0, 0], 5.0 + offsets, atol=1e-4)
    np.testing.assert_allclose(estimate.coordinates[:, 1, 1], 10.0 + offsets - query_frame, atol=1e-4)
    assert len(models.encoder.calls) == -(-frame_count // 3)


def test_forward_leaves_frames_before_the_query_untracked() -> None:
    model: AllTrackerOfflineTrackingModel = AllTrackerOfflineTrackingModel(
        StubModels().runtimes, CONFIGURATION, MODEL_SIZE, frame_batch_size=8
    )
    queries: QueryPoints = QueryPoints(frame_indices=np.array([3], dtype=np.int64), coordinates=np.array([[5.0, 6.0]]))

    estimate: TrackEstimate = model.track(indexed_frames(6), queries, is_bidirectional=False)

    assert bool(np.isnan(estimate.coordinates[:3]).all())
    np.testing.assert_allclose(estimate.coordinates[3:, 0, 0], [5.0, 6.0, 7.0], atol=1e-4)


@pytest.mark.parametrize("frame_count", [2, 5, 9])
def test_online_matches_offline_forward_tracking(frame_count: int) -> None:
    models: StubModels = StubModels()
    tracker: OnlinePointTracker = OnlinePointTracker(
        partial(AllTrackerOnlineTrackingModel, models.runtimes, CONFIGURATION, MODEL_SIZE),
        License.MIT,
        AllTrackerOfflineTrackingModel.default_visibility_threshold,
    )
    frames: ImageBatch = indexed_frames(frame_count)
    late_frame: int = min(3, frame_count - 1)
    settled: list[PointFrame] = []
    settled_counts: list[int] = []
    for index in range(frame_count):
        selector: CoordinatesPointSelector | None = None
        if index == 0:
            selector = CoordinatesPointSelector.from_coordinates([(5.0, 6.0)])
        elif index == late_frame:
            selector = CoordinatesPointSelector.from_coordinates([(20.0, 10.0)])
        settled.extend(tracker.track(frames[index], selector))
        settled_counts.append(len(settled))
    settled.extend(tracker.finish())

    assert [frame.frame_index for frame in settled] == list(range(frame_count))
    assert len(models.encoder.calls) == frame_count
    offsets: Float64Array = np.arange(frame_count, dtype=np.float64)
    np.testing.assert_allclose([frame.coordinates[0, 0] for frame in settled], 5.0 + offsets, atol=1e-4)
    late: list[float] = [frame.coordinates[1, 1] for frame in settled[late_frame:]]
    np.testing.assert_allclose(late, 10.0 + offsets[late_frame:] - late_frame, atol=1e-4)
    if frame_count >= 9:
        # The first run settles frames 0-3 on frame 3 but the late run, anchored there, holds frame 3 until its first
        # window completes on frame 6, when the first run has settled frames up to 5.
        assert settled_counts[3] == 3 and settled_counts[5] == 3 and settled_counts[6] == 6
