from collections.abc import Mapping
from functools import partial
from types import ModuleType

import numpy as np
import pytest
import torch
from array_type import Float64Array
from image_container import ImageBatch
from license_kit import License
from PIL import Image

from point_tracker import (
    CoordinatesPointSelector,
    OnlinePointTracker,
    OnlineTrackingModel,
    PointFrame,
    TrackEstimate,
)
from point_tracker.backends.cotracker3.checkpoint_configuration import CoTracker3CheckpointConfiguration
from point_tracker.backends.cotracker3.model_runtimes import CoTracker3ModelRuntimes
from point_tracker.backends.cotracker3.offline_model import CoTracker3OfflineTrackingModel
from point_tracker.backends.cotracker3.online_model import CoTracker3OnlineTrackingModel
from point_tracker.backends.online_replay import OnlineReplayTrackingModel
from point_tracker.queries import QueryPoints

from .function_model import FunctionModel

MODEL_HEIGHT: int = 16
MODEL_WIDTH: int = 24
CHANNELS: int = 4
LEVELS: int = 2
SUPPORT_POINTS: int = 9
# The stub refiner moves every track by this many model pixels per call, so carried-over windows add up.
REFINER_SHIFT: float = 1.0


def encode(inputs: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    frames: torch.Tensor = inputs["frames"]
    return {"feature_maps": torch.zeros(frames.shape[0], CHANNELS, frames.shape[2] // 4, frames.shape[3] // 4)}


def sample(inputs: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {"track_support": torch.ones(LEVELS, inputs["query_frames"].shape[0], SUPPORT_POINTS, CHANNELS)}


def refine(inputs: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {
        "refined_coordinates": inputs["coordinates"] + REFINER_SHIFT,
        "refined_visibility_logits": torch.full_like(inputs["visibility_logits"], 10.0),
        "refined_confidence_logits": torch.full_like(inputs["confidence_logits"], 10.0),
    }


class StubModels:
    def __init__(self) -> None:
        self.encoder: FunctionModel = FunctionModel(("frames",), ("feature_maps",), encode)
        self.sampler: FunctionModel = FunctionModel(
            ("feature_maps", "query_frames", "query_coordinates"), ("track_support",), sample
        )
        self.refiner: FunctionModel = FunctionModel(
            ("feature_maps", "track_support", "coordinates", "visibility_logits", "confidence_logits"),
            ("refined_coordinates", "refined_visibility_logits", "refined_confidence_logits"),
            refine,
        )
        self.runtimes: CoTracker3ModelRuntimes = CoTracker3ModelRuntimes(
            {"encoder": self.encoder, "track_feature_sampler": self.sampler, "window_refiner": self.refiner}
        )


def configuration(window: int) -> CoTracker3CheckpointConfiguration:
    return CoTracker3CheckpointConfiguration(
        window_frame_count=window, model_height=MODEL_HEIGHT, model_width=MODEL_WIDTH, iteration_count=1
    )


def open_online_model(models: StubModels) -> OnlineTrackingModel:
    return CoTracker3OnlineTrackingModel(models.runtimes, configuration(4), support_grid_size=0)


def online_tracker(models: StubModels) -> OnlinePointTracker:
    return OnlinePointTracker(
        partial(open_online_model, models), License.CC_BY_NC_4_0, CoTracker3OnlineTrackingModel.VISIBILITY_THRESHOLD
    )


def frames_of(count: int) -> ImageBatch:
    return ImageBatch.from_tensor(torch.zeros((count, 3, MODEL_HEIGHT, MODEL_WIDTH), dtype=torch.uint8))


def test_offline_keeps_query_positions_and_drops_the_support_grid() -> None:
    models: StubModels = StubModels()
    model: CoTracker3OfflineTrackingModel = CoTracker3OfflineTrackingModel(
        models.runtimes, configuration(60), support_grid_size=2, frame_batch_size=2
    )
    session_frames: ImageBatch = frames_of(5)
    queries: QueryPoints = QueryPoints(frame_indices=np.array([0, 3]), coordinates=np.array([[1.0, 2.0], [5.0, 6.0]]))
    estimate: TrackEstimate = model.track(session_frames, queries, is_bidirectional=True)
    assert estimate.coordinates.shape == (5, 2, 2)
    np.testing.assert_allclose(estimate.coordinates[3, 1], [5.0, 6.0])
    np.testing.assert_allclose(estimate.coordinates[1, 0], [1.0 + REFINER_SHIFT, 2.0 + REFINER_SHIFT], atol=1e-5)
    np.testing.assert_allclose(estimate.visibility_scores[3, 1], 1.0)
    assert len(models.encoder.calls) == 3
    assert models.sampler.calls[0]["query_frames"].tolist() == [0, 3, 0, 0, 0, 0]


@pytest.mark.parametrize("frame_count", [1, 2, 3, 8, 11])
def test_online_settles_every_frame_once(frame_count: int) -> None:
    models: StubModels = StubModels()
    tracker: OnlinePointTracker = online_tracker(models)
    frames: list[PointFrame] = []
    for index in range(frame_count):
        selector: CoordinatesPointSelector | None = (
            CoordinatesPointSelector.from_coordinates([(4.0, 4.0)]) if index in (0, 5) else None
        )
        frames.extend(tracker.track(Image.new("RGB", (MODEL_WIDTH, MODEL_HEIGHT)), selector))
    frames.extend(tracker.finish())
    settled: list[int] = [frame.frame_index for frame in frames]
    assert settled == list(range(frame_count))
    assert len(models.encoder.calls) == frame_count
    assert not bool(np.isnan(frames[0].coordinates).any())
    if frame_count > 5:
        assert bool(np.isnan(frames[4].coordinates[1]).all())
        assert bool(frames[6].is_visible.all())


def test_replay_fills_every_frame() -> None:
    model: OnlineReplayTrackingModel = OnlineReplayTrackingModel(partial(open_online_model, StubModels()), 0.6)
    queries: QueryPoints = QueryPoints(frame_indices=np.array([2]), coordinates=np.array([[3.0, 3.0]]))
    estimate: TrackEstimate = model.track(frames_of(9), queries, is_bidirectional=True)
    assert not bool(np.isnan(estimate.coordinates).any())


def online_x(models: StubModels, query_frame: int, frame_count: int) -> list[float]:
    tracker: OnlinePointTracker = online_tracker(models)
    frames: list[PointFrame] = []
    for index in range(frame_count):
        selector: CoordinatesPointSelector | None = (
            CoordinatesPointSelector.from_coordinates([(4.0, 4.0)]) if index == query_frame else None
        )
        frames.extend(tracker.track(Image.new("RGB", (MODEL_WIDTH, MODEL_HEIGHT)), selector))
    frames.extend(tracker.finish())
    return [float(frame.coordinates[0, 0]) if len(frame) else float("nan") for frame in frames]


def test_online_windows_start_from_the_positions_the_previous_window_refined() -> None:
    # Windows of 4 frames slide by 2; each refinement adds one pixel to the positions it starts from.
    x: list[float] = online_x(StubModels(), query_frame=0, frame_count=8)

    np.testing.assert_allclose(x, [5.0, 5.0, 6.0, 6.0, 7.0, 7.0, 7.0, 7.0], atol=1e-5)


def test_online_point_joins_after_a_window_without_points() -> None:
    x: list[float] = online_x(StubModels(), query_frame=4, frame_count=8)

    assert all(np.isnan(x[:4]))
    np.testing.assert_allclose(x[4:], [6.0, 6.0, 6.0, 6.0], atol=1e-5)


def test_online_samples_the_support_of_each_point_once() -> None:
    models: StubModels = StubModels()
    tracker: OnlineTrackingModel = open_online_model(models)
    frame: ImageBatch = frames_of(1)
    for index in range(10):
        tracker.track(frame, np.array([[4.0, 4.0]]) if index in (0, 5) else np.zeros((0, 2)))
    tracker.finish()

    # The second point, queried on frame 5, joins the window of frames 2-5 as its frame 3.
    assert [call["query_frames"].tolist() for call in models.sampler.calls] == [[0], [3]]


@pytest.mark.parametrize("size", [1, 2, 5])
def test_support_grid_matches_the_authors_grid(size: int) -> None:
    model_utils: ModuleType = pytest.importorskip("cotracker.models.core.model_utils")
    expected: Float64Array = model_utils.get_points_on_a_grid(size, (MODEL_HEIGHT, MODEL_WIDTH))[0].numpy()

    np.testing.assert_allclose(configuration(60).support_points(size), expected, atol=1e-5)
