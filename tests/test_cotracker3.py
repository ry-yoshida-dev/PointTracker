from collections.abc import Mapping
from types import ModuleType

import numpy as np
import pytest
import torch
from array_type import Float64Array, UInt8Array
from PIL import Image

from point_tracker import (
    CoordinatesPointQuery,
    PointFrame,
    StreamTrackingState,
    TrackEstimate,
    TrackingDirection,
    TrackingStream,
    VideoFrames,
)
from point_tracker.backends.cotracker3.checkpoint_configuration import CoTracker3CheckpointConfiguration
from point_tracker.backends.cotracker3.graph_runtimes import CoTracker3GraphRuntimes
from point_tracker.backends.cotracker3.stream_model import CoTracker3StreamTrackingModel
from point_tracker.backends.cotracker3.support_grid import CoTracker3SupportGrid
from point_tracker.backends.cotracker3.video_model import CoTracker3VideoTrackingModel
from point_tracker.backends.stream_replay import StreamReplayVideoTrackingModel
from point_tracker.queries import QueryPoints

from .function_graph import FunctionGraph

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


class StubGraphs:
    def __init__(self) -> None:
        self.encoder: FunctionGraph = FunctionGraph(("frames",), ("feature_maps",), encode)
        self.sampler: FunctionGraph = FunctionGraph(
            ("feature_maps", "query_frames", "query_coordinates"), ("track_support",), sample
        )
        self.refiner: FunctionGraph = FunctionGraph(
            ("feature_maps", "track_support", "coordinates", "visibility_logits", "confidence_logits"),
            ("refined_coordinates", "refined_visibility_logits", "refined_confidence_logits"),
            refine,
        )
        self.runtimes: CoTracker3GraphRuntimes = CoTracker3GraphRuntimes(
            encoder=self.encoder, sampler=self.sampler, refiner=self.refiner
        )


def configuration(window: int) -> CoTracker3CheckpointConfiguration:
    return CoTracker3CheckpointConfiguration(
        window_frame_count=window, model_height=MODEL_HEIGHT, model_width=MODEL_WIDTH, iteration_count=1
    )


def frames_of(count: int) -> VideoFrames:
    return VideoFrames(pixels=np.zeros((count, MODEL_HEIGHT, MODEL_WIDTH, 3), dtype=np.uint8))


def test_offline_keeps_query_positions_and_drops_the_support_grid() -> None:
    graphs: StubGraphs = StubGraphs()
    model: CoTracker3VideoTrackingModel = CoTracker3VideoTrackingModel(
        graphs.runtimes, configuration(60), support_grid_size=2, frame_batch_size=2
    )
    session_frames: VideoFrames = frames_of(5)
    queries: QueryPoints = QueryPoints(frame_indices=np.array([0, 3]), coordinates=np.array([[1.0, 2.0], [5.0, 6.0]]))
    estimate: TrackEstimate = model.track(session_frames, queries, TrackingDirection.BIDIRECTIONAL)
    assert estimate.coordinates.shape == (5, 2, 2)
    np.testing.assert_allclose(estimate.coordinates[3, 1], [5.0, 6.0])
    np.testing.assert_allclose(estimate.coordinates[1, 0], [1.0 + REFINER_SHIFT, 2.0 + REFINER_SHIFT], atol=1e-5)
    np.testing.assert_allclose(estimate.visibility_scores[3, 1], 1.0)
    assert len(graphs.encoder.calls) == 3
    assert graphs.sampler.calls[0]["query_frames"].tolist() == [0, 3, 0, 0, 0, 0]


@pytest.mark.parametrize("frame_count", [1, 2, 3, 8, 11])
def test_stream_settles_every_frame_once(frame_count: int) -> None:
    graphs: StubGraphs = StubGraphs()
    model: CoTracker3StreamTrackingModel = CoTracker3StreamTrackingModel(
        graphs.runtimes, configuration(4), support_grid_size=0
    )
    stream: TrackingStream = TrackingStream(model.start(), model.default_visibility_threshold)
    frames: list[PointFrame] = []
    for index in range(frame_count):
        query: CoordinatesPointQuery | None = (
            CoordinatesPointQuery.from_coordinates([(4.0, 4.0)]) if index in (0, 5) else None
        )
        frames.extend(stream.push(Image.new("RGB", (MODEL_WIDTH, MODEL_HEIGHT)), query))
    frames.extend(stream.finish())
    settled: list[int] = [frame.frame_index for frame in frames]
    assert settled == list(range(frame_count))
    assert len(graphs.encoder.calls) == frame_count
    assert not bool(np.isnan(frames[0].coordinates).any())
    if frame_count > 5:
        assert bool(np.isnan(frames[4].coordinates[1]).all())
        assert bool(frames[6].is_visible.all())


def test_replay_runs_the_stream_model() -> None:
    model: CoTracker3StreamTrackingModel = CoTracker3StreamTrackingModel(
        StubGraphs().runtimes, configuration(4), support_grid_size=0
    )
    queries: QueryPoints = QueryPoints(frame_indices=np.array([2]), coordinates=np.array([[3.0, 3.0]]))
    estimate: TrackEstimate = StreamReplayVideoTrackingModel(model).track(
        frames_of(9), queries, TrackingDirection.BIDIRECTIONAL
    )
    assert not bool(np.isnan(estimate.coordinates).any())


def stream_x(graphs: StubGraphs, query_frame: int, frame_count: int) -> list[float]:
    model: CoTracker3StreamTrackingModel = CoTracker3StreamTrackingModel(
        graphs.runtimes, configuration(4), support_grid_size=0
    )
    stream: TrackingStream = TrackingStream(model.start(), model.default_visibility_threshold)
    frames: list[PointFrame] = []
    for index in range(frame_count):
        query: CoordinatesPointQuery | None = (
            CoordinatesPointQuery.from_coordinates([(4.0, 4.0)]) if index == query_frame else None
        )
        frames.extend(stream.push(Image.new("RGB", (MODEL_WIDTH, MODEL_HEIGHT)), query))
    frames.extend(stream.finish())
    return [float(frame.coordinates[0, 0]) if len(frame) else float("nan") for frame in frames]


def test_stream_windows_start_from_the_positions_the_previous_window_refined() -> None:
    # Windows of 4 frames slide by 2; each refinement adds one pixel to the positions it starts from.
    x: list[float] = stream_x(StubGraphs(), query_frame=0, frame_count=8)

    np.testing.assert_allclose(x, [5.0, 5.0, 6.0, 6.0, 7.0, 7.0, 7.0, 7.0], atol=1e-5)


def test_stream_point_joins_after_a_window_without_points() -> None:
    x: list[float] = stream_x(StubGraphs(), query_frame=4, frame_count=8)

    assert all(np.isnan(x[:4]))
    np.testing.assert_allclose(x[4:], [6.0, 6.0, 6.0, 6.0], atol=1e-5)


def test_stream_samples_the_support_of_each_point_once() -> None:
    graphs: StubGraphs = StubGraphs()
    model: CoTracker3StreamTrackingModel = CoTracker3StreamTrackingModel(
        graphs.runtimes, configuration(4), support_grid_size=0
    )
    state: StreamTrackingState = model.start()
    frame: UInt8Array = np.zeros((MODEL_HEIGHT, MODEL_WIDTH, 3), dtype=np.uint8)
    for index in range(10):
        state.push(frame, np.array([[4.0, 4.0]]) if index in (0, 5) else np.zeros((0, 2)))
    state.finish()

    # The second point, queried on frame 5, joins the window of frames 2-5 as its frame 3.
    assert [call["query_frames"].tolist() for call in graphs.sampler.calls] == [[0], [3]]


@pytest.mark.parametrize("size", [1, 2, 5])
def test_support_grid_matches_the_authors_grid(size: int) -> None:
    model_utils: ModuleType = pytest.importorskip("cotracker.models.core.model_utils")
    expected: Float64Array = model_utils.get_points_on_a_grid(size, (MODEL_HEIGHT, MODEL_WIDTH))[0].numpy()

    np.testing.assert_allclose(CoTracker3SupportGrid(size).points(MODEL_HEIGHT, MODEL_WIDTH), expected, atol=1e-5)
