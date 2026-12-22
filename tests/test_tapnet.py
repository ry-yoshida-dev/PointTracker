from collections.abc import Mapping

import numpy as np
import pytest
import torch

from point_tracker import TrackingDirection, VideoFrames
from point_tracker.backends.causal_tapir.configuration import CausalTapirConfiguration
from point_tracker.backends.causal_tapir.graph_runtimes import CausalTapirGraphRuntimes
from point_tracker.backends.causal_tapir.stream_tracking_model import CausalTapirStreamTrackingModel
from point_tracker.backends.stream_replay import StreamReplayVideoTrackingModel
from point_tracker.backends.tapir.feature_levels import FeatureLevels
from point_tracker.backends.tapir.graph_runtimes import TapirGraphRuntimes
from point_tracker.backends.tapir.level_size import LevelSize
from point_tracker.backends.tapir.video_tracking_model import TapirVideoTrackingModel
from point_tracker.backends.tapnext.configuration import TapNextConfiguration
from point_tracker.backends.tapnext.graph_runtimes import TapNextGraphRuntimes
from point_tracker.backends.tapnext.stream_tracking_model import TapNextStreamTrackingModel
from point_tracker.backends.tapnext.video_tracking_model import TapNextVideoTrackingModel
from point_tracker.image_size import ImageSize
from point_tracker.queries import QueryPoints
from point_tracker.resizing import TapnetModelFrame

from .function_graph import FunctionGraph

SIZE: int = 32
IMAGE_SIZE: ImageSize = ImageSize(width=SIZE, height=SIZE)
CONFIDENT: float = 10.0


def frames_of(count: int) -> VideoFrames:
    return VideoFrames(pixels=np.zeros((count, SIZE, SIZE, 3), dtype=np.uint8))


def queries_of(frames: list[int], coordinates: list[tuple[float, float]]) -> QueryPoints:
    return QueryPoints(frame_indices=np.array(frames, dtype=np.int64), coordinates=np.array(coordinates))


def test_model_frame_maps_pixel_centers_to_half_pixels() -> None:
    model_frame = TapnetModelFrame(
        image_size=ImageSize(width=64, height=32),
        model_size=IMAGE_SIZE,
        coordinate_size=ImageSize(width=256, height=128),
    )
    coordinates = np.array([[0.0, 0.0], [63.0, 31.0]])

    model = model_frame.to_model(coordinates)

    np.testing.assert_allclose(model, [[2.0, 2.0], [254.0, 126.0]])
    np.testing.assert_allclose(model_frame.to_frame(model), coordinates)


def test_model_frame_scales_values_to_minus_one_one() -> None:
    pixels = np.full((1, 8, 8, 3), 255, dtype=np.uint8)
    pixels[0, :, :4] = 0
    model_frame = TapnetModelFrame(
        image_size=ImageSize(width=8, height=8), model_size=IMAGE_SIZE, coordinate_size=IMAGE_SIZE
    )

    resized = model_frame.prepare(VideoFrames(pixels=pixels))

    assert resized.shape == (1, 3, SIZE, SIZE)
    assert float(resized.min()) == -1.0 and float(resized.max()) == 1.0


class StubTapir:
    """Initial tracks stay on the query; each refinement level moves them by one model pixel."""

    LEVELS: FeatureLevels = FeatureLevels(
        initial=LevelSize(16, 16), refinements=(LevelSize(16, 16), LevelSize(SIZE, SIZE))
    )

    def __init__(self) -> None:
        self.graphs: dict[str, FunctionGraph] = {}
        for size in self.LEVELS.distinct:
            self.graphs[TapirGraphRuntimes.encoder_role(size)] = FunctionGraph(
                ("frames",), ("low_resolution_features", "high_resolution_features"), self._encode
            )
            self.graphs[TapirGraphRuntimes.sampler_role(size)] = FunctionGraph(
                ("low_resolution_features", "high_resolution_features", "query_points"),
                ("low_resolution_query_features", "high_resolution_query_features"),
                self._sample,
            )
        for size in self.LEVELS.refinements:
            self.graphs[TapirGraphRuntimes.refiner_role(size)] = FunctionGraph(
                (
                    "low_resolution_features",
                    "high_resolution_features",
                    "low_resolution_query_features",
                    "high_resolution_query_features",
                    "tracks",
                    "occlusion_logits",
                    "expected_distance_logits",
                ),
                ("refined_tracks", "refined_occlusion_logits", "refined_expected_distance_logits"),
                self._refine,
            )
        self.graphs[TapirGraphRuntimes.INITIAL_ESTIMATOR_ROLE] = FunctionGraph(
            ("low_resolution_features", "low_resolution_query_features", "query_points"),
            ("tracks", "occlusion_logits", "expected_distance_logits"),
            self._estimate,
        )

    def model(self, frame_batch_size: int, point_batch_size: int) -> TapirVideoTrackingModel:
        return TapirVideoTrackingModel(
            TapirGraphRuntimes(self.graphs), IMAGE_SIZE, self.LEVELS, frame_batch_size, point_batch_size
        )

    @staticmethod
    def _encode(inputs: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        frames = inputs["frames"]
        count, height, width = frames.shape[0], frames.shape[2], frames.shape[3]
        return {
            "low_resolution_features": torch.zeros(count, height // 8, width // 8, 2),
            "high_resolution_features": torch.zeros(count, height // 4, width // 4, 2),
        }

    @staticmethod
    def _sample(inputs: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        count = inputs["query_points"].shape[0]
        return {
            "low_resolution_query_features": torch.zeros(count, 2),
            "high_resolution_query_features": torch.zeros(count, 2),
        }

    @staticmethod
    def _estimate(inputs: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        query_points, frame_count = inputs["query_points"], inputs["low_resolution_features"].shape[0]
        tracks = query_points[:, None, [2, 1]].expand(-1, frame_count, 2)
        logits = torch.full(tracks.shape[:2], -CONFIDENT)
        return {"tracks": tracks, "occlusion_logits": logits, "expected_distance_logits": logits}

    @staticmethod
    def _refine(inputs: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {
            "refined_tracks": inputs["tracks"] + 1.0,
            "refined_occlusion_logits": inputs["occlusion_logits"],
            "refined_expected_distance_logits": inputs["expected_distance_logits"],
        }


@pytest.mark.parametrize("point_batch_size", [1, 2, 8])
def test_tapir_averages_refinement_levels_over_point_batches(point_batch_size: int) -> None:
    stub = StubTapir()
    queries = queries_of([0, 4, 2], [(3.0, 4.0), (10.0, 20.0), (30.0, 1.0)])

    estimate = stub.model(frame_batch_size=2, point_batch_size=point_batch_size).track(
        frames_of(5), queries, TrackingDirection.FORWARD
    )

    # Levels give query + 1 and query + 2 model pixels; their mean is query + 1.5 on every frame.
    np.testing.assert_allclose(estimate.coordinates, np.broadcast_to(queries.coordinates + 1.5, (5, 3, 2)), atol=1e-5)
    assert bool((estimate.visibility_scores > 0.99).all())
    assert [call["frames"].shape[0] for call in stub.graphs["encoder_16x16"].calls] == [2, 2, 1]
    assert len(stub.graphs["query_sampler_32x32"].calls) == -(-3 // point_batch_size)


class StubCausalTapir:
    """Query features hold the query position; each step moves a point by one model pixel."""

    CONFIGURATION: CausalTapirConfiguration = CausalTapirConfiguration(
        model_height=SIZE,
        model_width=SIZE,
        iteration_count=1,
        refinement_step_count=1,
        block_count=1,
        hidden_dimension=1,
    )

    def __init__(self) -> None:
        self.query_encoder: FunctionGraph = FunctionGraph(
            ("frames", "query_points"),
            ("low_resolution_query_features", "high_resolution_query_features"),
            self._encode,
        )
        self.step: FunctionGraph = FunctionGraph(
            (
                "frame",
                "low_resolution_query_features",
                "high_resolution_query_features",
                "input_history",
                "hidden_history",
            ),
            ("tracks", "occlusion_logits", "expected_distance_logits", "next_input_history", "next_hidden_history"),
            self._step,
        )

    def model(self, point_batch_size: int) -> CausalTapirStreamTrackingModel:
        runtimes = CausalTapirGraphRuntimes(query_encoder=self.query_encoder, step=self.step)
        return CausalTapirStreamTrackingModel(runtimes, self.CONFIGURATION, point_batch_size)

    @staticmethod
    def _encode(inputs: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        query_points = inputs["query_points"]
        return {
            "low_resolution_query_features": query_points[:, None, [2, 1]],
            "high_resolution_query_features": torch.zeros(query_points.shape[0], 1, 2),
        }

    @staticmethod
    def _step(inputs: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        history = inputs["input_history"]
        steps = history[:, 0, 0, 0, :1]
        logits = torch.full((history.shape[0],), -CONFIDENT)
        return {
            "tracks": inputs["low_resolution_query_features"][:, 0] + steps,
            "occlusion_logits": logits,
            "expected_distance_logits": logits,
            "next_input_history": history + 1.0,
            "next_hidden_history": inputs["hidden_history"],
        }


@pytest.mark.parametrize("point_batch_size", [1, 4])
def test_causal_tapir_tracks_points_from_the_frame_they_join(point_batch_size: int) -> None:
    state = StubCausalTapir().model(point_batch_size).start()
    frame = np.zeros((SIZE, SIZE, 3), dtype=np.uint8)

    first = state.push(frame, np.array([[3.0, 4.0]]))
    state.push(frame, np.zeros((0, 2)))
    third = state.push(frame, np.array([[10.0, 20.0], [1.0, 1.0]]))
    fourth = state.push(frame, np.zeros((0, 2)))

    np.testing.assert_allclose(first.coordinates[0], [[3.0, 4.0]], atol=1e-5)
    np.testing.assert_allclose(third.coordinates[0], [[5.0, 6.0], [10.0, 20.0], [1.0, 1.0]], atol=1e-5)
    np.testing.assert_allclose(fourth.coordinates[0], [[6.0, 7.0], [11.0, 21.0], [2.0, 2.0]], atol=1e-5)
    assert fourth.first_frame_index == 3 and state.finish().frame_count == 0


def test_causal_tapir_replay_fills_frames_before_the_query() -> None:
    replay = StreamReplayVideoTrackingModel(StubCausalTapir().model(point_batch_size=4))

    estimate = replay.track(frames_of(4), queries_of([2], [(10.0, 20.0)]), TrackingDirection.BIDIRECTIONAL)

    np.testing.assert_allclose(estimate.coordinates[:, 0, 0], [12.0, 11.0, 10.0, 11.0], atol=1e-5)


class StubTapNext:
    """Each query moves by one model pixel per frame after its query frame; the state counts nothing."""

    CONFIGURATION: TapNextConfiguration = TapNextConfiguration(
        model_height=SIZE,
        model_width=SIZE,
        coordinate_height=SIZE,
        coordinate_width=SIZE,
        patch_count=4,
        depth=1,
        convolution_history=1,
        lru_width=1,
    )
    CERTAINTY: float = 0.5

    def __init__(self) -> None:
        self.step: FunctionGraph = FunctionGraph(
            (
                "frame",
                "query_points",
                "frame_index",
                "video_recurrent_state",
                "video_convolution_state",
                "query_recurrent_state",
                "query_convolution_state",
            ),
            (
                "tracks",
                "track_logits",
                "visible_logits",
                "next_video_recurrent_state",
                "next_video_convolution_state",
                "next_query_recurrent_state",
                "next_query_convolution_state",
            ),
            self._step,
        )
        self.certainty: FunctionGraph = FunctionGraph(
            ("tracks", "track_logits"),
            ("certainty",),
            lambda inputs: {"certainty": torch.full((inputs["tracks"].shape[0],), self.CERTAINTY)},
        )

    def runtimes(self) -> TapNextGraphRuntimes:
        return TapNextGraphRuntimes(step=self.step, certainty=self.certainty)

    @staticmethod
    def _step(inputs: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        query_points = inputs["query_points"]
        elapsed = inputs["frame_index"].float() - query_points[:, :1]
        return {
            "tracks": query_points[:, 1:] + elapsed,
            "track_logits": torch.zeros(query_points.shape[0], 4),
            "visible_logits": torch.full((query_points.shape[0],), CONFIDENT),
            "next_video_recurrent_state": inputs["video_recurrent_state"],
            "next_video_convolution_state": inputs["video_convolution_state"],
            "next_query_recurrent_state": inputs["query_recurrent_state"],
            "next_query_convolution_state": inputs["query_convolution_state"],
        }


def test_tapnext_tracks_late_points_backward_on_the_reversed_video() -> None:
    stub = StubTapNext()
    model = TapNextVideoTrackingModel(stub.runtimes(), StubTapNext.CONFIGURATION, is_certainty_weighted=False)
    queries = queries_of([0, 3], [(3.0, 4.0), (10.0, 20.0)])

    estimate = model.track(frames_of(5), queries, TrackingDirection.BIDIRECTIONAL)

    np.testing.assert_allclose(estimate.coordinates[:, 0, 0], [3.0, 4.0, 5.0, 6.0, 7.0], atol=1e-5)
    # Frames 0-2 of the late point come from the reversed run, which starts at it and moves one pixel per frame.
    np.testing.assert_allclose(estimate.coordinates[:, 1, 0], [13.0, 12.0, 11.0, 10.0, 11.0], atol=1e-5)
    assert len(stub.step.calls) == 10


def test_tapnext_forward_tracks_from_the_query_frame_without_a_backward_run() -> None:
    stub = StubTapNext()
    model = TapNextVideoTrackingModel(stub.runtimes(), StubTapNext.CONFIGURATION, is_certainty_weighted=True)

    estimate = model.track(frames_of(4), queries_of([2], [(10.0, 20.0)]), TrackingDirection.FORWARD)

    np.testing.assert_allclose(estimate.coordinates[2:, 0, 0], [10.0, 11.0], atol=1e-5)
    np.testing.assert_allclose(estimate.visibility_scores[2:, 0], StubTapNext.CERTAINTY, atol=1e-4)
    assert len(stub.step.calls) == 4


def test_tapnext_stream_adds_points_on_their_frame() -> None:
    stub = StubTapNext()
    state = TapNextStreamTrackingModel(stub.runtimes(), StubTapNext.CONFIGURATION, is_certainty_weighted=False).start()
    frame = np.zeros((SIZE, SIZE, 3), dtype=np.uint8)

    empty = state.push(frame, np.zeros((0, 2)))
    state.push(frame, np.array([[3.0, 4.0]]))
    last = state.push(frame, np.array([[10.0, 20.0]]))

    assert empty.point_count == 0
    np.testing.assert_allclose(last.coordinates[0], [[4.0, 5.0], [10.0, 20.0]], atol=1e-5)
    assert [int(call["frame_index"]) for call in stub.step.calls] == [0, 1, 2]
