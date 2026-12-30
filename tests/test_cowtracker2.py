import dataclasses

import numpy as np
import pytest
import torch
from array_type import Float64Array
from cowtracker2.graphs import (
    ClipEncoderConfig,
    ClipTracks,
    CowTracker2ClipEncoder,
    CowTracker2Config,
    CowTracker2FeatureDecoder,
    CowTracker2Graphs,
    CowTracker2TrackHead,
    FeatureDecoderConfig,
    MatrixPrecision,
    PointRefinerConfig,
    TransformerConfig,
    VideoTrackerSettings,
)
from image_container import ImageBatch
from inference_engine import Device, ModelRuntime, Precision, RuntimeSettings, TorchModelRuntime
from license_kit import UNDECLARED_LICENSE

from point_tracker import CoordinatesPointSelector, OfflinePointTracker, PointTracks, TrackEstimate
from point_tracker.backends import OfflineTrackingModel
from point_tracker.backends.cowtracker2.device_placement import CowTracker2DevicePlacement
from point_tracker.backends.cowtracker2.loader import CowTracker2BackendLoader
from point_tracker.backends.cowtracker2.model_runtimes import CowTracker2ModelRuntimes
from point_tracker.backends.cowtracker2.parameters import CowTracker2Parameters
from point_tracker.queries import QueryPoints

from .stub_backends import SIZE, StubCowTracker2

TINY_CONFIG: CowTracker2Config = CowTracker2Config(
    input_size=(64, 96),
    clip_encoder=ClipEncoderConfig(
        image_transformer=TransformerConfig(width=32, num_heads=2, depth=1),
        video_transformer=TransformerConfig(width=32, num_heads=2, depth=4, is_query_key_normalized=True),
        register_attention_blocks=(1,),
        tapped_blocks=(0, 1, 2, 3),
        projection_widths=(8, 8, 16, 16),
    ),
    feature_decoder=FeatureDecoderConfig(fusion_width=16, side_stage_widths=(8, 8, 16, 16), side_width=16),
    point_refiner=PointRefinerConfig(
        feature_width=16,
        transformer=TransformerConfig(width=32, num_heads=2, depth=4, is_layer_scaled=False),
        tapped_blocks=(0, 1, 2, 3),
        decoder_widths=(8, 8, 16, 16),
        decoder_width=16,
        num_iterations=2,
    ),
)


def frames_of(count: int, scale: int = 1) -> ImageBatch:
    return ImageBatch.from_tensor(torch.zeros((count, 3, SIZE * scale, SIZE * scale), dtype=torch.uint8))


def queries_of(frame_indices: list[int], coordinates: list[tuple[float, float]]) -> QueryPoints:
    return QueryPoints(frame_indices=np.array(frame_indices, dtype=np.int64), coordinates=np.array(coordinates))


def model_of(stub: StubCowTracker2, **parameters: object) -> OfflineTrackingModel:
    model, open_online_model = CowTracker2BackendLoader(parameters, RuntimeSettings(batch_size=2)).assemble(
        StubCowTracker2.CONFIGURATION, stub.runtimes()
    )
    assert open_online_model is None
    return model


def test_points_are_tracked_in_both_directions_in_frame_pixels() -> None:
    stub: StubCowTracker2 = StubCowTracker2()

    estimate: TrackEstimate = model_of(stub).track(
        frames_of(5, scale=2), queries_of([2], [(20.0, 30.0)]), is_bidirectional=True
    )

    # One model pixel is two frame pixels.
    np.testing.assert_allclose(estimate.coordinates[:, 0, 0], [24.0, 22.0, 20.0, 22.0, 24.0], atol=1e-5)
    np.testing.assert_allclose(estimate.coordinates[:, 0, 1], 30.0, atol=1e-5)
    assert estimate.motion_scores is not None
    np.testing.assert_allclose(estimate.motion_scores[:, 0], [0.2, 0.1, 0.0, 0.1, 0.2], atol=1e-6)
    np.testing.assert_allclose(estimate.visibility_scores, StubCowTracker2.VISIBILITY)


def test_support_points_are_tracked_along_but_not_returned() -> None:
    supported, alone = StubCowTracker2(), StubCowTracker2()
    queries: QueryPoints = queries_of([0], [(16.0, 16.0)])

    estimate: TrackEstimate = model_of(supported).track(frames_of(3), queries, is_bidirectional=False)
    model_of(alone, support_radius=None).track(frames_of(3), queries, is_bidirectional=False)

    assert estimate.point_count == 1
    assert len(supported.track_head.calls[0]["query_points"]) > 1
    assert len(alone.track_head.calls[0]["query_points"]) == 1


def test_windows_and_batches_follow_the_settings() -> None:
    stub: StubCowTracker2 = StubCowTracker2()

    model_of(stub, window_length=4, window_stride=4, max_memory_frames=2).track(
        frames_of(7), queries_of([0], [(16.0, 16.0)]), is_bidirectional=False
    )

    # The second window also sees the query frame and the two frames before it.
    assert [len(call["frames"]) for call in stub.clip_encoder.calls] == [4, 6]
    assert [len(call["frames"]) for call in stub.feature_decoder.calls] == [2, 2, 2, 2, 2]


def test_points_without_a_frame_to_track_to_keep_their_query_position() -> None:
    model: OfflineTrackingModel = model_of(StubCowTracker2())

    last: TrackEstimate = model.track(
        frames_of(3), queries_of([2, 0], [(5.0, 6.0), (7.0, 8.0)]), is_bidirectional=False
    )
    single: TrackEstimate = model.track(frames_of(1), queries_of([0], [(5.0, 6.0)]), is_bidirectional=True)

    np.testing.assert_array_equal(last.coordinates[2, 0], [5.0, 6.0])
    assert bool(np.isnan(last.coordinates[:2, 0]).all()) and last.visibility_scores[:, 0].tolist() == [0.0, 0.0, 1.0]
    np.testing.assert_array_equal(single.coordinates, [[[5.0, 6.0]]])
    assert single.visibility_scores.tolist() == [[1.0]]
    assert single.motion_scores is not None and single.motion_scores.tolist() == [[0.0]]


def test_tracks_tell_which_points_move() -> None:
    model: OfflineTrackingModel = model_of(StubCowTracker2())
    tracker: OfflinePointTracker = OfflinePointTracker(model, UNDECLARED_LICENSE, model.default_visibility_threshold)

    tracks: PointTracks = tracker.track(
        frames_of(8), {1: CoordinatesPointSelector.from_coordinates([(5.0, 5.0)])}, is_bidirectional=False
    )
    empty: PointTracks = tracker.track(frames_of(3), {})

    assert tracks.is_moving(0.45)[:, 0].tolist() == [False] * 6 + [True] * 2
    assert bool(tracks.is_visible[1:].all()) and empty.is_moving().shape == (3, 0)


def test_defaults_are_those_of_the_authors() -> None:
    parameters: CowTracker2Parameters = CowTracker2Parameters()
    settings: VideoTrackerSettings = VideoTrackerSettings()

    assert settings.support_lattice is not None
    assert dataclasses.astuple(settings.support_lattice) == (parameters.support_radius, parameters.support_spacing)
    assert dataclasses.astuple(settings.window_plan) == (
        parameters.window_length,
        parameters.window_stride,
        parameters.max_memory_frames,
    )
    assert settings.max_point_frames == parameters.max_point_frames


def test_float16_is_refused_before_anything_is_loaded() -> None:
    with pytest.raises(ValueError, match="float16"):
        CowTracker2BackendLoader({}, RuntimeSettings(precision=Precision.FLOAT16))


@pytest.mark.parametrize("precision", [Precision.FLOAT32, Precision.BFLOAT16])
def test_precision_applies_as_in_the_package(precision: Precision) -> None:
    torch.manual_seed(0)
    graphs: CowTracker2Graphs = CowTracker2Graphs(
        CowTracker2ClipEncoder(TINY_CONFIG).eval(),
        CowTracker2FeatureDecoder(TINY_CONFIG).eval(),
        CowTracker2TrackHead(TINY_CONFIG).eval(),
    )
    for module in graphs.modules:
        MatrixPrecision(precision.value).apply_to(module)
    frames: torch.Tensor = torch.rand(3, 3, 64, 96)
    points: torch.Tensor = torch.tensor([[50.25, 30.5], [80.0, 10.0]])
    expected: ClipTracks = graphs.track_points(graphs.encode_clip(frames), points)
    placement: CowTracker2DevicePlacement = CowTracker2DevicePlacement(Device.CPU, precision)
    runtimes: dict[str, ModelRuntime] = {
        role: TorchModelRuntime(module, placement, module.input_names, module.output_names)
        for role, module in (
            (CowTracker2ModelRuntimes.CLIP_ENCODER, graphs.clip_encoder),
            (CowTracker2ModelRuntimes.FEATURE_DECODER, graphs.feature_decoder),
            (CowTracker2ModelRuntimes.TRACK_HEAD, graphs.track_head),
        )
    }
    models: CowTracker2ModelRuntimes = CowTracker2ModelRuntimes(runtimes, frame_batch_size=8)

    tracks: ClipTracks = models.track_points(models.encode_clip(frames), points)

    dtypes: set[torch.dtype] = {parameter.dtype for parameter in graphs.track_head.parameters()}
    assert dtypes == {torch.float32, MatrixPrecision(precision.value).dtype}
    actual: Float64Array = tracks.points.double().numpy()
    np.testing.assert_array_equal(actual, expected.points.double().numpy())
    np.testing.assert_array_equal(tracks.motion.numpy(), expected.motion.numpy())
    np.testing.assert_array_equal(actual[0], points.double().numpy())
