import numpy as np
import pytest
import torch
from array_type import Float64Array, UInt8Array
from image_size import ImageSize

from point_tracker import StreamTrackingState, TrackEstimate, TrackingDirection, VideoFrames
from point_tracker.backends.stream_replay import StreamReplayVideoTrackingModel
from point_tracker.backends.tapnet_model_frame import TapnetModelFrame
from point_tracker.backends.tapnext.stream_model import TapNextStreamTrackingModel
from point_tracker.backends.tapnext.video_model import TapNextVideoTrackingModel
from point_tracker.queries import QueryPoints

from .stub_backends import IMAGE_SIZE, SIZE, StubCausalTapir, StubTapir, StubTapNext


def frames_of(count: int) -> VideoFrames:
    return VideoFrames(pixels=np.zeros((count, SIZE, SIZE, 3), dtype=np.uint8))


def queries_of(frames: list[int], coordinates: list[tuple[float, float]]) -> QueryPoints:
    return QueryPoints(frame_indices=np.array(frames, dtype=np.int64), coordinates=np.array(coordinates))


def test_model_frame_maps_pixel_centers_to_half_pixels() -> None:
    model_frame: TapnetModelFrame = TapnetModelFrame(
        image_size=ImageSize(width=64, height=32),
        model_size=IMAGE_SIZE,
        coordinate_size=ImageSize(width=256, height=128),
    )
    coordinates: Float64Array = np.array([[0.0, 0.0], [63.0, 31.0]])

    model: Float64Array = model_frame.to_model(coordinates)

    np.testing.assert_allclose(model, [[2.0, 2.0], [254.0, 126.0]])
    np.testing.assert_allclose(model_frame.to_frame(model), coordinates)


def test_model_frame_scales_values_to_minus_one_one() -> None:
    pixels: UInt8Array = np.full((1, 8, 8, 3), 255, dtype=np.uint8)
    pixels[0, :, :4] = 0
    model_frame: TapnetModelFrame = TapnetModelFrame(
        image_size=ImageSize(width=8, height=8), model_size=IMAGE_SIZE, coordinate_size=IMAGE_SIZE
    )

    resized: torch.Tensor = model_frame.prepare(VideoFrames(pixels=pixels))

    assert resized.shape == (1, 3, SIZE, SIZE)
    assert float(resized.min()) == -1.0 and float(resized.max()) == 1.0


@pytest.mark.parametrize("point_batch_size", [1, 2, 8])
def test_tapir_averages_refinement_levels_over_point_batches(point_batch_size: int) -> None:
    stub: StubTapir = StubTapir()
    queries: QueryPoints = queries_of([0, 4, 2], [(3.0, 4.0), (10.0, 20.0), (30.0, 1.0)])

    estimate: TrackEstimate = stub.model(frame_batch_size=2, point_batch_size=point_batch_size).track(
        frames_of(5), queries, TrackingDirection.FORWARD
    )

    # Levels give query + 1 and query + 2 model pixels; their mean is query + 1.5 on every frame.
    np.testing.assert_allclose(estimate.coordinates, np.broadcast_to(queries.coordinates + 1.5, (5, 3, 2)), atol=1e-5)
    assert bool((estimate.visibility_scores > 0.99).all())
    assert [call["frames"].shape[0] for call in stub.graphs["encoder_16x16"].calls] == [2, 2, 1]
    assert len(stub.graphs["query_sampler_32x32"].calls) == -(-3 // point_batch_size)


@pytest.mark.parametrize("point_batch_size", [1, 4])
def test_causal_tapir_tracks_points_from_the_frame_they_join(point_batch_size: int) -> None:
    state: StreamTrackingState = StubCausalTapir().model(point_batch_size).start()
    frame: UInt8Array = np.zeros((SIZE, SIZE, 3), dtype=np.uint8)

    first: TrackEstimate = state.push(frame, np.array([[3.0, 4.0]]))
    state.push(frame, np.zeros((0, 2)))
    third: TrackEstimate = state.push(frame, np.array([[10.0, 20.0], [1.0, 1.0]]))
    fourth: TrackEstimate = state.push(frame, np.zeros((0, 2)))

    np.testing.assert_allclose(first.coordinates[0], [[3.0, 4.0]], atol=1e-5)
    np.testing.assert_allclose(third.coordinates[0], [[5.0, 6.0], [10.0, 20.0], [1.0, 1.0]], atol=1e-5)
    np.testing.assert_allclose(fourth.coordinates[0], [[6.0, 7.0], [11.0, 21.0], [2.0, 2.0]], atol=1e-5)
    assert fourth.first_frame_index == 3 and state.finish().frame_count == 0


def test_causal_tapir_replay_fills_frames_before_the_query() -> None:
    replay: StreamReplayVideoTrackingModel = StreamReplayVideoTrackingModel(StubCausalTapir().model(point_batch_size=4))

    estimate: TrackEstimate = replay.track(
        frames_of(4), queries_of([2], [(10.0, 20.0)]), TrackingDirection.BIDIRECTIONAL
    )

    np.testing.assert_allclose(estimate.coordinates[:, 0, 0], [12.0, 11.0, 10.0, 11.0], atol=1e-5)


def test_tapnext_tracks_late_points_backward_on_the_reversed_video() -> None:
    stub: StubTapNext = StubTapNext()
    model: TapNextVideoTrackingModel = TapNextVideoTrackingModel(
        stub.runtimes(), StubTapNext.CONFIGURATION, is_certainty_weighted=False
    )
    queries: QueryPoints = queries_of([0, 3], [(3.0, 4.0), (10.0, 20.0)])

    estimate: TrackEstimate = model.track(frames_of(5), queries, TrackingDirection.BIDIRECTIONAL)

    np.testing.assert_allclose(estimate.coordinates[:, 0, 0], [3.0, 4.0, 5.0, 6.0, 7.0], atol=1e-5)
    # Frames 0-2 of the late point come from the reversed run, which starts at it and moves one pixel per frame.
    np.testing.assert_allclose(estimate.coordinates[:, 1, 0], [13.0, 12.0, 11.0, 10.0, 11.0], atol=1e-5)
    assert len(stub.step.calls) == 10


def test_tapnext_forward_tracks_from_the_query_frame_without_a_backward_run() -> None:
    stub: StubTapNext = StubTapNext()
    model: TapNextVideoTrackingModel = TapNextVideoTrackingModel(
        stub.runtimes(), StubTapNext.CONFIGURATION, is_certainty_weighted=True
    )

    estimate: TrackEstimate = model.track(frames_of(4), queries_of([2], [(10.0, 20.0)]), TrackingDirection.FORWARD)

    np.testing.assert_allclose(estimate.coordinates[2:, 0, 0], [10.0, 11.0], atol=1e-5)
    np.testing.assert_allclose(estimate.visibility_scores[2:, 0], StubTapNext.CERTAINTY, atol=1e-4)
    assert len(stub.step.calls) == 4


def test_tapnext_stream_adds_points_on_their_frame() -> None:
    stub: StubTapNext = StubTapNext()
    state: StreamTrackingState = TapNextStreamTrackingModel(
        stub.runtimes(), StubTapNext.CONFIGURATION, is_certainty_weighted=False
    ).start()
    frame: UInt8Array = np.zeros((SIZE, SIZE, 3), dtype=np.uint8)

    empty: TrackEstimate = state.push(frame, np.zeros((0, 2)))
    state.push(frame, np.array([[3.0, 4.0]]))
    last: TrackEstimate = state.push(frame, np.array([[10.0, 20.0]]))

    assert empty.point_count == 0
    np.testing.assert_allclose(last.coordinates[0], [[4.0, 5.0], [10.0, 20.0]], atol=1e-5)
    assert [int(call["frame_index"]) for call in stub.step.calls] == [0, 1, 2]
