from functools import partial

import numpy as np
import pytest
import torch
from array_type import Float64Array
from image_container import ImageBatch
from image_tools import ImageSize

from point_tracker import OnlineTrackingModel, TrackEstimate
from point_tracker.backends.online_replay import OnlineReplayTrackingModel
from point_tracker.backends.tapnet_frame_adapter import TapnetFrameAdapter
from point_tracker.backends.tapnext.offline_model import TapNextOfflineTrackingModel
from point_tracker.backends.tapnext.online_model import TapNextOnlineTrackingModel
from point_tracker.queries import QueryPoints

from .stub_backends import IMAGE_SIZE, SIZE, StubCausalTapir, StubTapir, StubTapNext


def frames_of(count: int) -> ImageBatch:
    return ImageBatch.from_tensor(torch.zeros((count, 3, SIZE, SIZE), dtype=torch.uint8))


def queries_of(frames: list[int], coordinates: list[tuple[float, float]]) -> QueryPoints:
    return QueryPoints(frame_indices=np.array(frames, dtype=np.int64), coordinates=np.array(coordinates))


def test_frame_adapter_maps_pixel_centers_to_half_pixels() -> None:
    frame_adapter: TapnetFrameAdapter = TapnetFrameAdapter(
        image_size=ImageSize(width=64, height=32),
        model_size=IMAGE_SIZE,
        coordinate_size=ImageSize(width=256, height=128),
    )
    coordinates: Float64Array = np.array([[0.0, 0.0], [63.0, 31.0]])

    model: Float64Array = frame_adapter.to_model(coordinates)

    np.testing.assert_allclose(model, [[2.0, 2.0], [254.0, 126.0]])
    np.testing.assert_allclose(frame_adapter.to_frame(model), coordinates)


def test_frame_adapter_scales_values_to_minus_one_one() -> None:
    pixels: torch.Tensor = torch.full((1, 3, 8, 8), 255, dtype=torch.uint8)
    pixels[..., :4] = 0
    frame_adapter: TapnetFrameAdapter = TapnetFrameAdapter(
        image_size=ImageSize(width=8, height=8), model_size=IMAGE_SIZE, coordinate_size=IMAGE_SIZE
    )

    resized: torch.Tensor = frame_adapter.prepare(ImageBatch.from_tensor(pixels))

    assert resized.shape == (1, 3, SIZE, SIZE)
    assert float(resized.min()) == -1.0 and float(resized.max()) == 1.0


def test_frame_adapter_resizes_between_pixel_centers() -> None:
    pixels: torch.Tensor = torch.zeros((1, 3, 1, 2), dtype=torch.uint8)
    pixels[..., 1] = 255
    size: ImageSize = ImageSize(width=4, height=1)
    frame_adapter: TapnetFrameAdapter = TapnetFrameAdapter(
        image_size=ImageSize(width=2, height=1), model_size=size, coordinate_size=size
    )

    resized: torch.Tensor = frame_adapter.prepare(ImageBatch.from_tensor(pixels))

    # The new pixel centers lie at -0.25, 0.25, 0.75 and 1.25 between the two old ones at 0 and 1.
    np.testing.assert_allclose(resized[0, 0, 0].numpy(), [-1.0, -0.5, 0.5, 1.0], atol=1e-5)


@pytest.mark.parametrize("point_batch_size", [1, 2, 8])
def test_tapir_averages_refinement_levels_over_point_batches(point_batch_size: int) -> None:
    stub: StubTapir = StubTapir()
    queries: QueryPoints = queries_of([0, 4, 2], [(3.0, 4.0), (10.0, 20.0), (30.0, 1.0)])

    estimate: TrackEstimate = stub.model(frame_batch_size=2, point_batch_size=point_batch_size).track(
        frames_of(5), queries, is_bidirectional=False
    )

    # Levels give query + 1 and query + 2 model pixels; their mean is query + 1.5 on every frame.
    np.testing.assert_allclose(estimate.coordinates, np.broadcast_to(queries.coordinates + 1.5, (5, 3, 2)), atol=1e-5)
    assert bool((estimate.visibility_scores > 0.99).all())
    assert [call["frames"].shape[0] for call in stub.models["encoder_16x16"].calls] == [2, 2, 1]
    assert len(stub.models["query_sampler_32x32"].calls) == -(-3 // point_batch_size)


@pytest.mark.parametrize("point_batch_size", [1, 4])
def test_causal_tapir_tracks_points_from_the_frame_they_join(point_batch_size: int) -> None:
    tracker: OnlineTrackingModel = StubCausalTapir().open_online_model(point_batch_size)
    frame: ImageBatch = frames_of(1)

    first: TrackEstimate = tracker.track(frame, np.array([[3.0, 4.0]]))
    tracker.track(frame, np.zeros((0, 2)))
    third: TrackEstimate = tracker.track(frame, np.array([[10.0, 20.0], [1.0, 1.0]]))
    fourth: TrackEstimate = tracker.track(frame, np.zeros((0, 2)))

    np.testing.assert_allclose(first.coordinates[0], [[3.0, 4.0]], atol=1e-5)
    np.testing.assert_allclose(third.coordinates[0], [[5.0, 6.0], [10.0, 20.0], [1.0, 1.0]], atol=1e-5)
    np.testing.assert_allclose(fourth.coordinates[0], [[6.0, 7.0], [11.0, 21.0], [2.0, 2.0]], atol=1e-5)
    assert fourth.first_frame_index == 3 and tracker.finish().frame_count == 0


def test_causal_tapir_replay_fills_frames_before_the_query() -> None:
    replay: OnlineReplayTrackingModel = OnlineReplayTrackingModel(partial(StubCausalTapir().open_online_model, 4), 0.5)

    estimate: TrackEstimate = replay.track(frames_of(4), queries_of([2], [(10.0, 20.0)]), is_bidirectional=True)

    np.testing.assert_allclose(estimate.coordinates[:, 0, 0], [12.0, 11.0, 10.0, 11.0], atol=1e-5)


def test_tapnext_tracks_late_points_backward_on_the_reversed_video() -> None:
    stub: StubTapNext = StubTapNext()
    model: TapNextOfflineTrackingModel = TapNextOfflineTrackingModel(
        stub.runtimes(), StubTapNext.CONFIGURATION, is_certainty_weighted=False
    )
    queries: QueryPoints = queries_of([0, 3], [(3.0, 4.0), (10.0, 20.0)])

    estimate: TrackEstimate = model.track(frames_of(5), queries, is_bidirectional=True)

    np.testing.assert_allclose(estimate.coordinates[:, 0, 0], [3.0, 4.0, 5.0, 6.0, 7.0], atol=1e-5)
    # Frames 0-2 of the late point come from the reversed run, which starts at it and moves one pixel per frame.
    np.testing.assert_allclose(estimate.coordinates[:, 1, 0], [13.0, 12.0, 11.0, 10.0, 11.0], atol=1e-5)
    assert len(stub.step.calls) == 10


def test_tapnext_forward_tracks_from_the_query_frame_without_a_backward_run() -> None:
    stub: StubTapNext = StubTapNext()
    model: TapNextOfflineTrackingModel = TapNextOfflineTrackingModel(
        stub.runtimes(), StubTapNext.CONFIGURATION, is_certainty_weighted=True
    )

    estimate: TrackEstimate = model.track(frames_of(4), queries_of([2], [(10.0, 20.0)]), is_bidirectional=False)

    np.testing.assert_allclose(estimate.coordinates[2:, 0, 0], [10.0, 11.0], atol=1e-5)
    np.testing.assert_allclose(estimate.visibility_scores[2:, 0], StubTapNext.CERTAINTY, atol=1e-4)
    assert len(stub.step.calls) == 4


def test_tapnext_online_adds_points_on_their_frame() -> None:
    stub: StubTapNext = StubTapNext()
    tracker: OnlineTrackingModel = TapNextOnlineTrackingModel(
        stub.runtimes(), StubTapNext.CONFIGURATION, is_certainty_weighted=False
    )
    frame: ImageBatch = frames_of(1)

    empty: TrackEstimate = tracker.track(frame, np.zeros((0, 2)))
    tracker.track(frame, np.array([[3.0, 4.0]]))
    last: TrackEstimate = tracker.track(frame, np.array([[10.0, 20.0]]))

    assert empty.point_count == 0
    np.testing.assert_allclose(last.coordinates[0], [[4.0, 5.0], [10.0, 20.0]], atol=1e-5)
    assert [int(call["frame_index"]) for call in stub.step.calls] == [0, 1, 2]


def test_offline_models_without_points_estimate_none() -> None:
    stub: StubTapNext = StubTapNext()
    tapnext: TapNextOfflineTrackingModel = TapNextOfflineTrackingModel(
        stub.runtimes(), StubTapNext.CONFIGURATION, is_certainty_weighted=False
    )
    queries: QueryPoints = QueryPoints(frame_indices=np.zeros(0, dtype=np.int64), coordinates=np.zeros((0, 2)))

    for model in (tapnext, StubTapir().model(frame_batch_size=2, point_batch_size=2)):
        estimate: TrackEstimate = model.track(frames_of(3), queries, is_bidirectional=True)
        assert (estimate.frame_count, estimate.point_count) == (3, 0)


def test_causal_tapir_accepts_frames_before_the_first_point() -> None:
    tracker: OnlineTrackingModel = StubCausalTapir().open_online_model(4)

    empty: TrackEstimate = tracker.track(frames_of(1), np.zeros((0, 2)))
    first: TrackEstimate = tracker.track(frames_of(1), np.array([[3.0, 4.0]]))

    assert (empty.first_frame_index, empty.frame_count, empty.point_count) == (0, 1, 0)
    assert first.first_frame_index == 1
    np.testing.assert_allclose(first.coordinates[0], [[3.0, 4.0]], atol=1e-5)


def test_tapnext_online_settles_every_frame_at_once() -> None:
    tracker: OnlineTrackingModel = TapNextOnlineTrackingModel(
        StubTapNext().runtimes(), StubTapNext.CONFIGURATION, is_certainty_weighted=False
    )
    tracker.track(frames_of(1), np.array([[3.0, 4.0], [5.0, 6.0]]))

    rest: TrackEstimate = tracker.finish()

    assert (rest.first_frame_index, rest.frame_count, rest.point_count) == (1, 0, 2)
