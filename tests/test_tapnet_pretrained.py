"""TAPIR, causal BootsTAPIR, BootsTAPNext and VimoTracker-Fast on released checkpoints against the authors' models.

Runs with ``--run-slow`` and needs the ``tapnet`` extra. Frames are read at the model size, so the authors' models
see the same pixels, and coordinates differ only by the half pixel of their convention.
"""

import gc
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest
import torch
from array_type import BoolArray, Float64Array
from image_container import ImageBatch
from model_downloader import ModelDownloader, WeightsSettings
from safetensors.torch import load_file  # pyright: ignore[reportUnknownVariableType]
from tapnet.tapnext.tapnext_torch import TAPNext
from tapnet.torch.tapir_model import TAPIR

from point_tracker import (
    CoordinatesPointSelector,
    OfflinePointTracker,
    OnlinePointTracker,
    PointFrame,
    PointTrackerSettings,
    PointTracks,
    TrackerBackend,
    TrackerLoader,
)
from point_tracker.loading import CheckpointResolver

from .sample_video import sample_video

if TYPE_CHECKING:
    from tapnet.torch import tapir_model

pytestmark = pytest.mark.slow

MODEL_SIZE: tuple[int, int] = (256, 256)
FRAME_COUNT: int = 5
POINTS: list[tuple[float, float]] = [(100.0, 80.0), (200.0, 150.0), (60.0, 200.0)]
LATE_POINTS: list[tuple[float, float]] = [(120.0, 100.0), (30.0, 40.0)]
LATE_FRAME: int = 2
TOLERANCE_PIXELS: float = 1e-2


def checkpoint_file(name: str) -> Path:
    return CheckpointResolver.resolve(WeightsSettings(name=name), ModelDownloader()).weights_path


def model_frames(video: ImageBatch) -> torch.Tensor:
    """Convert the video as the authors' models take it: (T, H, W, 3) in [-1, 1]."""
    return video.pixels.permute(0, 2, 3, 1).float() / 255.0 * 2.0 - 1.0


def model_queries(frame_indices: list[int], points: list[tuple[float, float]]) -> torch.Tensor:
    """Write queries ``[t, y, x]`` in the authors' convention, pixel centers at +0.5."""
    return torch.tensor([[float(frame), y + 0.5, x + 0.5] for frame, (x, y) in zip(frame_indices, points, strict=True)])


def visibility_probability(occlusion_logits: torch.Tensor, expected_distance_logits: torch.Tensor) -> torch.Tensor:
    return (1.0 - torch.sigmoid(occlusion_logits)) * (1.0 - torch.sigmoid(expected_distance_logits))


@pytest.fixture(autouse=True)
def limited_threads() -> None:
    torch.set_num_threads(4)


def test_tapir_matches_the_authors_model(video_path: Path) -> None:
    from tapnet.graphs.tapir.model_loading import TapirModelLoading

    video: ImageBatch = sample_video(video_path, MODEL_SIZE, FRAME_COUNT)
    checkpoint: Path = checkpoint_file("bootstapir-v2")
    frame_indices: list[int] = [0] * len(POINTS) + [LATE_FRAME] * len(LATE_POINTS)
    model: torch.nn.Module = TapirModelLoading.build(TapirModelLoading.read_state_dict(checkpoint), is_causal=False)
    with torch.no_grad():
        outputs: dict[str, torch.Tensor] = model(
            model_frames(video)[None], model_queries(frame_indices, POINTS + LATE_POINTS)[None]
        )
    expected_tracks: Float64Array = outputs["tracks"][0].transpose(0, 1).double().numpy() - 0.5
    expected_scores: torch.Tensor = visibility_probability(outputs["occlusion"][0], outputs["expected_dist"][0]).T
    del model
    gc.collect()

    tracker: OfflinePointTracker = TrackerLoader.load_offline(
        PointTrackerSettings(backend=TrackerBackend.TAPIR, weights=WeightsSettings(name=str(checkpoint)))
    )
    selectors: dict[int, CoordinatesPointSelector] = {
        0: CoordinatesPointSelector.from_coordinates(POINTS),
        LATE_FRAME: CoordinatesPointSelector.from_coordinates(LATE_POINTS),
    }
    tracks: PointTracks = tracker.track(video, selectors)

    np.testing.assert_allclose(tracks.coordinates, expected_tracks, atol=TOLERANCE_PIXELS)
    np.testing.assert_array_equal(tracks.is_visible, (expected_scores > 0.5).numpy())


def test_causal_tapir_online_matches_the_authors_online_model(video_path: Path) -> None:
    from tapnet.graphs.tapir.model_loading import TapirModelLoading

    video: ImageBatch = sample_video(video_path, MODEL_SIZE, FRAME_COUNT)
    checkpoint: Path = checkpoint_file("causal-bootstapir")
    model: TAPIR = cast(
        "tapir_model.TAPIR", TapirModelLoading.build(TapirModelLoading.read_state_dict(checkpoint), is_causal=True)
    )
    expected_tracks, expected_scores = run_causal_upstream(
        model, model_frames(video), model_queries([0] * len(POINTS), POINTS)
    )
    del model
    gc.collect()

    tracker: OnlinePointTracker = TrackerLoader.load_online(
        PointTrackerSettings(backend=TrackerBackend.CAUSAL_TAPIR, weights=WeightsSettings(name=str(checkpoint)))
    )
    selector: CoordinatesPointSelector = CoordinatesPointSelector.from_coordinates(POINTS)
    settled: list[PointFrame] = list(tracker.track(video[0], selector))
    for index in range(1, len(video)):
        settled.extend(tracker.track(video[index]))
    settled.extend(tracker.finish())

    np.testing.assert_allclose(
        np.stack([frame.coordinates for frame in settled]), expected_tracks - 0.5, atol=TOLERANCE_PIXELS
    )
    np.testing.assert_array_equal(np.stack([frame.is_visible for frame in settled]), expected_scores > 0.5)


def run_causal_upstream(
    model: "tapir_model.TAPIR", video: torch.Tensor, query_points: torch.Tensor
) -> tuple[Float64Array, Float64Array]:
    """Track online as in the authors' causal TAPIR demo; queries on frame 0. Tracks (T, N, 2), scores (T, N)."""
    frames: torch.Tensor = video[None]
    tracks: list[torch.Tensor] = []
    scores: list[torch.Tensor] = []
    with torch.no_grad():
        grids: tapir_model.FeatureGrids = model.get_feature_grids(frames[:, 0:1], is_training=False)
        query_features: tapir_model.QueryFeatures = model.get_query_features(
            frames[:, 0:1], is_training=False, query_points=query_points[None], feature_grids=grids
        )
        # The authors annotate the causal context as one dict, but it is one dict per refinement iteration.
        state: list[dict[str, torch.Tensor]] = cast(
            "list[dict[str, torch.Tensor]]",
            model.construct_initial_causal_state(  # type: ignore[no-untyped-call]
                query_points.shape[0], len(query_features.resolutions) - 1
            ),
        )
        for index in range(frames.shape[1]):
            frame: torch.Tensor = frames[:, index : index + 1]
            trajectories = model.estimate_trajectories(
                (frame.shape[-3], frame.shape[-2]),
                is_training=False,
                feature_grids=model.get_feature_grids(frame, is_training=False),
                query_features=query_features,
                query_points_in_video=None,
                query_chunk_size=64,
                causal_context=cast("dict[str, torch.Tensor]", state),
                get_causal_context=True,
            )
            state = trajectories["causal_context"]
            tracks.append(trajectories["tracks"][-1][0, :, 0])
            occlusion: torch.Tensor = trajectories["occlusion"][-1][0, :, 0]
            scores.append(visibility_probability(occlusion, trajectories["expected_dist"][-1][0, :, 0]))
    return torch.stack(tracks).double().numpy(), torch.stack(scores).double().numpy()


@pytest.mark.parametrize("name", ["bootstapnext", "vimo-fast"])
def test_tapnext_matches_the_authors_model(name: str, video_path: Path) -> None:
    from tapnet.graphs.tapnext import TapNextNetwork
    from tapnet.tapnext import tapnext_torch

    video: ImageBatch = sample_video(video_path, MODEL_SIZE, FRAME_COUNT)
    checkpoint: Path = checkpoint_file(name)
    frame_indices: list[int] = [0] * len(POINTS) + [LATE_FRAME] * len(LATE_POINTS)
    model: TAPNext = tapnext_torch.TAPNext(image_size=MODEL_SIZE)  # type: ignore[no-untyped-call]
    is_safetensors: bool = checkpoint.suffix == ".safetensors"
    model.load_state_dict(
        load_file(checkpoint) if is_safetensors else TapNextNetwork.from_checkpoint(checkpoint).state_dict()
    )
    model.eval()
    frames: torch.Tensor = model_frames(video)
    query_points: torch.Tensor = model_queries(frame_indices, POINTS + LATE_POINTS)
    expected_tracks: list[Float64Array] = []
    expected_visible: list[Float64Array] = []
    state: object = None
    with torch.no_grad():
        for index in range(FRAME_COUNT):
            frame: torch.Tensor = frames[None, index : index + 1]
            outputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor, object] = (
                model(video=frame, query_points=query_points[None])
                if state is None
                else model(video=frame, state=state)
            )
            tracks, _, visible_logits, state = outputs
            expected_tracks.append(tracks[0, 0].flip(-1).double().numpy() - 0.5)
            expected_visible.append((visible_logits[0, 0, :, 0] > 0).numpy())
    del model
    gc.collect()

    tracker: OfflinePointTracker = TrackerLoader.load_offline(
        PointTrackerSettings(backend=TrackerBackend.TAPNEXT, weights=WeightsSettings(name=str(checkpoint)))
    )
    selectors: dict[int, CoordinatesPointSelector] = {
        0: CoordinatesPointSelector.from_coordinates(POINTS),
        LATE_FRAME: CoordinatesPointSelector.from_coordinates(LATE_POINTS),
    }
    result: PointTracks = tracker.track(video, selectors, is_bidirectional=False)

    is_tracked: BoolArray = np.arange(FRAME_COUNT)[:, None] >= np.array(frame_indices)[None, :]
    np.testing.assert_allclose(
        result.coordinates[is_tracked], np.stack(expected_tracks)[is_tracked], atol=TOLERANCE_PIXELS
    )
    np.testing.assert_array_equal(result.is_visible[is_tracked], np.stack(expected_visible)[is_tracked])
    assert bool(np.isnan(result.coordinates[~is_tracked]).all())
