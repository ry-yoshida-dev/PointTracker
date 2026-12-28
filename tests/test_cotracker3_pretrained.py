"""CoTracker3 on the released checkpoints against the authors' predictors (``--run-slow``, needs the extra)."""

from pathlib import Path

import numpy as np
import pytest
import torch
from cotracker.predictor import CoTrackerOnlinePredictor, CoTrackerPredictor
from model_downloader import ModelDownloader, WeightsSettings
from PIL import Image

from point_tracker import (
    CoordinatesPointSelector,
    PointFrame,
    PointTracker,
    PointTrackerSettings,
    PointTracks,
    TrackerBackend,
    TrackerLoader,
    TrackingSession,
    TrackingStream,
    VideoFrames,
)
from point_tracker.weights import CheckpointResolver

from .sample_video import sample_video

POINTS: list[tuple[float, float]] = [(100.0, 80.0), (200.0, 150.0), (60.0, 200.0)]
FRAME_SIZE: tuple[int, int] = (320, 240)
TOLERANCE_PIXELS: float = 1e-3

pytestmark = pytest.mark.slow


def hub_file(name: str) -> str:
    return str(CheckpointResolver.resolve(WeightsSettings(name=f"facebook/cotracker3/{name}"), ModelDownloader()).path)


def test_offline_matches_the_authors_predictor(video_path: Path) -> None:

    video: VideoFrames = sample_video(video_path, FRAME_SIZE, 12)
    tracker: PointTracker = TrackerLoader.load(
        PointTrackerSettings(
            backend=TrackerBackend.COTRACKER3, weights=WeightsSettings(name="facebook/cotracker3/scaled_offline.pth")
        )
    )
    session: TrackingSession = tracker.start_session(video)
    session.add_points(0, CoordinatesPointSelector.from_coordinates(POINTS[:2]))
    session.add_points(5, CoordinatesPointSelector.from_coordinates(POINTS[2:]))
    tracks: PointTracks = session.track()
    queries: torch.Tensor = torch.tensor([[0.0, *POINTS[0]], [0.0, *POINTS[1]], [5.0, *POINTS[2]]])[None]
    video_tensor: torch.Tensor = torch.from_numpy(video.pixels.copy()).permute(0, 3, 1, 2).float()[None]
    predictor: CoTrackerPredictor = CoTrackerPredictor(checkpoint=hub_file("scaled_offline.pth"))  # type: ignore[no-untyped-call]
    outputs: tuple[torch.Tensor, torch.Tensor] = predictor(video_tensor, queries)
    expected, expected_visible = outputs
    np.testing.assert_allclose(tracks.coordinates, expected[0].numpy(), atol=TOLERANCE_PIXELS)
    np.testing.assert_array_equal(tracks.is_visible, expected_visible[0].numpy())


@pytest.mark.parametrize("frame_count", [6, 24])
def test_stream_matches_the_authors_online_predictor(video_path: Path, frame_count: int) -> None:

    video: VideoFrames = sample_video(video_path, FRAME_SIZE, frame_count)
    tracker: PointTracker = TrackerLoader.load(
        PointTrackerSettings(
            backend=TrackerBackend.COTRACKER3, weights=WeightsSettings(name="facebook/cotracker3/scaled_online.pth")
        )
    )
    stream: TrackingStream = tracker.start_stream()
    settled: list[PointFrame] = []
    for index, pixels in enumerate(video):
        selector: CoordinatesPointSelector | None = (
            CoordinatesPointSelector.from_coordinates(POINTS) if index == 0 else None
        )
        settled.extend(stream.push(Image.fromarray(pixels), selector))
    settled.extend(stream.finish())
    predictor: CoTrackerOnlinePredictor = CoTrackerOnlinePredictor(checkpoint=hub_file("scaled_online.pth"))  # type: ignore[no-untyped-call]
    video_tensor: torch.Tensor = torch.from_numpy(video.pixels.copy()).permute(0, 3, 1, 2).float()[None]
    predictor(video_chunk=video_tensor, is_first_step=True, queries=torch.tensor([[0.0, *p] for p in POINTS])[None])
    step: int = predictor.step
    outputs: tuple[torch.Tensor, torch.Tensor] = (torch.zeros(0), torch.zeros(0))
    for start in range(0, max(len(video) - step, 1), step):
        outputs = predictor(video_chunk=video_tensor[:, start : start + 2 * step])
    expected, expected_visible = outputs
    np.testing.assert_allclose(
        np.stack([frame.coordinates for frame in settled]), expected[0].numpy(), atol=TOLERANCE_PIXELS
    )
    np.testing.assert_array_equal(np.stack([frame.is_visible for frame in settled]), expected_visible[0].numpy())
