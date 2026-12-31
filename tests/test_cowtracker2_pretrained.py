"""CoWTracker2 on its released checkpoint against the authors' ``track_points`` (``--run-slow``, needs the extra).

Both run in float32, the weights mapped to the file, one model at a time. The points are queried on the middle of three
frames, so that they are tracked in both directions on clips of two frames, which takes 6 GB of memory.
"""

import gc
from pathlib import Path

import cowtracker2
import numpy as np
import pytest
import torch
from array_type import Float64Array
from cowtracker2.model import _skip_init  # pyright: ignore[reportPrivateUsage]
from image_container import ImageBatch
from inference_engine import Device, RuntimeSettings
from model_downloader import ModelDownloader, WeightsSettings
from safetensors.torch import load_file  # pyright: ignore[reportUnknownVariableType]

from point_tracker import (
    CoordinatesPointSelector,
    PointTrackerSettings,
    PointTracks,
    TrackerBackend,
    TrackerLoader,
)
from point_tracker.loading import CheckpointResolver

from .sample_video import sample_video

pytestmark = pytest.mark.slow

FRAME_SIZE: tuple[int, int] = (480, 270)
FRAME_COUNT: int = 3
QUERY_FRAME: int = 1
POINTS: list[tuple[float, float]] = [(100.0, 80.0), (320.0, 200.0), (250.5, 150.25)]
TOLERANCE_PIXELS: float = 1e-2
SCORE_TOLERANCE: float = 1e-3
WEIGHTS: WeightsSettings = WeightsSettings(name="cowtracker2")


def upstream_tracks(video: ImageBatch) -> dict[str, np.ndarray]:
    path: Path = CheckpointResolver.resolve(WEIGHTS, ModelDownloader()).weights_path
    with _skip_init():
        model: cowtracker2.CoWTracker2 = cowtracker2.CoWTracker2()
    model.load_state_dict(load_file(path), assign=True)
    model.autocast_dtype = torch.float32
    model.eval().requires_grad_(False)
    queries: Float64Array = np.array([(float(QUERY_FRAME), *point) for point in POINTS])
    outputs: dict[str, np.ndarray] = cowtracker2.track_points(
        model, video.pixels.permute(0, 2, 3, 1).contiguous().numpy(), queries, device="cpu"
    )
    return outputs


def test_offline_matches_the_authors_tracker(video_path: Path) -> None:
    torch.set_num_threads(4)
    video: ImageBatch = sample_video(video_path, FRAME_SIZE, FRAME_COUNT)
    expected: dict[str, np.ndarray] = upstream_tracks(video)
    gc.collect()

    tracks: PointTracks = TrackerLoader.load_offline(
        PointTrackerSettings(
            backend=TrackerBackend.COWTRACKER2, weights=WEIGHTS, execution=RuntimeSettings(device=Device.CPU)
        )
    ).track(video, {QUERY_FRAME: CoordinatesPointSelector.from_coordinates(POINTS)})

    assert tracks.motion_scores is not None
    print(f"positions differ by at most {np.abs(tracks.coordinates - expected['tracks']).max():.2e} pixels")
    np.testing.assert_allclose(tracks.coordinates, expected["tracks"], atol=TOLERANCE_PIXELS, rtol=0)
    np.testing.assert_allclose(tracks.visibility_scores, expected["vis"], atol=SCORE_TOLERANCE, rtol=0)
    np.testing.assert_allclose(tracks.motion_scores, expected["motion"], atol=SCORE_TOLERANCE, rtol=0)
    np.testing.assert_array_equal(tracks.is_visible, expected["visible"])
    np.testing.assert_array_equal(tracks.is_moving(), expected["moving"])
