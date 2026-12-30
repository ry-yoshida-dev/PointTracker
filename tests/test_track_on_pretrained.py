"""Track-On-R on its released checkpoint against the authors' predictor.

Runs with ``--run-slow``, needs the ``track_on`` extra and access to the gated DINOv3 repository. The authors' code is
no installable package, so ``track_on_r_reference.json`` holds what ``Predictor.forward`` of
https://github.com/gorkaydemir/track_on gave for the same frames, with its defaults, on a CPU: ``[x, y]`` with pixel
centers at +0.5, and visibility flags, per frame and point; both are 0 before the query frame.
"""

import dataclasses
import gc
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from array_type import BoolArray, Float64Array
from image_container import ImageBatch
from inference_engine import Device, RuntimeKind, RuntimeSettings
from model_downloader import WeightsSettings

from point_tracker import (
    CoordinatesPointSelector,
    OnlinePointTracker,
    PointFrame,
    PointTrackerSettings,
    PointTracks,
    TrackerBackend,
    TrackerExporter,
    TrackerLoader,
)

from .sample_video import sample_video

pytestmark = pytest.mark.slow

REFERENCE_PATH: Path = Path(__file__).parent / "track_on_r_reference.json"
FRAME_SIZE: tuple[int, int] = (640, 360)
FRAME_COUNT: int = 8
POINTS: list[tuple[float, float]] = [(100.0, 80.0), (320.0, 200.0), (500.0, 300.0)]
LATE_POINTS: list[tuple[float, float]] = [(250.0, 150.0), (420.5, 90.25)]
LATE_FRAME: int = 3
SELECTORS: dict[int, CoordinatesPointSelector] = {
    0: CoordinatesPointSelector.from_coordinates(POINTS),
    LATE_FRAME: CoordinatesPointSelector.from_coordinates(LATE_POINTS),
}
TOLERANCE_PIXELS: float = 1e-2
SETTINGS: PointTrackerSettings = PointTrackerSettings(
    backend=TrackerBackend.TRACK_ON,
    weights=WeightsSettings(name="track-on-r"),
    execution=RuntimeSettings(device=Device.CPU),
)


def assert_matches_the_authors(tracks: PointTracks, name: str) -> None:
    reference: dict[str, dict[str, list[object]]] = json.loads(REFERENCE_PATH.read_text(encoding="utf-8"))
    expected: Float64Array = np.array(reference[name]["points"], dtype=np.float64) - 0.5
    is_tracked: BoolArray = np.arange(FRAME_COUNT)[:, None] >= tracks.query_frame_indices[None, :]
    np.testing.assert_allclose(tracks.coordinates[is_tracked], expected[is_tracked], atol=TOLERANCE_PIXELS)
    np.testing.assert_array_equal(tracks.is_visible, np.array(reference[name]["is_visible"], dtype=np.bool_))
    assert bool(np.isnan(tracks.coordinates[~is_tracked]).all())


@pytest.fixture(autouse=True)
def limited_threads() -> None:
    torch.set_num_threads(4)


@pytest.fixture
def video(video_path: Path) -> ImageBatch:
    return sample_video(video_path, FRAME_SIZE, FRAME_COUNT)


def test_offline_and_online_match_the_authors_predictor(video: ImageBatch) -> None:
    offline: PointTracks = TrackerLoader.load_offline(SETTINGS).track(video, SELECTORS, is_bidirectional=False)
    gc.collect()
    tracker: OnlinePointTracker = TrackerLoader.load_online(SETTINGS)
    settled: list[PointFrame] = []
    for index in range(FRAME_COUNT):
        settled.extend(tracker.track(video[index], SELECTORS.get(index)))
        assert len(settled) == index + 1
    settled.extend(tracker.finish())
    online: PointTracks = PointTracks.from_frames(settled, tracker.query_frame_indices)

    assert_matches_the_authors(offline, "first_and_late")
    np.testing.assert_array_equal(online.coordinates, offline.coordinates)
    np.testing.assert_array_equal(online.visibility_scores, offline.visibility_scores)


def test_support_grid_starts_on_the_first_frame_before_any_query(video: ImageBatch) -> None:
    tracks: PointTracks = TrackerLoader.load_offline(SETTINGS).track(
        video, {LATE_FRAME: SELECTORS[LATE_FRAME]}, is_bidirectional=False
    )

    assert_matches_the_authors(tracks, "late_only")


def test_onnx_export_matches_the_authors_predictor(video: ImageBatch, tmp_path: Path) -> None:
    TrackerExporter.export(SETTINGS, tmp_path)
    gc.collect()
    exported: PointTrackerSettings = dataclasses.replace(
        SETTINGS,
        weights=WeightsSettings(name=str(tmp_path)),
        execution=RuntimeSettings(device=Device.CPU, runtime=RuntimeKind.ONNX),
    )

    tracks: PointTracks = TrackerLoader.load_offline(exported).track(video, SELECTORS, is_bidirectional=False)

    assert_matches_the_authors(tracks, "first_and_late")
