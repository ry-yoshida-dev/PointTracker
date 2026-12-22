import urllib.request
from pathlib import Path

import numpy as np
import pytest

from point_tracker import PointTracker, PointTrackerSettings, TrackerBackend, VideoFrames

from .drifting_models import DelayedDriftingModel, DriftingVideoTrackingModel

RUN_SLOW_OPTION: str = "--run-slow"
SLOW_MARKER: str = "slow"
VIDEO_URL: str = "https://raw.githubusercontent.com/facebookresearch/co-tracker/main/assets/apple.mp4"
FRAME_COUNT: int = 6
FRAME_WIDTH: int = 40
FRAME_HEIGHT: int = 30
STREAM_DELAY: int = 2


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(RUN_SLOW_OPTION, action="store_true", default=False, help="run tests that load real models")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if config.getoption(RUN_SLOW_OPTION):
        return
    skip_slow: pytest.MarkDecorator = pytest.mark.skip(reason=f"needs {RUN_SLOW_OPTION}")
    for item in items:
        if SLOW_MARKER in item.keywords:
            item.add_marker(skip_slow)


@pytest.fixture
def frames() -> VideoFrames:
    generator: np.random.Generator = np.random.default_rng(0)
    return VideoFrames(pixels=generator.integers(0, 256, (FRAME_COUNT, FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8))


@pytest.fixture
def settings() -> PointTrackerSettings:
    return PointTrackerSettings(backend=TrackerBackend.COTRACKER3, weights_path="unused.pth")


@pytest.fixture
def tracker(settings: PointTrackerSettings) -> PointTracker:
    return PointTracker(settings, DriftingVideoTrackingModel(), DelayedDriftingModel(STREAM_DELAY))


@pytest.fixture(scope="session")
def video_path(request: pytest.FixtureRequest) -> Path:
    directory: Path = request.config.cache.mkdir("videos") if request.config.cache else Path(".pytest_videos")
    path: Path = directory / "apple.mp4"
    if not path.is_file():
        urllib.request.urlretrieve(VIDEO_URL, path)
    return path
