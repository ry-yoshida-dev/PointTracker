import urllib.request
from functools import partial
from pathlib import Path

import numpy as np
import pytest
import torch
from array_type import UInt8Array
from image_container import ImageBatch
from license_kit import UNDECLARED_LICENSE

from point_tracker import OfflinePointTracker, OnlinePointTracker

from .drifting import DelayedDriftingOnlineTrackingModel, DriftingOfflineTrackingModel

RUN_SLOW_OPTION: str = "--run-slow"
SLOW_MARKER: str = "slow"
VIDEO_URL: str = "https://raw.githubusercontent.com/facebookresearch/co-tracker/main/assets/apple.mp4"
FRAME_COUNT: int = 6
FRAME_WIDTH: int = 40
FRAME_HEIGHT: int = 30
SETTLING_DELAY: int = 2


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
def frames() -> ImageBatch:
    generator: np.random.Generator = np.random.default_rng(0)
    pixels: UInt8Array = generator.integers(0, 256, (FRAME_COUNT, 3, FRAME_HEIGHT, FRAME_WIDTH), dtype=np.uint8)
    return ImageBatch.from_tensor(torch.from_numpy(pixels))


@pytest.fixture
def offline_tracker() -> OfflinePointTracker:
    model: DriftingOfflineTrackingModel = DriftingOfflineTrackingModel()
    return OfflinePointTracker(model, UNDECLARED_LICENSE, model.default_visibility_threshold)


@pytest.fixture
def online_tracker() -> OnlinePointTracker:
    return OnlinePointTracker(
        partial(DelayedDriftingOnlineTrackingModel, SETTLING_DELAY),
        UNDECLARED_LICENSE,
        DriftingOfflineTrackingModel.default_visibility_threshold,
    )


@pytest.fixture(scope="session")
def video_path(request: pytest.FixtureRequest) -> Path:
    directory: Path = request.config.cache.mkdir("videos") if request.config.cache else Path(".pytest_videos")
    path: Path = directory / "apple.mp4"
    if not path.is_file():
        urllib.request.urlretrieve(VIDEO_URL, path)
    return path
