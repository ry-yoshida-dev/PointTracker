"""AllTracker on the released checkpoint against the authors' network (``--run-slow``, needs the extra).

Frames are read at the model size and queried on whole pixels, so the points read the authors' dense maps exactly.
"""

import gc
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest
import torch
from alltracker.nets.alltracker import Net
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

if TYPE_CHECKING:
    from alltracker.nets.alltracker import Net

pytestmark = pytest.mark.slow

FRAME_SIZE: tuple[int, int] = (256, 144)
FRAME_COUNT: int = 20
POINTS: list[tuple[float, float]] = [(100.0, 80.0), (200.0, 50.0), (60.0, 120.0)]
LATE_POINTS: list[tuple[float, float]] = [(120.0, 100.0), (30.0, 40.0)]
LATE_FRAME: int = 6
TOLERANCE_PIXELS: float = 1e-2
SCORE_TOLERANCE: float = 1e-3


def checkpoint_path() -> Path:
    return CheckpointResolver.resolve(WeightsSettings(name="aharley/alltracker/alltracker.pth"), ModelDownloader()).path


def upstream_tracks(
    video: VideoFrames, query_frame: int, points: list[tuple[float, float]]
) -> tuple[np.ndarray, np.ndarray]:
    """Read the authors' dense tracks of a query frame, composed as their demo does, at whole-pixel points."""
    from alltracker.nets.alltracker import Net

    network: Net = Net(16)  # type: ignore[no-untyped-call]
    loaded: dict[str, dict[str, torch.Tensor]] = torch.load(checkpoint_path(), map_location="cpu", weights_only=True)
    network.load_state_dict(loaded["model"])
    network.eval()
    frames: torch.Tensor = torch.from_numpy(video.pixels.copy()).permute(0, 3, 1, 2).float()

    flows, visconfs = sliding(network, frames[query_frame:])
    if query_frame > 0:
        backward_flows, backward_visconfs = sliding(network, frames[: query_frame + 1].flip(0))
        flows = torch.cat([backward_flows.flip(0)[:-1], flows])
        visconfs = torch.cat([backward_visconfs.flip(0)[:-1], visconfs])
    columns: list[int] = [int(x) for x, _ in points]
    rows: list[int] = [int(y) for _, y in points]
    displacement: np.ndarray = flows[:, :, rows, columns].transpose(1, 2).double().numpy()
    scores: np.ndarray = (visconfs[:, 0, rows, columns] * visconfs[:, 1, rows, columns]).double().numpy()
    del network
    gc.collect()
    return np.array(points)[None] + displacement, scores


def sliding(network: "Net", clip: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the authors' sliding-window inference: flows (T, 2, H, W) and visibility-confidence (T, 2, H, W)."""
    with torch.no_grad():
        result: object = network.forward_sliding(clip[None], iters=4)  # type: ignore[no-untyped-call]
    outputs: tuple[torch.Tensor, ...] = cast("tuple[torch.Tensor, ...]", result)
    return outputs[0][0], outputs[1][0]


@pytest.fixture(autouse=True)
def limited_threads() -> None:
    torch.set_num_threads(4)


def load_tracker() -> PointTracker:
    return TrackerLoader.load(
        PointTrackerSettings(
            backend=TrackerBackend.ALLTRACKER,
            weights=WeightsSettings(name=str(checkpoint_path())),
            parameters={"model_size": {"width": FRAME_SIZE[0], "height": FRAME_SIZE[1]}},
        )
    )


def test_offline_matches_the_authors_demo(video_path: Path) -> None:
    video: VideoFrames = sample_video(video_path, FRAME_SIZE, FRAME_COUNT)
    expected_first, first_scores = upstream_tracks(video, 0, POINTS)
    expected_late, late_scores = upstream_tracks(video, LATE_FRAME, LATE_POINTS)

    session: TrackingSession = load_tracker().start_session(video)
    session.add_points(0, CoordinatesPointSelector.from_coordinates(POINTS))
    session.add_points(LATE_FRAME, CoordinatesPointSelector.from_coordinates(LATE_POINTS))
    tracks: PointTracks = session.track()

    np.testing.assert_allclose(
        tracks.coordinates, np.concatenate([expected_first, expected_late], axis=1), atol=TOLERANCE_PIXELS
    )
    np.testing.assert_allclose(
        tracks.visibility_scores, np.concatenate([first_scores, late_scores], axis=1), atol=SCORE_TOLERANCE
    )


def test_stream_matches_the_authors_demo(video_path: Path) -> None:
    video: VideoFrames = sample_video(video_path, FRAME_SIZE, FRAME_COUNT)
    expected, _ = upstream_tracks(video, 0, POINTS)

    stream: TrackingStream = load_tracker().start_stream()
    settled: list[PointFrame] = list(
        stream.push(Image.fromarray(video.pixels[0]), CoordinatesPointSelector.from_coordinates(POINTS))
    )
    for pixels in video.pixels[1:]:
        settled.extend(stream.push(Image.fromarray(pixels)))
    settled.extend(stream.finish())

    np.testing.assert_allclose(np.stack([frame.coordinates for frame in settled]), expected, atol=TOLERANCE_PIXELS)
