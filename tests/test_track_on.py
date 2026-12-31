import dataclasses
from collections.abc import Callable
from functools import partial
from pathlib import Path

import numpy as np
import pytest
import torch
import track_on
from array_type import Float64Array
from image_container import ImageBatch
from image_tools import ImageSize
from inference_engine import RuntimeSettings
from license_kit import UNDECLARED_LICENSE
from model_downloader import DownloadedModel

from point_tracker import OnlineTrackingModel, TrackEstimate
from point_tracker.backends.online_replay import OnlineReplayTrackingModel
from point_tracker.backends.track_on.frame_adapter import TrackOnFrameAdapter
from point_tracker.backends.track_on.loader import TrackOnBackendLoader
from point_tracker.backends.track_on.support_grid import TrackOnSupportGrid
from point_tracker.queries import QueryPoints

from .stub_backends import IMAGE_SIZE, SIZE, StubTrackOn


def frames_of(count: int) -> ImageBatch:
    return ImageBatch.from_tensor(torch.zeros((count, 3, SIZE, SIZE), dtype=torch.uint8))


def checkpoint_of(directory: Path, *additional_files: Path) -> DownloadedModel:
    return DownloadedModel(
        weights_path=directory / "track_on_r.pt",
        additional_file_paths=additional_files,
        directory=directory,
        license=UNDECLARED_LICENSE,
    )


@pytest.fixture
def read_backbones(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    """Record which backbone is read, then stop as if the files did not fit."""
    backbones: list[Path] = []

    def from_checkpoint(checkpoint_path: Path, backbone_path: Path, config: track_on.TrackOnConfig) -> None:
        backbones.append(backbone_path)
        raise ValueError("no weights")

    monkeypatch.setattr(track_on.TrackOnModels, "from_checkpoint", from_checkpoint)
    return backbones


def test_frame_adapter_resizes_without_antialiasing() -> None:
    columns: torch.Tensor = torch.tensor([0, 255, 255, 0], dtype=torch.uint8).repeat(SIZE)
    frame_adapter: TrackOnFrameAdapter = TrackOnFrameAdapter(
        image_size=ImageSize(width=4 * SIZE, height=SIZE), model_size=IMAGE_SIZE, coordinate_size=IMAGE_SIZE
    )

    resized: torch.Tensor = frame_adapter.prepare(ImageBatch.from_tensor(columns.expand(1, 3, SIZE, -1).contiguous()))

    # Every model pixel lies between the two middle columns of its four; antialiasing would mix in the black ones.
    assert resized.shape == (1, 3, SIZE, SIZE) and bool((resized == 1.0).all())
    np.testing.assert_allclose(frame_adapter.to_model(np.array([[1.5, 0.0]])), [[0.5, 0.5]])


def test_support_grid_keeps_the_margin_of_the_authors() -> None:
    grid: Float64Array = TrackOnSupportGrid(3).coordinates(ImageSize(width=640, height=480))

    np.testing.assert_allclose(grid[:3], [[9.5, 9.5], [319.5, 9.5], [629.5, 9.5]])
    np.testing.assert_allclose(grid[-1], [629.5, 469.5])
    np.testing.assert_allclose(TrackOnSupportGrid(1).coordinates(ImageSize(width=640, height=480)), [[319.5, 239.5]])
    assert TrackOnSupportGrid(0).coordinates(ImageSize(width=640, height=480)).shape == (0, 2)
    with pytest.raises(ValueError, match="too flat"):
        TrackOnSupportGrid(3).coordinates(ImageSize(width=640, height=20))


def test_points_join_with_an_empty_memory_and_support_points_stay_out_of_the_estimate() -> None:
    stub: StubTrackOn = StubTrackOn()
    tracker: OnlineTrackingModel = stub.open_online_model(support_grid_size=2)
    frame: ImageBatch = frames_of(1)

    empty: TrackEstimate = tracker.track(frame, np.zeros((0, 2)))
    first: TrackEstimate = tracker.track(frame, np.array([[3.0, 4.0]]))
    second: TrackEstimate = tracker.track(frame, np.array([[10.0, 20.0], [1.0, 1.0]]))

    assert empty.point_count == 0 and empty.frame_count == 1
    np.testing.assert_allclose(first.coordinates[0], [[3.0, 4.0]], atol=1e-5)
    np.testing.assert_allclose(second.coordinates[0], [[4.0, 5.0], [10.0, 20.0], [1.0, 1.0]], atol=1e-5)
    assert second.first_frame_index == 2 and tracker.finish().point_count == 3
    is_empty: torch.Tensor = stub.step.calls[-1]["is_memory_empty"]
    # Four support points have seen two frames, the first point one, the points that join none.
    assert (~is_empty).sum(dim=1).tolist() == [2, 2, 2, 2, 1, 0, 0]


def test_memory_forgets_the_oldest_frame() -> None:
    stub: StubTrackOn = StubTrackOn()
    tracker: OnlineTrackingModel = stub.open_online_model(support_grid_size=0)
    tracker.track(frames_of(1), np.array([[3.0, 4.0]]))
    for _ in range(StubTrackOn.MEMORY_SIZE + 1):
        tracker.track(frames_of(1), np.zeros((0, 2)))

    call: dict[str, torch.Tensor] = stub.step.calls[-1]
    assert call["memory"][0, :, 0].tolist() == [2.0, 3.0, 4.0] and not bool(call["is_memory_empty"].any())


def test_frames_without_a_point_to_track_are_not_encoded() -> None:
    stub: StubTrackOn = StubTrackOn()
    tracker: OnlineTrackingModel = stub.open_online_model(support_grid_size=0)

    empty: TrackEstimate = tracker.track(frames_of(1), np.zeros((0, 2)))
    joined: TrackEstimate = tracker.track(frames_of(1), np.array([[3.0, 4.0]]))

    assert empty.frame_count == 1 and joined.first_frame_index == 1
    assert len(stub.frame_encoder.calls) == len(stub.step.calls) == 1


def test_replay_tracks_the_support_grid_from_the_first_frame_in_both_directions() -> None:
    stub: StubTrackOn = StubTrackOn()
    offline_model, open_online_model = TrackOnBackendLoader({"support_grid_size": 2}, RuntimeSettings()).assemble(
        StubTrackOn.CONFIGURATION, stub.runtimes()
    )
    queries: QueryPoints = QueryPoints(
        frame_indices=np.array([2], dtype=np.int64), coordinates=np.array([[10.0, 20.0]])
    )

    estimate: TrackEstimate = offline_model.track(frames_of(5), queries, is_bidirectional=True)

    np.testing.assert_allclose(estimate.coordinates[:, 0, 0], [12.0, 11.0, 10.0, 11.0, 12.0], atol=1e-5)
    assert [len(call["query_features"]) for call in stub.step.calls] == [4, 4, 5, 5, 5] * 2
    assert offline_model.default_visibility_threshold == 0.8 and open_online_model is not None


def test_replay_gives_what_online_tracking_gives() -> None:
    open_online_model: Callable[[], OnlineTrackingModel] = partial(StubTrackOn().open_online_model, 2)
    queries: QueryPoints = QueryPoints(
        frame_indices=np.array([2, 0], dtype=np.int64), coordinates=np.array([[10.0, 20.0], [3.0, 4.0]])
    )
    offline: TrackEstimate = OnlineReplayTrackingModel(open_online_model, 0.8, is_replayed_from_first_frame=True).track(
        frames_of(4), queries, is_bidirectional=False
    )

    tracker: OnlineTrackingModel = open_online_model()
    online: list[TrackEstimate] = [
        tracker.track(frames_of(1), queries.coordinates[queries.frame_indices == index]) for index in range(4)
    ]

    np.testing.assert_array_equal(offline.coordinates[:, 1], [part.coordinates[0, 0] for part in online])
    np.testing.assert_array_equal(offline.coordinates[2:, 0], [part.coordinates[0, 1] for part in online[2:]])


def test_memory_size_of_exported_models_is_fixed() -> None:
    TrackOnBackendLoader({}, RuntimeSettings()).assemble(StubTrackOn.CONFIGURATION, StubTrackOn().runtimes())
    with pytest.raises(ValueError, match="remember 3 frames"):
        TrackOnBackendLoader({"memory_size": 72}, RuntimeSettings()).assemble(
            StubTrackOn.CONFIGURATION, StubTrackOn().runtimes()
        )


def test_backbone_of_the_catalog_is_taken_unless_a_file_is_given(tmp_path: Path, read_backbones: list[Path]) -> None:
    companion: Path = tmp_path / "model.safetensors"
    own: Path = tmp_path / "own.safetensors"
    own.touch()
    checkpoint: DownloadedModel = checkpoint_of(tmp_path, companion)

    for parameters in ({}, {"backbone_file": str(own)}):
        with pytest.raises(ValueError, match="no weights"):
            TrackOnBackendLoader(parameters, RuntimeSettings()).read_checkpoint(checkpoint)
    with pytest.raises(ValueError, match="no weights"):
        TrackOnBackendLoader({"backbone_file": str(own)}, RuntimeSettings()).read_checkpoint(
            dataclasses.replace(checkpoint, additional_file_paths=())
        )

    assert read_backbones == [companion, own, own]


def test_missing_backbone_is_reported_with_what_to_do(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Set parameters.backbone_file"):
        TrackOnBackendLoader({}, RuntimeSettings()).read_checkpoint(checkpoint_of(tmp_path))
    with pytest.raises(FileNotFoundError, match="backbone_file"):
        TrackOnBackendLoader(
            {"backbone_file": str(tmp_path / "missing.safetensors")}, RuntimeSettings()
        ).read_checkpoint(checkpoint_of(tmp_path))
