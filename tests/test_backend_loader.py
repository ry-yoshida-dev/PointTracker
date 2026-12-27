import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest
from license_kit import UNDECLARED_LICENSE, IntendedUse, License, UsePolicy, UseRestrictionError
from model_downloader import ModelDownloader

from point_tracker import (
    CoordinatesPointQuery,
    GraphExportSettings,
    PointTracker,
    PointTrackerSettings,
    PointTracks,
    RuntimeKind,
    TrackerBackend,
    TrackerCheckpoint,
    VideoFrames,
)
from point_tracker.graphs import TrackerExportManifest

from .drift_backend import DriftLoader

COMMERCIAL_USE: UsePolicy = UsePolicy(
    intended_use=IntendedUse(
        is_commercial=True,
        is_research_only=False,
        is_used_for_ai_training=False,
        is_modified=False,
        is_combined=True,
        is_redistributed=False,
        is_offered_over_network=False,
    )
)


@pytest.fixture
def checkpoint_settings(tmp_path: Path) -> PointTrackerSettings:
    checkpoint: Path = tmp_path / "drift.pth"
    checkpoint.write_bytes(b"")
    return PointTrackerSettings(backend=TrackerBackend.COTRACKER3, weights_path=str(checkpoint))


def test_onnx_export_tracks_like_pytorch(
    checkpoint_settings: PointTrackerSettings, frames: VideoFrames, tmp_path: Path
) -> None:
    query: CoordinatesPointQuery = CoordinatesPointQuery.from_coordinates([(10.0, 10.0)])
    expected: PointTracks = (
        DriftLoader(None).load(checkpoint_settings, ModelDownloader()).track(frames, query, frame_index=2)
    )
    export_directory: Path = tmp_path / "export"
    DriftLoader(None).export(checkpoint_settings, export_directory, GraphExportSettings(), ModelDownloader())
    manifest: TrackerExportManifest = TrackerExportManifest.read(export_directory)
    assert manifest.runtime is RuntimeKind.ONNX and manifest.configuration == {"score": 0.75}
    assert manifest.source_weights == "drift.pth"
    onnx_settings: PointTrackerSettings = dataclasses.replace(
        checkpoint_settings, weights_path=str(export_directory), runtime=RuntimeKind.ONNX
    )
    actual: PointTracks = DriftLoader(None).load(onnx_settings, ModelDownloader()).track(frames, query, frame_index=2)
    np.testing.assert_allclose(actual.coordinates, expected.coordinates, atol=1e-6)
    np.testing.assert_allclose(actual.visibility_scores, 0.75)


def test_manifest_of_an_earlier_export_is_read(tmp_path: Path) -> None:
    document: str = """{
  "backend": "tapnext",
  "runtime": "triton",
  "graph_names": {"step": "tapnextpp_step", "certainty": "tapnextpp_certainty"},
  "configuration": {
    "model_height": 512, "model_width": 512, "coordinate_height": 256, "coordinate_width": 256,
    "patch_count": 1024, "depth": 12, "convolution_history": 3, "lru_width": 768
  }
}
"""
    (tmp_path / "point_tracker_export.json").write_text(document, encoding="utf-8")

    manifest: TrackerExportManifest = TrackerExportManifest.read(tmp_path)

    assert manifest == TrackerExportManifest(
        backend=TrackerBackend.TAPNEXT,
        runtime=RuntimeKind.TRITON,
        graph_names={"step": "tapnextpp_step", "certainty": "tapnextpp_certainty"},
        configuration=json.loads(document)["configuration"],
        source_weights=None,
    )


def test_triton_export_names_models_after_the_checkpoint(
    checkpoint_settings: PointTrackerSettings, tmp_path: Path
) -> None:
    DriftLoader(None).export(
        checkpoint_settings, tmp_path, GraphExportSettings(runtime=RuntimeKind.TRITON), ModelDownloader()
    )

    manifest: TrackerExportManifest = TrackerExportManifest.read(tmp_path)

    assert manifest.runtime is RuntimeKind.TRITON
    assert set(manifest.graph_names.values()) == {f"drift_{role}" for role in manifest.graph_names}
    for name in manifest.graph_names.values():
        assert (tmp_path / "model_repository" / name / "1" / "model.onnx").is_file()


def test_export_of_an_export_is_rejected(checkpoint_settings: PointTrackerSettings, tmp_path: Path) -> None:
    onnx_settings: PointTrackerSettings = dataclasses.replace(checkpoint_settings, runtime=RuntimeKind.ONNX)

    with pytest.raises(ValueError, match="export from a checkpoint"):
        onnx_settings.export(tmp_path / "export")


def test_export_of_other_runtime_is_rejected(checkpoint_settings: PointTrackerSettings, tmp_path: Path) -> None:
    export_directory: Path = tmp_path / "export"

    DriftLoader(None).export(checkpoint_settings, export_directory, GraphExportSettings(), ModelDownloader())
    triton_settings: PointTrackerSettings = dataclasses.replace(
        checkpoint_settings, weights_path=str(export_directory), runtime=RuntimeKind.TRITON
    )
    with pytest.raises(ValueError, match="export for"):
        DriftLoader(None).load(triton_settings, ModelDownloader())


def test_use_of_a_checkpoint_is_checked_against_its_declared_license(
    checkpoint_settings: PointTrackerSettings,
) -> None:
    downloader: ModelDownloader = ModelDownloader(use_policy=COMMERCIAL_USE)

    with pytest.raises(UseRestrictionError) as raised:
        DriftLoader(None).load(checkpoint_settings, downloader)
    assert raised.value.assessment.licenses == frozenset({UNDECLARED_LICENSE})
    declared: PointTrackerSettings = dataclasses.replace(checkpoint_settings, weights_license=License.MIT)
    tracker: PointTracker = DriftLoader(None).load(declared, downloader)
    assert tracker.use_assessment is not None
    assert DriftLoader(None).load(checkpoint_settings, ModelDownloader()).use_assessment is None


@pytest.mark.parametrize(
    ("source_weights", "restricting"),
    [(TrackerCheckpoint.COTRACKER3_SCALED_OFFLINE, "CC BY-NC 4.0"), (None, "Undeclared")],
)
def test_use_of_an_export_is_checked_for_the_checkpoint_it_was_made_from(
    checkpoint_settings: PointTrackerSettings, tmp_path: Path, source_weights: str | None, restricting: str
) -> None:
    export_directory: Path = tmp_path / "export"
    DriftLoader(None).export(checkpoint_settings, export_directory, GraphExportSettings(), ModelDownloader())
    manifest_path: Path = export_directory / TrackerExportManifest.MANIFEST_FILE
    document: dict[str, object] = json.loads(manifest_path.read_text(encoding="utf-8"))
    del document["source_weights"]  # as in exports made before it was recorded
    if source_weights is not None:
        document["source_weights"] = source_weights
    manifest_path.write_text(json.dumps(document), encoding="utf-8")
    onnx_settings: PointTrackerSettings = dataclasses.replace(
        checkpoint_settings, weights_path=str(export_directory), runtime=RuntimeKind.ONNX
    )

    with pytest.raises(UseRestrictionError, match=restricting):
        DriftLoader(None).load(onnx_settings, ModelDownloader(use_policy=COMMERCIAL_USE))
    assert DriftLoader(None).load(onnx_settings, ModelDownloader()).use_assessment is None
