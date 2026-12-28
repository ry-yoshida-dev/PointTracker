import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest
from image_container import ImageBatch
from inference_engine import OnnxExportSettings, RuntimeKind, RuntimeSettings
from license_kit import UNDECLARED_LICENSE, IntendedUse, License, LicenseExpression, UsePolicy, UseRestrictionError
from model_downloader import ModelDownloader, WeightsSettings

from point_tracker import (
    TRACKER_WEIGHTS,
    CoordinatesPointSelector,
    PointTrackerSettings,
    PointTracks,
    TrackerBackend,
    TrackerExporter,
    TrackerLoader,
)
from point_tracker.export import ExportedTrackerModels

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


@pytest.fixture(autouse=True)
def drift_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(TrackerBackend, "loader", property(lambda _: DriftLoader))


@pytest.fixture
def checkpoint_settings(tmp_path: Path) -> PointTrackerSettings:
    checkpoint: Path = tmp_path / "drift.pth"
    checkpoint.write_bytes(b"")
    return PointTrackerSettings(backend=TrackerBackend.COTRACKER3, weights=WeightsSettings(name=str(checkpoint)))


def test_onnx_export_tracks_like_pytorch(
    checkpoint_settings: PointTrackerSettings, frames: ImageBatch, tmp_path: Path
) -> None:
    selector: CoordinatesPointSelector = CoordinatesPointSelector.from_coordinates([(10.0, 10.0)])
    expected: PointTracks = TrackerLoader.load_offline(checkpoint_settings).track(frames, {2: selector})
    export_directory: Path = tmp_path / "export"
    TrackerExporter.export(checkpoint_settings, export_directory)
    exported_models: ExportedTrackerModels = ExportedTrackerModels.read(export_directory)
    assert exported_models.runtime is RuntimeKind.ONNX and exported_models.configuration == {"score": 0.75}
    assert exported_models.source_weights == "drift.pth"
    onnx_settings: PointTrackerSettings = dataclasses.replace(
        checkpoint_settings,
        weights=WeightsSettings(name=str(export_directory)),
        execution=RuntimeSettings(runtime=RuntimeKind.ONNX),
    )
    actual: PointTracks = TrackerLoader.load_offline(onnx_settings).track(frames, {2: selector})
    np.testing.assert_allclose(actual.coordinates, expected.coordinates, atol=1e-6)
    np.testing.assert_allclose(actual.visibility_scores, 0.75)


def test_exported_models_of_an_earlier_export_is_read(tmp_path: Path) -> None:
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

    exported_models: ExportedTrackerModels = ExportedTrackerModels.read(tmp_path)

    assert exported_models == ExportedTrackerModels(
        backend=TrackerBackend.TAPNEXT,
        runtime=RuntimeKind.TRITON,
        graph_names={"step": "tapnextpp_step", "certainty": "tapnextpp_certainty"},
        configuration=json.loads(document)["configuration"],
        source_weights=None,
    )


def test_triton_export_names_models_after_the_checkpoint(
    checkpoint_settings: PointTrackerSettings, tmp_path: Path
) -> None:
    TrackerExporter.export(checkpoint_settings, tmp_path, OnnxExportSettings(runtime=RuntimeKind.TRITON))

    exported_models: ExportedTrackerModels = ExportedTrackerModels.read(tmp_path)

    assert exported_models.runtime is RuntimeKind.TRITON
    assert set(exported_models.graph_names.values()) == {f"drift_{role}" for role in exported_models.graph_names}
    for name in exported_models.graph_names.values():
        assert (tmp_path / "model_repository" / name / "1" / "model.onnx").is_file()


def test_export_of_an_export_is_rejected(checkpoint_settings: PointTrackerSettings, tmp_path: Path) -> None:
    onnx_settings: PointTrackerSettings = dataclasses.replace(
        checkpoint_settings, execution=RuntimeSettings(runtime=RuntimeKind.ONNX)
    )

    with pytest.raises(ValueError, match="export from a checkpoint"):
        TrackerExporter.export(onnx_settings, tmp_path / "export")


def test_export_of_other_runtime_is_rejected(checkpoint_settings: PointTrackerSettings, tmp_path: Path) -> None:
    export_directory: Path = tmp_path / "export"

    TrackerExporter.export(checkpoint_settings, export_directory)
    triton_settings: PointTrackerSettings = dataclasses.replace(
        checkpoint_settings,
        weights=WeightsSettings(name=str(export_directory)),
        execution=RuntimeSettings(runtime=RuntimeKind.TRITON),
    )
    with pytest.raises(ValueError, match="exported for runtime"):
        TrackerLoader.load_offline(triton_settings)


def test_export_of_another_backend_is_rejected(checkpoint_settings: PointTrackerSettings, tmp_path: Path) -> None:
    export_directory: Path = tmp_path / "export"
    TrackerExporter.export(checkpoint_settings, export_directory)
    other: PointTrackerSettings = dataclasses.replace(
        checkpoint_settings,
        backend=TrackerBackend.TAPIR,
        weights=WeightsSettings(name=str(export_directory)),
        execution=RuntimeSettings(runtime=RuntimeKind.ONNX),
    )

    with pytest.raises(ValueError, match="exported with backend cotracker3"):
        TrackerLoader.load_offline(other)


def test_unknown_parameters_are_rejected_before_the_checkpoint_is_looked_for() -> None:
    settings: PointTrackerSettings = PointTrackerSettings(
        backend=TrackerBackend.COTRACKER3, parameters={"model_size": None}, weights=WeightsSettings(name="missing.pth")
    )

    with pytest.raises(ValueError, match="model_size"):
        TrackerLoader.load_offline(settings)
    with pytest.raises(ValueError, match="model_size"):
        TrackerExporter.export(settings, Path("unused"))


def test_use_of_a_checkpoint_is_checked_against_its_declared_license(
    checkpoint_settings: PointTrackerSettings,
) -> None:
    downloader: ModelDownloader = ModelDownloader(use_policy=COMMERCIAL_USE)

    with pytest.raises(UseRestrictionError) as raised:
        TrackerLoader.load_offline(checkpoint_settings, downloader)
    assert raised.value.assessment.licenses == frozenset({UNDECLARED_LICENSE})
    declared: PointTrackerSettings = dataclasses.replace(
        checkpoint_settings, weights=dataclasses.replace(checkpoint_settings.weights, license=License.MIT)
    )
    assert TrackerLoader.load_offline(declared, downloader).license is License.MIT
    assert TrackerLoader.load_offline(checkpoint_settings).license == UNDECLARED_LICENSE


@pytest.mark.parametrize(
    ("source_weights", "restricting"),
    [("cotracker3-scaled-offline", "CC BY-NC 4.0"), (None, "Undeclared")],
)
def test_use_of_an_export_is_checked_for_the_checkpoint_it_was_made_from(
    checkpoint_settings: PointTrackerSettings, tmp_path: Path, source_weights: str | None, restricting: str
) -> None:
    export_directory: Path = tmp_path / "tapir-panning"  # not taken for the weights of that name
    TrackerExporter.export(checkpoint_settings, export_directory)
    exported_models_path: Path = export_directory / ExportedTrackerModels.FILE_NAME
    document: dict[str, object] = json.loads(exported_models_path.read_text(encoding="utf-8"))
    del document["source_weights"]  # as in exports made before it was recorded
    if source_weights is not None:
        document["source_weights"] = source_weights
    exported_models_path.write_text(json.dumps(document), encoding="utf-8")
    onnx_settings: PointTrackerSettings = dataclasses.replace(
        checkpoint_settings,
        weights=WeightsSettings(name=str(export_directory)),
        execution=RuntimeSettings(runtime=RuntimeKind.ONNX),
    )

    with pytest.raises(UseRestrictionError, match=restricting):
        TrackerLoader.load_offline(onnx_settings, ModelDownloader(use_policy=COMMERCIAL_USE))
    expected: LicenseExpression = (
        UNDECLARED_LICENSE if source_weights is None else TRACKER_WEIGHTS.get(source_weights).license
    )
    assert TrackerLoader.load_offline(onnx_settings).license == expected


def test_offline_checkpoint_is_rejected_for_online_tracking(checkpoint_settings: PointTrackerSettings) -> None:
    with pytest.raises(ValueError, match="offline checkpoint"):
        TrackerLoader.load_online(checkpoint_settings)


def test_offline_backend_is_rejected_for_online_tracking_before_the_checkpoint_is_looked_for(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(DriftLoader, "IS_ONLINE_SUPPORTED", False)
    settings: PointTrackerSettings = PointTrackerSettings(
        backend=TrackerBackend.TAPIR, weights=WeightsSettings(name="missing.pth")
    )

    with pytest.raises(ValueError, match="backend tapir cannot track online"):
        TrackerLoader.load_online(settings)


def test_visibility_threshold_of_the_settings_goes_before_that_of_the_model(
    checkpoint_settings: PointTrackerSettings,
) -> None:
    strict: PointTrackerSettings = dataclasses.replace(checkpoint_settings, visibility_threshold=0.9)

    assert TrackerLoader.load_offline(checkpoint_settings).visibility_threshold == 0.5
    assert TrackerLoader.load_offline(strict).visibility_threshold == 0.9
