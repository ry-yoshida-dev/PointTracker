import dataclasses
from pathlib import Path
from typing import cast

import pytest
import yaml
from dataclass_initializer import DataclassInitializer
from file_downloader import HuggingFaceSource, Source

import point_tracker
from point_tracker import (
    TRACKER_WEIGHTS,
    OnnxRuntimeOptions,
    PointTrackerSettings,
    RuntimeKind,
    TrackerBackend,
    TrackerCheckpoint,
)

PRESET_DIRECTORY: Path = Path(point_tracker.__file__).parent / "config"
PRESET_PATHS: list[Path] = sorted(PRESET_DIRECTORY.glob("*/*.yaml"))
SECTION: str = "point_tracker"


def to_section(value: object) -> dict[str, object]:
    assert isinstance(value, dict)
    entries: dict[object, object] = cast(dict[object, object], value)
    return {str(key): item for key, item in entries.items()}


def preset_section(path: Path) -> dict[str, object]:
    return to_section(to_section(yaml.safe_load(path.read_text(encoding="utf-8")))[SECTION])


def build_settings(path: Path) -> PointTrackerSettings:
    return DataclassInitializer.build(PointTrackerSettings, preset_section(path))


def test_preset_sets_every_field_at_its_default() -> None:
    for path in PRESET_PATHS:
        section: dict[str, object] = preset_section(path)
        # Every option is written out, so Hydra overrides of any of them need no "+".
        assert set(section) == {field.name for field in dataclasses.fields(PointTrackerSettings) if field.init}
        assert section["onnx_runtime"] == dataclasses.asdict(OnnxRuntimeOptions())
        defaults: dict[str, object] = dataclasses.asdict(TrackerBackend(path.parent.name).parameters_type())
        if path.stem.endswith("_512"):
            defaults["model_size"] = {"width": 512, "height": 512}
        assert section["parameters"] == defaults


def test_every_backend_has_presets() -> None:
    assert {path.parent.name for path in PRESET_PATHS} == {backend.value for backend in TrackerBackend}


@pytest.mark.parametrize("path", PRESET_PATHS, ids=lambda path: f"{path.parent.name}/{path.stem}")
def test_preset_builds_settings_of_its_folder(path: Path) -> None:
    settings: PointTrackerSettings = build_settings(path)

    assert settings.backend.value == path.parent.name
    assert settings.runtime is RuntimeKind.PYTORCH


def test_catalog_declares_exactly_the_checkpoints_the_presets_name() -> None:
    sources: list[Source] = [source for weights in TRACKER_WEIGHTS for source in weights.file.sources]
    hub_paths: list[str] = [f"{s.repository_id}/{s.filename}" for s in sources if isinstance(s, HuggingFaceSource)]

    assert len(hub_paths) == len(set(hub_paths)) == len(TRACKER_WEIGHTS)
    assert set(hub_paths) == {build_settings(path).weights_path for path in PRESET_PATHS}


def test_catalog_declares_every_checkpoint_name() -> None:
    assert {weights.name for weights in TRACKER_WEIGHTS} == {checkpoint.value for checkpoint in TrackerCheckpoint}
