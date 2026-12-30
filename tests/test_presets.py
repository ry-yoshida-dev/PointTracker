import dataclasses
from pathlib import Path
from typing import cast

import pytest
import yaml
from dataclass_initializer import DataclassInitializer
from inference_engine import Precision, RuntimeKind, RuntimeSettings
from model_downloader import WeightsSettings

import point_tracker
from point_tracker import (
    TRACKER_WEIGHTS,
    PointTrackerSettings,
    TrackerBackend,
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
        assert set(section) == {field.name for field in dataclasses.fields(PointTrackerSettings)}
        # The authors of CoWTracker2 run it in bfloat16 and decode 8 frames at a time.
        is_cowtracker2: bool = path.parent.name == TrackerBackend.COWTRACKER2
        execution: RuntimeSettings = (
            RuntimeSettings(precision=Precision.BFLOAT16, batch_size=8) if is_cowtracker2 else RuntimeSettings()
        )
        assert section["execution"] == dataclasses.asdict(execution)
        defaults: dict[str, object] = dataclasses.asdict(TrackerBackend(path.parent.name).loader.PARAMETERS())
        if path.stem.endswith("_512"):
            defaults["model_size"] = {"width": 512, "height": 512}
        assert section["parameters"] == defaults
        weights: dict[str, object] = to_section(section["weights"])
        assert weights == dataclasses.asdict(WeightsSettings(name=str(weights["name"])))


def test_every_backend_has_presets() -> None:
    assert {path.parent.name for path in PRESET_PATHS} == {backend.value for backend in TrackerBackend}


@pytest.mark.parametrize("path", PRESET_PATHS, ids=lambda path: f"{path.parent.name}/{path.stem}")
def test_preset_builds_settings_of_its_folder(path: Path) -> None:
    settings: PointTrackerSettings = build_settings(path)

    assert settings.backend.value == path.parent.name
    assert settings.execution.runtime is RuntimeKind.PYTORCH
    settings.backend.loader(settings.parameters, settings.execution)


def test_catalog_declares_exactly_the_checkpoints_the_presets_name() -> None:
    assert {build_settings(path).weights for path in PRESET_PATHS} == {
        WeightsSettings(name=name) for name in TRACKER_WEIGHTS.names
    }
