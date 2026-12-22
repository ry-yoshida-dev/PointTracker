import dataclasses
from pathlib import Path
from typing import cast

import pytest
import yaml

import point_tracker
from point_tracker import (
    Device,
    ImageSize,
    OnnxExecutionProvider,
    PointTrackerSettings,
    Precision,
    RuntimeKind,
    TrackerBackend,
    TrackingParameters,
    TritonProtocol,
)

PRESET_DIRECTORY: Path = Path(point_tracker.__file__).parent / "config"
PRESET_PATHS: list[Path] = sorted(PRESET_DIRECTORY.glob("*/*.yaml"))
SECTION: str = "point_tracker"


def to_section(value: object) -> dict[str, object]:
    assert isinstance(value, dict)
    entries: dict[object, object] = cast(dict[object, object], value)
    return {str(key): item for key, item in entries.items()}


def text(value: object) -> str:
    assert isinstance(value, str)
    return value


def integer(value: object) -> int:
    assert isinstance(value, int)
    return value


def image_size(value: object) -> ImageSize:
    section: dict[str, object] = to_section(value)
    assert set(section) == {field.name for field in dataclasses.fields(ImageSize)}
    return ImageSize(width=integer(section["width"]), height=integer(section["height"]))


def optional_number[NumberT: (int, float)](value: object, kind: type[NumberT]) -> NumberT | None:
    assert value is None or isinstance(value, kind)
    return value


def build_settings(path: Path) -> PointTrackerSettings:
    section: dict[str, object] = to_section(to_section(yaml.safe_load(path.read_text(encoding="utf-8")))[SECTION])
    parameters: dict[str, object] = to_section(section["parameters"])
    providers: object = section["onnx_providers"]
    assert isinstance(providers, list)
    provider_values: list[object] = cast(list[object], providers)
    frame_batch_size: int = integer(section["frame_batch_size"])
    model_size: object = parameters["model_size"]
    is_certainty_weighted: object = parameters["is_certainty_weighted"]
    assert isinstance(is_certainty_weighted, bool)
    return PointTrackerSettings(
        backend=TrackerBackend(text(section["backend"])),
        weights_path=text(section["weights_path"]),
        visibility_threshold=optional_number(section["visibility_threshold"], float),
        frame_batch_size=frame_batch_size,
        point_batch_size=integer(section["point_batch_size"]),
        device=Device(text(section["device"])),
        precision=Precision(text(section["precision"])),
        runtime=RuntimeKind(text(section["runtime"])),
        onnx_providers=tuple(OnnxExecutionProvider(text(value)) for value in provider_values),
        triton_url=text(section["triton_url"]),
        triton_protocol=TritonProtocol(text(section["triton_protocol"])),
        parameters=TrackingParameters(
            iteration_count=optional_number(parameters["iteration_count"], int),
            support_grid_size=optional_number(parameters["support_grid_size"], int),
            model_size=None if model_size is None else image_size(model_size),
            is_certainty_weighted=is_certainty_weighted,
        ),
    )


def test_preset_sets_every_field() -> None:
    for path in PRESET_PATHS:
        section: dict[str, object] = to_section(to_section(yaml.safe_load(path.read_text(encoding="utf-8")))[SECTION])
        assert set(section) == {field.name for field in dataclasses.fields(PointTrackerSettings)}
        assert set(to_section(section["parameters"])) == {
            field.name for field in dataclasses.fields(TrackingParameters)
        }


def test_every_backend_has_presets() -> None:
    assert {path.parent.name for path in PRESET_PATHS} == {backend.value for backend in TrackerBackend}


@pytest.mark.parametrize("path", PRESET_PATHS, ids=lambda path: f"{path.parent.name}/{path.stem}")
def test_preset_builds_settings_of_its_folder(path: Path) -> None:
    settings: PointTrackerSettings = build_settings(path)

    assert settings.backend.value == path.parent.name
    assert settings.runtime is RuntimeKind.PYTORCH
