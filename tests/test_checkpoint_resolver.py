import dataclasses
import re
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from file_downloader import CacheDirectory, DownloadError, FileDownloader, HuggingFaceSource
from license_kit import (
    UNDECLARED_LICENSE,
    IntendedUse,
    License,
    LicenseExpression,
    Permission,
    UseAssessment,
    UsePolicy,
    UseRestrictionError,
)
from model_downloader import (
    DownloadedModel,
    ModelDownloader,
    ModelWeights,
    UnsafePickleError,
    WeightFormat,
    WeightsSettings,
)

from point_tracker import TRACKER_WEIGHTS
from point_tracker.backends.dinov3_license import DINOV3_LICENSE
from point_tracker.backends.fair_noncommercial_license import FAIR_NONCOMMERCIAL_LICENSE
from point_tracker.loading import CheckpointResolver

from .code_on_load import CodeOnLoad
from .stub_hub import StubHub

CATALOG_NAME: str = "cotracker3-scaled-offline"
CATALOG_PATH: str = "facebook/cotracker3/scaled_offline.pth"
OTHER_PATH: str = "Someone/Trackers/folder/My Model.pth"
COMMIT_HASH: re.Pattern[str] = re.compile(r"[0-9a-f]{40}")


def use(*, is_commercial: bool) -> IntendedUse:
    return IntendedUse(
        is_commercial=is_commercial,
        is_research_only=not is_commercial,
        is_used_for_ai_training=False,
        is_modified=False,
        is_combined=True,
        is_redistributed=False,
        is_offered_over_network=False,
    )


COMMERCIAL: UsePolicy = UsePolicy(intended_use=use(is_commercial=True))


@pytest.fixture
def hub(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> StubHub:
    file: Path = tmp_path / "checkpoint.pth"
    torch.save({"weight": torch.zeros(2)}, file)
    stub: StubHub = StubHub(file)
    monkeypatch.setattr("huggingface_hub.hf_hub_download", stub.download)
    return stub


def downloader(tmp_path: Path, use_policy: UsePolicy | None = None) -> ModelDownloader:
    return ModelDownloader(
        use_policy=use_policy, file_downloader=FileDownloader(cache=CacheDirectory(tmp_path / "cache"))
    )


@pytest.mark.parametrize("name", [CATALOG_NAME, CATALOG_PATH])
def test_catalog_checkpoint_is_downloaded_as_declared(
    name: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    requested: list[ModelWeights] = []

    def download(self: ModelDownloader, weights: ModelWeights) -> DownloadedModel:
        requested.append(weights)
        return DownloadedModel(
            weights_path=tmp_path, additional_file_paths=(), directory=tmp_path, license=weights.license
        )

    monkeypatch.setattr(ModelDownloader, "download", download)
    CheckpointResolver.resolve(WeightsSettings(name=name), ModelDownloader())
    assert requested == [TRACKER_WEIGHTS.get(CATALOG_NAME)]


def test_catalog_checkpoint_of_other_content_is_refused(hub: StubHub, tmp_path: Path) -> None:
    with pytest.raises(DownloadError) as raised:
        CheckpointResolver.resolve(WeightsSettings(name=CATALOG_PATH), downloader(tmp_path))
    assert any("local copy" in note for note in raised.value.__notes__)
    assert {revision for *_, revision in hub.requests} == {"bf55ea50d4390e1820a267f131cd6587240fb2c5"}


def test_catalog_checkpoint_declares_its_own_license(hub: StubHub, tmp_path: Path) -> None:
    for settings in (
        WeightsSettings(name=CATALOG_PATH, license=License.MIT),
        WeightsSettings(name=CATALOG_PATH, revision="main"),
    ):
        with pytest.raises(ValueError):
            CheckpointResolver.resolve(settings, downloader(tmp_path))
    with pytest.raises(UseRestrictionError, match="CC BY-NC"):
        CheckpointResolver.resolve(WeightsSettings(name=CATALOG_PATH), downloader(tmp_path, COMMERCIAL))
    assert not hub.requests


def test_other_hub_file_keeps_loading_without_settings(hub: StubHub, tmp_path: Path) -> None:
    model: DownloadedModel = CheckpointResolver.resolve(WeightsSettings(name=OTHER_PATH), downloader(tmp_path))

    assert model.weights_path == hub.file and model.license == UNDECLARED_LICENSE
    assert set(hub.requests) == {("Someone/Trackers", "folder/My Model.pth", "main")}


def test_weights_are_named_without_a_download(hub: StubHub) -> None:
    names: dict[str, str] = {
        str(hub.file): "checkpoint.pth",
        CATALOG_NAME: CATALOG_NAME,
        CATALOG_PATH: CATALOG_NAME,
        OTHER_PATH: "someone-trackers-folder-my-model.pth",
    }
    for name, expected in names.items():
        assert CheckpointResolver.get_weights_name(WeightsSettings(name=name)) == expected
    assert not hub.requests


def test_other_hub_file_comes_from_the_revision(hub: StubHub, tmp_path: Path) -> None:
    CheckpointResolver.resolve(WeightsSettings(name=OTHER_PATH, revision="v2"), downloader(tmp_path))

    assert {revision for *_, revision in hub.requests} == {"v2"}


@pytest.mark.parametrize("name", [CATALOG_NAME, OTHER_PATH])
def test_option_of_transformers_checkpoints_is_refused(hub: StubHub, tmp_path: Path, name: str) -> None:
    with pytest.raises(ValueError, match="is_pickle_allowed"):
        CheckpointResolver.resolve(WeightsSettings(name=name, is_pickle_allowed=True), downloader(tmp_path))
    assert not hub.requests


def test_other_hub_file_is_checked_as_undeclared_or_by_its_license(hub: StubHub, tmp_path: Path) -> None:
    with pytest.raises(UseRestrictionError) as raised:
        CheckpointResolver.resolve(WeightsSettings(name=OTHER_PATH), downloader(tmp_path, COMMERCIAL))
    assert raised.value.assessment.licenses == frozenset({UNDECLARED_LICENSE})
    assert not hub.requests
    model: DownloadedModel = CheckpointResolver.resolve(
        WeightsSettings(name=OTHER_PATH, license=License.MIT), downloader(tmp_path, COMMERCIAL)
    )
    assert model.license is License.MIT


def test_other_hub_file_running_code_is_refused(hub: StubHub, tmp_path: Path) -> None:
    torch.save({"weight": CodeOnLoad()}, hub.file)

    with pytest.raises(UnsafePickleError, match="print") as raised:
        CheckpointResolver.resolve(WeightsSettings(name=OTHER_PATH), downloader(tmp_path))
    assert any("pickle_scanner" in note for note in raised.value.__notes__)


def test_local_file_is_used_as_is(hub: StubHub, tmp_path: Path) -> None:
    model: DownloadedModel = CheckpointResolver.resolve(WeightsSettings(name=str(hub.file)), downloader(tmp_path))

    assert model.weights_path == hub.file
    assert not hub.requests


def test_local_file_goes_before_the_hub(hub: StubHub, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    local: Path = tmp_path / CATALOG_PATH
    local.parent.mkdir(parents=True)
    local.write_bytes(b"")
    monkeypatch.chdir(tmp_path)

    model: DownloadedModel = CheckpointResolver.resolve(
        WeightsSettings(name=CATALOG_PATH, license=License.MIT), downloader(tmp_path)
    )
    assert model.weights_path.samefile(local)
    assert not hub.requests


@pytest.mark.parametrize("name", ["missing.pth", "owner/missing.pth", "/missing/folder/file.pth"])
def test_missing_file_is_rejected(name: str) -> None:
    with pytest.raises(FileNotFoundError, match="neither a local file"):
        CheckpointResolver.resolve(WeightsSettings(name=name), ModelDownloader())


@pytest.mark.parametrize("weights", TRACKER_WEIGHTS, ids=lambda weights: weights.name)
def test_catalog_weights_are_pinned_and_scanned(weights: ModelWeights) -> None:
    for file in weights.remote_files:
        (source,) = file.sources
        assert isinstance(source, HuggingFaceSource) and COMMIT_HASH.fullmatch(source.revision)
        assert file.sha256 is not None and file.size_bytes is not None
    is_safetensors: bool = weights.remote_files[0].filename.endswith(".safetensors")
    assert weights.weight_format is (WeightFormat.SAFETENSORS if is_safetensors else WeightFormat.PICKLE)
    assert UseAssessment.of(weights.license, use(is_commercial=False)).permission is Permission.ALLOWED


def test_commercial_use_follows_the_license_and_training_data() -> None:
    permissions: dict[str, Permission] = {
        weights.name: UseAssessment.of(weights.license, use(is_commercial=True)).permission
        for weights in TRACKER_WEIGHTS
    }
    assert {name for name, permission in permissions.items() if permission is Permission.ALLOWED} == {
        "tapir-panning",
        "alltracker-tiny-kubric",
    }
    assert {name for name, permission in permissions.items() if permission is Permission.PROHIBITED} == {
        "cotracker3-scaled-offline",
        "cotracker3-scaled-online",
        "cowtracker2",
        "vimo-fast",
    }


def test_use_of_track_on_is_assessed_with_the_license_of_its_backbone() -> None:
    assessment: UseAssessment = UseAssessment.of(TRACKER_WEIGHTS.get("track-on-r").license, use(is_commercial=True))

    assert DINOV3_LICENSE in assessment.licenses and License.MIT.definition in assessment.licenses


def test_cowtracker2_is_refused_outside_of_noncommercial_research() -> None:
    license: LicenseExpression = TRACKER_WEIGHTS.get("cowtracker2").license
    other_use: IntendedUse = dataclasses.replace(use(is_commercial=False), is_research_only=False)

    assert UseAssessment.of(license, use(is_commercial=False)).permission is Permission.ALLOWED
    assert UseAssessment.of(license, other_use).permission is Permission.PROHIBITED
    assert {FAIR_NONCOMMERCIAL_LICENSE, DINOV3_LICENSE} <= set(UseAssessment.of(license, other_use).licenses)


def test_importing_the_package_opens_no_connection() -> None:
    script: str = """
import socket

def refuse(*arguments: object) -> None:
    raise AssertionError("a connection was opened")

socket.socket.connect = refuse
import point_tracker
"""
    subprocess.run([sys.executable, "-c", script], check=True)
