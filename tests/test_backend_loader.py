import dataclasses
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest
import torch
from inference_engine import ExportManifestFile, GraphRuntime
from license_kit import UNDECLARED_LICENSE, IntendedUse, License, UsePolicy, UseRestrictionError
from model_downloader import ModelDownloader

from point_tracker import (
    CoordinatesPointQuery,
    PointTracker,
    PointTrackerSettings,
    RuntimeKind,
    TrackerBackend,
    TrackEstimate,
    TrackingDirection,
    TrackingParameter,
    TrackingParameters,
    VideoFrames,
    VideoTrackingModel,
)
from point_tracker.backends.backend_loader import BackendLoader
from point_tracker.graphs import ExportTargets, GraphSpecification, LoadedGraphs, TrackerExportManifest
from point_tracker.queries import QueryPoints


@dataclass(frozen=True)
class DriftConfiguration:
    score: float


class DriftModule(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.velocity: torch.nn.Parameter = torch.nn.Parameter(torch.tensor([1.5, -0.5]))

    def forward(self, steps: torch.Tensor) -> torch.Tensor:
        return steps[:, None] * self.velocity[None, :]


class GraphDriftModel(VideoTrackingModel):
    def __init__(self, graph: GraphRuntime, score: float) -> None:
        self._graph: GraphRuntime = graph
        self._score: float = score

    @property
    def default_visibility_threshold(self) -> float:
        return 0.5

    def track(self, frames: VideoFrames, queries: QueryPoints, direction: TrackingDirection) -> TrackEstimate:
        steps = (np.arange(len(frames))[:, None] - queries.frame_indices[None, :]).astype(np.float32)
        offsets = self._graph.run({"steps": steps.reshape(-1)})["offsets"].reshape(*steps.shape, 2)
        return TrackEstimate(
            first_frame_index=0,
            coordinates=queries.coordinates[None] + offsets.astype(np.float64),
            visibility_scores=np.full(steps.shape, self._score),
        )


class DriftLoader(BackendLoader[DriftConfiguration]):
    BACKEND: ClassVar[TrackerBackend] = TrackerBackend.COTRACKER3
    SUPPORTED_PARAMETERS: ClassVar[frozenset[TrackingParameter]] = frozenset()

    def read_checkpoint(self, settings: PointTrackerSettings, checkpoint: Path) -> LoadedGraphs[DriftConfiguration]:
        graph = GraphSpecification(
            role="drift",
            module=DriftModule().eval(),
            example_inputs={"steps": torch.arange(4, dtype=torch.float32)},
            output_names=("offsets",),
            dynamic_axes={"steps": {0: "steps"}},
            is_batched=True,
        )
        return LoadedGraphs(configuration=DriftConfiguration(score=0.75), graphs=(graph,))

    def read_configuration(self, file: ExportManifestFile) -> DriftConfiguration:
        return DriftConfiguration(score=file.number("score"))

    def assemble(
        self, settings: PointTrackerSettings, configuration: DriftConfiguration, graphs: Mapping[str, GraphRuntime]
    ) -> PointTracker:
        return PointTracker(settings, GraphDriftModel(graphs["drift"], configuration.score), None)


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
    checkpoint = tmp_path / "drift.pth"
    checkpoint.write_bytes(b"")
    return PointTrackerSettings(backend=TrackerBackend.COTRACKER3, weights_path=str(checkpoint))


def test_onnx_export_tracks_like_pytorch(
    checkpoint_settings: PointTrackerSettings, frames: VideoFrames, tmp_path: Path
) -> None:
    query = CoordinatesPointQuery.from_coordinates([(10.0, 10.0)])
    expected = DriftLoader().load(checkpoint_settings, ModelDownloader()).track(frames, query, frame_index=2)
    export_directory = tmp_path / "export"
    DriftLoader().export(checkpoint_settings, export_directory, ExportTargets.onnx(export_directory), ModelDownloader())
    manifest = TrackerExportManifest.read(export_directory)
    assert manifest.runtime is RuntimeKind.ONNX and manifest.configuration == {"score": 0.75}
    assert manifest.source_weights == "drift.pth"
    onnx_settings = dataclasses.replace(
        checkpoint_settings, weights_path=str(export_directory), runtime=RuntimeKind.ONNX
    )
    actual = DriftLoader().load(onnx_settings, ModelDownloader()).track(frames, query, frame_index=2)
    np.testing.assert_allclose(actual.coordinates, expected.coordinates, atol=1e-6)
    np.testing.assert_allclose(actual.visibility_scores, 0.75)


def test_export_of_other_runtime_is_rejected(checkpoint_settings: PointTrackerSettings, tmp_path: Path) -> None:
    export_directory = tmp_path / "export"

    DriftLoader().export(checkpoint_settings, export_directory, ExportTargets.onnx(export_directory), ModelDownloader())
    triton_settings = dataclasses.replace(
        checkpoint_settings, weights_path=str(export_directory), runtime=RuntimeKind.TRITON
    )
    with pytest.raises(ValueError, match="export for"):
        DriftLoader().load(triton_settings, ModelDownloader())


def test_loader_rejects_parameters_its_model_cannot_apply(checkpoint_settings: PointTrackerSettings) -> None:
    settings = dataclasses.replace(checkpoint_settings, parameters=TrackingParameters(iteration_count=2))

    with pytest.raises(ValueError, match="iteration_count"):
        DriftLoader().load(settings, ModelDownloader())


def test_use_of_a_checkpoint_is_checked_against_its_declared_license(
    checkpoint_settings: PointTrackerSettings,
) -> None:
    downloader = ModelDownloader(use_policy=COMMERCIAL_USE)

    with pytest.raises(UseRestrictionError) as raised:
        DriftLoader().load(checkpoint_settings, downloader)
    assert raised.value.assessment.licenses == frozenset({UNDECLARED_LICENSE})
    declared = dataclasses.replace(checkpoint_settings, weights_license=License.MIT)
    tracker = DriftLoader().load(declared, downloader)
    assert tracker.use_assessment is not None
    assert DriftLoader().load(checkpoint_settings, ModelDownloader()).use_assessment is None


@pytest.mark.parametrize(
    ("source_weights", "restricting"), [("cotracker3-scaled-offline", "CC BY-NC 4.0"), (None, "Undeclared")]
)
def test_use_of_an_export_is_checked_for_the_checkpoint_it_was_made_from(
    checkpoint_settings: PointTrackerSettings, tmp_path: Path, source_weights: str | None, restricting: str
) -> None:
    export_directory = tmp_path / "export"
    DriftLoader().export(checkpoint_settings, export_directory, ExportTargets.onnx(export_directory), ModelDownloader())
    manifest_path = export_directory / TrackerExportManifest.FILE_NAME
    document: dict[str, object] = json.loads(manifest_path.read_text(encoding="utf-8"))
    del document["source_weights"]  # as in exports made before it was recorded
    if source_weights is not None:
        document["source_weights"] = source_weights
    manifest_path.write_text(json.dumps(document), encoding="utf-8")
    onnx_settings = dataclasses.replace(
        checkpoint_settings, weights_path=str(export_directory), runtime=RuntimeKind.ONNX
    )

    with pytest.raises(UseRestrictionError, match=restricting):
        DriftLoader().load(onnx_settings, ModelDownloader(use_policy=COMMERCIAL_USE))
    assert DriftLoader().load(onnx_settings, ModelDownloader()).use_assessment is None
