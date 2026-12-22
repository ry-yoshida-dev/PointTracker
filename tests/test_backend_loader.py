import dataclasses
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest
import torch
from inference_engine import ExportManifestFile, GraphRuntime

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


@pytest.fixture
def checkpoint_settings(tmp_path: Path) -> PointTrackerSettings:
    checkpoint = tmp_path / "drift.pth"
    checkpoint.write_bytes(b"")
    return PointTrackerSettings(backend=TrackerBackend.COTRACKER3, weights_path=str(checkpoint))


def test_onnx_export_tracks_like_pytorch(
    checkpoint_settings: PointTrackerSettings, frames: VideoFrames, tmp_path: Path
) -> None:
    query = CoordinatesPointQuery.from_coordinates([(10.0, 10.0)])
    expected = DriftLoader().load(checkpoint_settings).track(frames, query, frame_index=2)
    export_directory = tmp_path / "export"
    DriftLoader().export(checkpoint_settings, export_directory, ExportTargets.onnx(export_directory))
    manifest = TrackerExportManifest.read(export_directory)
    assert manifest.runtime is RuntimeKind.ONNX and manifest.configuration == {"score": 0.75}
    onnx_settings = dataclasses.replace(
        checkpoint_settings, weights_path=str(export_directory), runtime=RuntimeKind.ONNX
    )
    actual = DriftLoader().load(onnx_settings).track(frames, query, frame_index=2)
    np.testing.assert_allclose(actual.coordinates, expected.coordinates, atol=1e-6)
    np.testing.assert_allclose(actual.visibility_scores, 0.75)


def test_export_of_other_runtime_is_rejected(checkpoint_settings: PointTrackerSettings, tmp_path: Path) -> None:
    export_directory = tmp_path / "export"

    DriftLoader().export(checkpoint_settings, export_directory, ExportTargets.onnx(export_directory))
    triton_settings = dataclasses.replace(
        checkpoint_settings, weights_path=str(export_directory), runtime=RuntimeKind.TRITON
    )
    with pytest.raises(ValueError, match="export for"):
        DriftLoader().load(triton_settings)


def test_loader_rejects_parameters_its_model_cannot_apply(checkpoint_settings: PointTrackerSettings) -> None:
    settings = dataclasses.replace(checkpoint_settings, parameters=TrackingParameters(iteration_count=2))

    with pytest.raises(ValueError, match="iteration_count"):
        DriftLoader().load(settings)
