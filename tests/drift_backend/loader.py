from collections.abc import Mapping
from pathlib import Path

import torch
from inference_engine import GraphRuntime

from point_tracker import (
    StreamTrackingModel,
    VideoTrackingModel,
)
from point_tracker.backends.loader import BackendLoader
from point_tracker.graphs import GraphSpecification, LoadedGraphs

from .configuration import DriftConfiguration
from .module import DriftModule
from .video_model import GraphDriftModel


class DriftLoader(BackendLoader[None, DriftConfiguration]):
    CONFIGURATION: type[DriftConfiguration] = DriftConfiguration

    def read_checkpoint(self, checkpoint: Path) -> LoadedGraphs[DriftConfiguration]:
        graph: GraphSpecification = GraphSpecification(
            role="drift",
            module=DriftModule().eval(),
            example_inputs={"steps": torch.arange(4, dtype=torch.float32)},
            output_names=("offsets",),
            dynamic_axes={"steps": {0: "steps"}},
            is_batched=True,
        )
        return LoadedGraphs(configuration=DriftConfiguration(score=0.75), graphs=(graph,))

    def assemble(
        self, configuration: DriftConfiguration, graphs: Mapping[str, GraphRuntime]
    ) -> tuple[VideoTrackingModel, StreamTrackingModel | None]:
        return GraphDriftModel(graphs["drift"], configuration.score), None
