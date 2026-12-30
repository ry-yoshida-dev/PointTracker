from collections.abc import Callable, Mapping

import torch
from inference_engine import ModelRuntime, OnnxModelSource
from model_downloader import DownloadedModel

from point_tracker import OfflineTrackingModel, OnlineTrackingModel
from point_tracker.backends.cotracker3.parameters import CoTracker3Parameters
from point_tracker.backends.loader import BackendLoader

from .configuration import DriftConfiguration
from .module import DriftModule
from .offline_model import DriftOfflineTrackingModel


class DriftLoader(BackendLoader[CoTracker3Parameters, DriftConfiguration]):
    """Stands in for the loader of CoTracker3, whose parameters it takes and ignores."""

    PARAMETERS: type[CoTracker3Parameters] = CoTracker3Parameters
    CONFIGURATION: type[DriftConfiguration] = DriftConfiguration

    def read_checkpoint(self, checkpoint: DownloadedModel) -> tuple[DriftConfiguration, dict[str, OnnxModelSource]]:
        model: OnnxModelSource = OnnxModelSource(
            module=DriftModule().eval(),
            example_inputs={"steps": torch.arange(4, dtype=torch.float32)},
            output_names=("offsets",),
            dynamic_axes={"steps": {0: "steps"}},
            is_batched=True,
        )
        return DriftConfiguration(score=0.75), {"drift": model}

    def assemble(
        self, configuration: DriftConfiguration, runtimes: Mapping[str, ModelRuntime]
    ) -> tuple[OfflineTrackingModel, Callable[[], OnlineTrackingModel] | None]:
        return DriftOfflineTrackingModel(runtimes["drift"], configuration.score), None
