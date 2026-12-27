from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import override

from inference_engine import OnnxCheckpointSource, OnnxModelSource, RuntimeKind

from ...backends import TrackerBackend
from ..manifest import TrackerExportManifest


@dataclass(frozen=True, kw_only=True, eq=False)
class TrackerOnnxSource(OnnxCheckpointSource[TrackerExportManifest]):
    """
    What is exported of a loaded checkpoint: every model it is split into, and what its manifest records.

    Attributes
    ----------
    backend : TrackerBackend
        Backend of the checkpoint.
    source_weights : str
        Name of the checkpoint, whose licensing bears on the export.
    configuration : dict[str, object]
        Fields of the checkpoint configuration of the backend.
    checkpoint_models : dict[str, OnnxModelSource]
        Every model by its role.
    """

    backend: TrackerBackend
    source_weights: str
    configuration: dict[str, object]
    checkpoint_models: dict[str, OnnxModelSource]

    @override
    def models(self) -> dict[str, OnnxModelSource]:
        return self.checkpoint_models

    @override
    def save_companions(self, directory: Path, runtime: RuntimeKind, model_names: Mapping[str, str]) -> None:
        """
        Save nothing: the manifest holds the configuration.

        Parameters
        ----------
        directory : Path
            Export directory.
        runtime : RuntimeKind
            Runtime the models were exported for.
        model_names : Mapping[str, str]
            Name to record of every model, by role.
        """

    @override
    def manifest(self, runtime: RuntimeKind, model_names: Mapping[str, str]) -> TrackerExportManifest:
        return TrackerExportManifest(
            runtime=runtime,
            backend=self.backend,
            graph_names=dict(model_names),
            configuration=self.configuration,
            source_weights=self.source_weights,
        )
