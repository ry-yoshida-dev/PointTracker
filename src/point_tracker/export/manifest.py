from dataclasses import dataclass, field
from typing import ClassVar, override

from inference_engine import ExportManifest

from ..backends import TrackerBackend


@dataclass(frozen=True, kw_only=True)
class TrackerExportManifest(ExportManifest):
    """
    What an export directory holds: the backend, the runtime and names of its models, and their configuration.

    Attributes
    ----------
    backend : TrackerBackend
        Backend of the exported checkpoint.
    graph_names : dict[str, str]
        Recorded name (file or Triton model) of each model, by role; the key existing exports have it under.
    configuration : dict[str, object]
        Fields of the checkpoint configuration of the backend.
    source_weights : str | None
        Checkpoint the export was made from, whose licensing applies to it: its name in ``TRACKER_WEIGHTS``, or a name
        for messages when the catalog does not declare it; None for exports made before it was recorded.
    """

    MANIFEST_FILE: ClassVar[str] = "point_tracker_export.json"
    EXPORT_KIND: ClassVar[str] = "point tracker"

    backend: TrackerBackend
    graph_names: dict[str, str]
    configuration: dict[str, object] = field(default_factory=dict[str, object])
    source_weights: str | None = None

    @override
    def recorded_models(self) -> dict[str, str]:
        return self.graph_names
