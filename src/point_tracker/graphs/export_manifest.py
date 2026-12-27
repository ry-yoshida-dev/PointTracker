from dataclasses import dataclass, field
from typing import ClassVar

from inference_engine import ExportManifest

from ..backends import TrackerBackend


@dataclass(frozen=True, kw_only=True)
class TrackerExportManifest(ExportManifest):
    """
    What an export directory holds: the backend, the runtime and graph names, and the model configuration.

    Attributes
    ----------
    backend : TrackerBackend
        Backend whose graphs were exported.
    runtime : RuntimeKind
        Runtime the graphs were exported for.
    graph_names : dict[str, str]
        Recorded name (file or Triton model) of each graph, by role.
    configuration : dict[str, object]
        JSON fields of the backend's checkpoint configuration.
    source_weights : str | None
        Checkpoint the export was made from, whose licensing applies to it: its name in ``TRACKER_WEIGHTS``, or a name
        for messages when the catalog does not declare it; None for exports made before it was recorded.

    Raises
    ------
    ValueError
        If ``runtime`` is ``PYTORCH`` or a graph name is blank.
    """

    MANIFEST_FILE: ClassVar[str] = "point_tracker_export.json"
    EXPORT_KIND: ClassVar[str] = "point tracker"

    backend: TrackerBackend
    graph_names: dict[str, str]
    configuration: dict[str, object] = field(default_factory=dict[str, object])
    source_weights: str | None = None

    def recorded_graphs(self) -> dict[str, str]:
        """
        Name of every graph of the export.

        Returns
        -------
        dict[str, str]
            ``graph_names``.
        """
        return self.graph_names
