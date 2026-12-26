from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar, cast

from inference_engine import ExportManifestFile, RuntimeKind

from ..options import TrackerBackend


@dataclass(frozen=True)
class TrackerExportManifest:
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
        JSON fields of the backend's model configuration.
    source_weights : str | None
        Checkpoint the export was made from, whose licensing applies to it: its name in ``TRACKER_WEIGHTS``, or a name
        for messages when the catalog does not declare it; None for exports made before it was recorded.

    Raises
    ------
    ValueError
        If ``runtime`` is ``PYTORCH`` or a graph name is blank.
    """

    FILE_NAME: ClassVar[str] = "point_tracker_export.json"
    EXPORT_KIND: ClassVar[str] = "point tracker"

    backend: TrackerBackend
    runtime: RuntimeKind
    graph_names: dict[str, str]
    configuration: dict[str, object] = field(default_factory=dict[str, object])
    source_weights: str | None = None

    def __post_init__(self) -> None:
        ExportManifestFile.require_graphs(self.runtime, self.graph_names)

    def write(self, directory: Path) -> None:
        """
        Save the manifest into an export directory.

        Parameters
        ----------
        directory : Path
            Existing export directory.
        """
        ExportManifestFile.write(directory, self.FILE_NAME, self)

    @classmethod
    def read(cls, directory: Path) -> "TrackerExportManifest":
        """
        Read the manifest of an export directory.

        Parameters
        ----------
        directory : Path
            Export directory.

        Returns
        -------
        TrackerExportManifest
            Recorded manifest.

        Raises
        ------
        FileNotFoundError
            If the directory has no manifest.
        TypeError
            If a recorded value has the wrong type.
        """
        file: ExportManifestFile = ExportManifestFile.read(directory, cls.FILE_NAME, cls.EXPORT_KIND)
        return cls(
            backend=file.enum("backend", TrackerBackend),
            runtime=file.enum("runtime", RuntimeKind),
            graph_names=cls._string_mapping(file, "graph_names"),
            configuration=cls._object(file, "configuration"),
            source_weights=file.string("source_weights") if file.has("source_weights") else None,
        )

    def configuration_file(self, directory: Path) -> ExportManifestFile:
        """
        Give typed access to the recorded configuration.

        Parameters
        ----------
        directory : Path
            Export directory, for error messages.

        Returns
        -------
        ExportManifestFile
            The configuration object read with the typed accessors of a manifest.
        """
        return ExportManifestFile(path=directory / self.FILE_NAME, values=self.configuration)

    @staticmethod
    def _object(file: ExportManifestFile, key: str) -> dict[str, object]:
        value: object = file.values.get(key)
        if not isinstance(value, dict):
            raise TypeError(f"{file.path}: {key} must be a JSON object.")
        return dict(cast(Mapping[str, object], value))

    @classmethod
    def _string_mapping(cls, file: ExportManifestFile, key: str) -> dict[str, str]:
        values: dict[str, object] = cls._object(file, key)
        names: dict[str, str] = {name: value for name, value in values.items() if isinstance(value, str)}
        if len(names) != len(values):
            raise TypeError(f"{file.path}: every value of {key} must be a string.")
        return names
