import dataclasses
from abc import ABC, abstractmethod
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

from inference_engine import (
    ExportManifestFile,
    GraphRuntime,
    OnnxExporter,
    RuntimeKind,
    TorchGraphRuntime,
    TorchRuntime,
)
from license_kit import UseAssessment
from model_downloader import DownloadedModel, ModelDownloader

from ..graphs import CheckpointFile, ExportTargets, GraphSpecification, LoadedGraphs, TrackerExportManifest
from ..image_size import ImageSize
from ..options import TrackerBackend, TrackingParameter
from ..settings import PointTrackerSettings
from ..weights import TRACKER_WEIGHTS

if TYPE_CHECKING:
    from _typeshed import DataclassInstance

    from ..tracker import PointTracker


class BackendLoader[ConfigurationT: "DataclassInstance"](ABC):
    """
    Builds the tracker of one backend on graphs run by any runtime, and exports those graphs.

    A backend gives its graphs as PyTorch modules with the configuration read from the checkpoint
    (``read_checkpoint``), reads that configuration back from an export (``read_configuration``) and assembles its
    tracking models on graph runtimes (``assemble``). Running the modules with PyTorch, exporting them to ONNX files or
    a Triton model repository and opening the exported graphs are the same for every backend. Settings overriding a
    parameter outside ``SUPPORTED_PARAMETERS`` are refused.
    """

    BACKEND: ClassVar[TrackerBackend]
    SUPPORTED_PARAMETERS: ClassVar[frozenset[TrackingParameter]]

    def load(self, settings: PointTrackerSettings, model_downloader: ModelDownloader) -> "PointTracker":
        """
        Build the tracker: on the checkpoint with ``PYTORCH``, on the graphs of an export directory otherwise.

        The intended use is checked first, for an export against the licensing of the checkpoint it was made from.

        Parameters
        ----------
        settings : PointTrackerSettings
            Settings of this backend.
        model_downloader : ModelDownloader
            Downloader with its Hub settings and the use policy checked before anything is downloaded.

        Returns
        -------
        PointTracker
            Loaded tracker.

        Raises
        ------
        ValueError
            If the settings or the export are of another backend, the export was made for another runtime, the
            settings override a parameter the backend does not support or ``weights_license`` is given for a
            checkpoint of the catalog.
        license_kit.UseRestrictionError
            If the licensing does not permit the intended use.
        """
        self._require_settings(settings)
        if settings.runtime is RuntimeKind.PYTORCH:
            checkpoint: DownloadedModel = CheckpointFile.resolve(
                settings.weights_path, model_downloader, settings.weights_license
            )
            loaded: LoadedGraphs[ConfigurationT] = self.read_checkpoint(settings, checkpoint.path)
            runtime: TorchRuntime = TorchRuntime(settings.device, settings.precision)
            torch_graphs: dict[str, GraphRuntime] = {
                graph.role: TorchGraphRuntime(graph.module, runtime, graph.input_names, graph.output_names)
                for graph in loaded.graphs
            }
            tracker: PointTracker = self.assemble(settings, loaded.configuration, torch_graphs)
            tracker.use_assessment = checkpoint.assessment
            return tracker
        directory: Path = Path(settings.weights_path)
        manifest: TrackerExportManifest = TrackerExportManifest.read(directory)
        if manifest.backend is not self.BACKEND or manifest.runtime is not settings.runtime:
            raise ValueError(
                f"{directory} holds a {manifest.backend} export for {manifest.runtime}, not {self.BACKEND} for "
                + f"{settings.runtime}."
            )
        source_weights: str = directory.name if manifest.source_weights is None else manifest.source_weights
        use_assessment: UseAssessment | None = model_downloader.assess(
            TRACKER_WEIGHTS, source_weights, licensing=settings.weights_license
        )
        exported_graphs: dict[str, GraphRuntime] = {
            role: settings.open_graph(directory, name) for role, name in manifest.graph_names.items()
        }
        exported_tracker: PointTracker = self.assemble(
            settings, self.read_configuration(manifest.configuration_file(directory)), exported_graphs
        )
        exported_tracker.use_assessment = use_assessment
        return exported_tracker

    def export(
        self,
        settings: PointTrackerSettings,
        directory: Path,
        targets: ExportTargets,
        model_downloader: ModelDownloader,
    ) -> None:
        """
        Export every graph of the checkpoint and record them in the manifest of ``directory``.

        Graphs are traced in float32 on the CPU, whatever ``device`` and ``precision`` say.

        Parameters
        ----------
        settings : PointTrackerSettings
            Settings of this backend with ``runtime`` ``PYTORCH``.
        directory : Path
            Export directory; created when missing.
        targets : ExportTargets
            Where the graphs go.
        model_downloader : ModelDownloader
            Downloader with its Hub settings and the use policy checked before anything is downloaded.

        Raises
        ------
        ValueError
            If the settings are of another backend, override a parameter the backend does not support, ``runtime``
            is not ``PYTORCH`` or ``weights_license`` is given for a checkpoint of the catalog.
        license_kit.UseRestrictionError
            If the licensing does not permit the intended use.
        """
        self._require_settings(settings)
        if settings.runtime is not RuntimeKind.PYTORCH:
            raise ValueError(f"exports are made from a checkpoint, with runtime pytorch. got {settings.runtime}")
        checkpoint: DownloadedModel = CheckpointFile.resolve(
            settings.weights_path, model_downloader, settings.weights_license
        )
        loaded: LoadedGraphs[ConfigurationT] = self.read_checkpoint(settings, checkpoint.path)
        exporter: OnnxExporter = OnnxExporter()
        graph_names: dict[str, str] = {}
        for graph in loaded.graphs:
            graph_names[graph.role] = self._export_graph(exporter, graph, targets)
        directory.mkdir(parents=True, exist_ok=True)
        TrackerExportManifest(
            backend=self.BACKEND,
            runtime=targets.runtime,
            graph_names=graph_names,
            source_weights=checkpoint.path.name if checkpoint.weights is None else checkpoint.weights.name,
            configuration=dataclasses.asdict(loaded.configuration),
        ).write(directory)

    @abstractmethod
    def read_checkpoint(self, settings: PointTrackerSettings, checkpoint: Path) -> LoadedGraphs[ConfigurationT]:
        """
        Load the checkpoint as the PyTorch modules of the graphs, in float32 on the CPU.

        Parameters
        ----------
        settings : PointTrackerSettings
            Settings of this backend; ``parameters`` may change the graphs (e.g. their iteration count).
        checkpoint : Path
            Local checkpoint file.

        Returns
        -------
        LoadedGraphs[ConfigurationT]
            Graphs and configuration of the model.
        """

    @abstractmethod
    def read_configuration(self, file: ExportManifestFile) -> ConfigurationT:
        """
        Read the configuration saved with an export.

        Parameters
        ----------
        file : ExportManifestFile
            The recorded configuration object.

        Returns
        -------
        ConfigurationT
            Configuration of the exported model.
        """

    @abstractmethod
    def assemble(
        self, settings: PointTrackerSettings, configuration: ConfigurationT, graphs: Mapping[str, GraphRuntime]
    ) -> "PointTracker":
        """
        Build the tracking models of the backend on graph runtimes.

        Parameters
        ----------
        settings : PointTrackerSettings
            Settings of this backend.
        configuration : ConfigurationT
            Configuration of the model.
        graphs : Mapping[str, GraphRuntime]
            Runtime of every graph, by role.

        Returns
        -------
        PointTracker
            Tracker on the graphs.
        """

    def _require_settings(self, settings: PointTrackerSettings) -> None:
        if settings.backend is not self.BACKEND:
            raise ValueError(f"{type(self).__name__} loads {self.BACKEND}. got {settings.backend}")
        unsupported: list[str] = sorted(settings.parameters.overridden() - self.SUPPORTED_PARAMETERS)
        if unsupported:
            raise ValueError(f"{self.BACKEND} does not support the parameters {unsupported}.")

    @staticmethod
    def _require_exported_iteration_count(settings: PointTrackerSettings, iteration_count: int) -> None:
        requested: int | None = settings.parameters.iteration_count
        if requested is not None and requested != iteration_count:
            raise ValueError(f"the graphs refine {iteration_count} times; export them again for {requested}.")

    @staticmethod
    def _require_exported_model_size(settings: PointTrackerSettings, model_size: ImageSize) -> None:
        requested: ImageSize | None = settings.parameters.model_size
        if requested is not None and requested != model_size:
            raise ValueError(
                f"the graphs take {model_size.width}x{model_size.height} frames; export them again for "
                + f"{requested.width}x{requested.height}."
            )

    @staticmethod
    def _export_graph(exporter: OnnxExporter, graph: GraphSpecification, targets: ExportTargets) -> str:
        target = targets.batched if graph.is_batched else targets.unbatched
        destination = target.destination(graph.role)
        exporter.export(graph.module, graph.example_inputs, graph.output_names, graph.dynamic_axes, destination.path)
        return destination.name
