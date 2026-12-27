import dataclasses
from abc import ABC, abstractmethod
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING

from image_size import ImageSize
from inference_engine import (
    ExportManifestFile,
    GraphExporter,
    GraphExportSettings,
    GraphRuntime,
    RuntimeKind,
    TorchGraphRuntime,
    TorchRuntime,
)
from license_kit import UseAssessment
from model_downloader import DownloadedModel, ModelDownloader

from ..graphs import LoadedGraphs, TrackerExportManifest
from ..settings import PointTrackerSettings
from ..tracker import PointTracker
from ..weights import TRACKER_WEIGHTS, CheckpointFile
from .stream_model import StreamTrackingModel
from .video_model import VideoTrackingModel

if TYPE_CHECKING:
    from _typeshed import DataclassInstance


class BackendLoader[ParametersT, ConfigurationT: "DataclassInstance"](ABC):
    """
    Builds the tracker of one backend on graphs run by any runtime, and exports those graphs.

    A backend gives its graphs as PyTorch modules with the configuration read from the checkpoint
    (``read_checkpoint``) and assembles its tracking models on graph runtimes (``assemble``). Running the modules with
    PyTorch, exporting them to ONNX files or a Triton model repository and opening the exported graphs, with their
    configuration read back as a ``CONFIGURATION``, are the same for every backend.
    """

    CONFIGURATION: type[ConfigurationT]

    def __init__(self, parameters: ParametersT) -> None:
        """
        Load with the parameters of the backend.

        Parameters
        ----------
        parameters : ParametersT
            Parameter dataclass of the backend.
        """
        self._parameters: ParametersT = parameters

    def load(self, settings: PointTrackerSettings, model_downloader: ModelDownloader) -> PointTracker:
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
            If the export is of another backend, was made for another runtime or with other parameters, or
            ``weights_license`` is given for a checkpoint of the catalog.
        license_kit.UseRestrictionError
            If the licensing does not permit the intended use.
        """
        if settings.runtime is RuntimeKind.PYTORCH:
            checkpoint: DownloadedModel = CheckpointFile.resolve(
                settings.weights_path, model_downloader, settings.weights_license
            )
            loaded: LoadedGraphs[ConfigurationT] = self.read_checkpoint(checkpoint.path)
            runtime: TorchRuntime = TorchRuntime(settings.device, settings.precision)
            torch_graphs: dict[str, GraphRuntime] = {
                graph.role: TorchGraphRuntime(graph.module, runtime, graph.input_names, graph.output_names)
                for graph in loaded.graphs
            }
            return self._tracker(settings, loaded.configuration, torch_graphs, checkpoint.assessment)
        directory: Path = Path(settings.weights_path)
        manifest: TrackerExportManifest = TrackerExportManifest.read(directory)
        if manifest.backend is not settings.backend or manifest.runtime is not settings.runtime:
            raise ValueError(
                f"{directory} holds a {manifest.backend} export for {manifest.runtime}, not {settings.backend} for "
                + f"{settings.runtime}."
            )
        source_weights: str = directory.name if manifest.source_weights is None else manifest.source_weights
        use_assessment: UseAssessment | None = model_downloader.assess(
            TRACKER_WEIGHTS, source_weights, licensing=settings.weights_license
        )
        exported_graphs: dict[str, GraphRuntime] = {
            role: settings.open_graph(directory, name) for role, name in manifest.graph_names.items()
        }
        configuration: ConfigurationT = ExportManifestFile(
            path=directory / manifest.MANIFEST_FILE, values=manifest.configuration
        ).build(self.CONFIGURATION)
        return self._tracker(settings, configuration, exported_graphs, use_assessment)

    def export(
        self,
        settings: PointTrackerSettings,
        directory: Path,
        export_settings: GraphExportSettings,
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
        export_settings : GraphExportSettings
            Runtime to export for, and how.
        model_downloader : ModelDownloader
            Downloader with its Hub settings and the use policy checked before anything is downloaded.

        Raises
        ------
        ValueError
            If ``runtime`` is not ``PYTORCH`` or ``weights_license`` is given for a checkpoint of the catalog.
        license_kit.UseRestrictionError
            If the licensing does not permit the intended use.
        """
        settings.check_exportable()
        checkpoint: DownloadedModel = CheckpointFile.resolve(
            settings.weights_path, model_downloader, settings.weights_license
        )
        loaded: LoadedGraphs[ConfigurationT] = self.read_checkpoint(checkpoint.path)
        # Triton models are named after the stem, without the suffix the file name has.
        exporter: GraphExporter = export_settings.exporter(directory, Path(settings.weights_path).stem)
        graph_names: dict[str, str] = {
            graph.role: exporter.export(
                graph.role,
                graph.module,
                graph.example_inputs,
                graph.output_names,
                graph.dynamic_axes,
                is_batched=graph.is_batched,
            )
            for graph in loaded.graphs
        }
        TrackerExportManifest(
            backend=settings.backend,
            runtime=exporter.runtime,
            graph_names=graph_names,
            source_weights=checkpoint.path.name if checkpoint.weights is None else checkpoint.weights.name,
            configuration=dataclasses.asdict(loaded.configuration),
        ).write(directory)

    @abstractmethod
    def read_checkpoint(self, checkpoint: Path) -> LoadedGraphs[ConfigurationT]:
        """
        Load the checkpoint as the PyTorch modules of the graphs, in float32 on the CPU.

        The parameters may change the graphs, e.g. their iteration count.

        Parameters
        ----------
        checkpoint : Path
            Local checkpoint file.

        Returns
        -------
        LoadedGraphs[ConfigurationT]
            Graphs and configuration of the model.
        """

    @abstractmethod
    def assemble(
        self, configuration: ConfigurationT, graphs: Mapping[str, GraphRuntime]
    ) -> tuple[VideoTrackingModel, StreamTrackingModel | None]:
        """
        Build the tracking models of the backend on graph runtimes.

        Parameters
        ----------
        configuration : ConfigurationT
            Configuration of the model.
        graphs : Mapping[str, GraphRuntime]
            Runtime of every graph, by role.

        Returns
        -------
        tuple[VideoTrackingModel, StreamTrackingModel | None]
            Model tracking whole videos, and the model tracking streams or None when the checkpoint cannot stream.

        Raises
        ------
        ValueError
            If the parameters ask for what exported graphs do not have.
        """

    def _tracker(
        self,
        settings: PointTrackerSettings,
        configuration: ConfigurationT,
        graphs: Mapping[str, GraphRuntime],
        use_assessment: UseAssessment | None,
    ) -> PointTracker:
        video_model, stream_model = self.assemble(configuration, graphs)
        tracker: PointTracker = PointTracker(settings, video_model, stream_model)
        tracker.use_assessment = use_assessment
        return tracker

    @staticmethod
    def _require_exported_iteration_count(requested: int | None, exported: int) -> None:
        if requested is not None and requested != exported:
            raise ValueError(f"the graphs refine {exported} times; export them again for {requested}.")

    @staticmethod
    def _require_exported_model_size(requested: ImageSize | None, exported: ImageSize) -> None:
        if requested is not None and requested != exported:
            raise ValueError(
                f"the graphs take {exported.width}x{exported.height} frames; export them again for "
                + f"{requested.width}x{requested.height}."
            )
