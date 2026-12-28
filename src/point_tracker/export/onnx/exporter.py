import dataclasses
from pathlib import Path
from typing import TYPE_CHECKING

from inference_engine import OnnxExportSettings
from model_downloader import DownloadedModel, ModelDownloader

from ...settings import PointTrackerSettings
from ...weights import CheckpointResolver
from ..models import ExportedTrackerModels
from .source import TrackerOnnxSource

if TYPE_CHECKING:
    from ...backends.backend import AnyBackendLoader


class TrackerExporter:
    """
    Exports a checkpoint of any backend to ONNX, for ONNX Runtime or a Triton server.

    The settings then name the export directory as ``weights.name``, with ``execution.runtime`` ``ONNX`` or ``TRITON``.
    With ``TRITON``, a Triton server serves ``model_repository`` of the directory.
    """

    @staticmethod
    def export(
        settings: PointTrackerSettings,
        directory: Path,
        export_settings: OnnxExportSettings | None = None,
        *,
        model_downloader: ModelDownloader | None = None,
    ) -> ExportedTrackerModels:
        """
        Export the checkpoint of ``settings``, with ``parameters`` applied. Exporting needs the ``onnx`` extra.

        Parameters
        ----------
        settings : PointTrackerSettings
            Backend, parameters and checkpoint. Of ``execution`` only ``runtime`` counts: models are exported in float32
            from the CPU.
        directory : Path
            Directory to write; created when missing, and files of an earlier export are overwritten.
        export_settings : OnnxExportSettings | None
            Runtime, Triton models and operator set of the export; None writes files for ONNX Runtime. Triton models
            are named after ``weights.name``, a file without its folders and suffix, unless a prefix is given.
        model_downloader : ModelDownloader | None
            Downloader with its Hub settings and the use policy checked before anything is downloaded; None takes
            ``ModelDownloader()``, which checks no use.

        Returns
        -------
        ExportedTrackerModels
            Exported models, as recorded in ``directory``.

        Raises
        ------
        TypeError
            If a parameter has a value of another type.
        ValueError
            If ``settings.execution.runtime`` is not ``PYTORCH``, the backend has no such parameter or value,
            a license is given for weights of the catalog, or the Triton model names are not valid
            directory names.
        license_kit.UseRestrictionError
            If the licensing does not permit the intended use with a permission the use policy accepts.
        """
        settings.execution.check_exportable()
        backend_loader: AnyBackendLoader = settings.backend.loader(settings.parameters, settings.execution)
        checkpoint: DownloadedModel = CheckpointResolver.resolve(
            settings.weights, ModelDownloader() if model_downloader is None else model_downloader
        )
        configuration, models = backend_loader.read_checkpoint(checkpoint.path)
        source: TrackerOnnxSource = TrackerOnnxSource(
            backend=settings.backend,
            source_weights=checkpoint.path.name if checkpoint.weights is None else checkpoint.weights.name,
            configuration=dataclasses.asdict(configuration),
            checkpoint_models=models,
        )
        targets: OnnxExportSettings = OnnxExportSettings() if export_settings is None else export_settings
        # A Hub path is no file here, so its suffix would stay in the names of the Triton models.
        return targets.exporter(directory, Path(settings.weights.name).stem).export_checkpoint(source)
