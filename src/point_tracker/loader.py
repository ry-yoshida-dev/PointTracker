from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

from inference_engine import JsonObject, RuntimeKind
from license_kit import LicenseExpression
from model_downloader import DownloadedModel, ModelDownloader

from .backends.weights import TRACKER_WEIGHTS
from .export import ExportedTrackerModels
from .loading import CheckpointResolver
from .settings import PointTrackerSettings
from .tracker import PointTracker

if TYPE_CHECKING:
    from .backends.backend import AnyBackendLoader


class TrackerLoader:
    """
    Loads the tracker of its settings: a checkpoint run by PyTorch, or an export run by ONNX Runtime or Triton.
    """

    @staticmethod
    def load(settings: PointTrackerSettings, model_downloader: ModelDownloader | None = None) -> PointTracker:
        """
        Load a tracker.

        The parameters are checked first, then the intended use, both before anything is downloaded: the use against the
        licensing ``TRACKER_WEIGHTS`` declares for the checkpoint, or else ``weights.license`` or
        ``license_kit.UNDECLARED_LICENSE``; for an export, against that of the checkpoint it was made from. Downloaded
        pickles are scanned before they are loaded.

        Parameters
        ----------
        settings : PointTrackerSettings
            Backend, parameters, checkpoint and how the tracker runs.
        model_downloader : ModelDownloader | None
            Downloader with its Hub settings (token source, cache directory, offline mode) and use policy; None takes
            ``ModelDownloader()``, which checks no use.

        Returns
        -------
        PointTracker
            Loaded tracker, with the license of its weights.

        Raises
        ------
        TypeError
            If a parameter has a value of another type.
        ValueError
            If the backend has no such parameter or takes no such value for it, an export was made with another backend,
            runtime or parameters, or ``weights`` declare what is fixed for weights of the catalog.
        ModuleNotFoundError
            If the extra of the backend is not installed.
        FileNotFoundError
            If ``weights.name`` is no checkpoint, or not an export directory.
        license_kit.UseRestrictionError
            If the licensing does not permit the intended use with a permission the use policy accepts.
        file_downloader.DownloadError
            If the checkpoint cannot be downloaded or does not match its digest.
        model_downloader.UnsafePickleError
            If the downloaded checkpoint imports names outside the allowlist of the downloader's pickle scan.
        """
        downloader: ModelDownloader = ModelDownloader() if model_downloader is None else model_downloader
        backend_loader: AnyBackendLoader = settings.backend.loader(settings.parameters, settings.execution)
        match settings.execution.runtime:
            case RuntimeKind.PYTORCH:
                checkpoint: DownloadedModel = CheckpointResolver.resolve(settings.weights, downloader)
                video_model, open_stream = backend_loader.load_checkpoint(checkpoint.path)
                return PointTracker(settings, video_model, checkpoint.license, open_stream)
            case RuntimeKind.ONNX | RuntimeKind.TRITON:
                directory: Path = Path(settings.weights.name)
                exported_models: ExportedTrackerModels = ExportedTrackerModels.read(directory)
                exported_models.check_runtime(settings.execution.runtime, directory)
                if exported_models.backend is not settings.backend:
                    raise ValueError(
                        f"{directory} was exported with backend {exported_models.backend}, not {settings.backend}."
                    )
                # The path of an export made before its checkpoint was recorded is no name of the catalog.
                source: str = (
                    str(directory.absolute())
                    if exported_models.source_weights is None
                    else exported_models.source_weights
                )
                license: LicenseExpression = downloader.check_use(
                    TRACKER_WEIGHTS, replace(settings.weights, name=source)
                )
                video_model, open_stream = backend_loader.load_export(
                    directory,
                    exported_models.graph_names,
                    JsonObject(path=directory / exported_models.FILE_NAME, values=exported_models.configuration),
                )
                return PointTracker(settings, video_model, license, open_stream)
