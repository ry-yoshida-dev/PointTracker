from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

from inference_engine import JsonObject, RuntimeKind
from license_kit import LicenseExpression
from model_downloader import DownloadedModel, ModelDownloader

from .backends import OfflineTrackingModel, OnlineTrackingModel
from .backends.weights import TRACKER_WEIGHTS
from .export import ExportedTrackerModels
from .loading import CheckpointResolver
from .offline_tracker import OfflinePointTracker
from .online_tracker import OnlinePointTracker
from .settings import PointTrackerSettings

if TYPE_CHECKING:
    from .backends.backend import AnyBackendLoader


class TrackerLoader:
    """
    Loads the offline or online tracker of its settings.

    The settings name a checkpoint, run by PyTorch, or an export, run by ONNX Runtime or Triton.
    """

    @classmethod
    def load_offline(
        cls, settings: PointTrackerSettings, model_downloader: ModelDownloader | None = None
    ) -> OfflinePointTracker:
        """
        Load a tracker of whole videos, which every checkpoint can track.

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
        OfflinePointTracker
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
        backend_loader: AnyBackendLoader = settings.backend.loader(settings.parameters, settings.execution)
        offline_model, _, license = cls._load(backend_loader, settings, model_downloader)
        return OfflinePointTracker(offline_model, license, cls._visibility_threshold(settings, offline_model))

    @classmethod
    def load_online(
        cls, settings: PointTrackerSettings, model_downloader: ModelDownloader | None = None
    ) -> OnlinePointTracker:
        """
        Load a tracker of frames that arrive one by one.

        It is loaded as ``load_offline`` does. A backend that cannot track online is rejected before anything is
        downloaded, an offline checkpoint of another backend (CoTracker3) once it is loaded.

        Parameters
        ----------
        settings : PointTrackerSettings
            Backend, parameters, checkpoint and how the tracker runs.
        model_downloader : ModelDownloader | None
            As ``load_offline`` takes it.

        Returns
        -------
        OnlinePointTracker
            Loaded tracker of one video, with the license of its weights.

        Raises
        ------
        ValueError
            If the backend or checkpoint cannot track online, or for what ``load_offline`` raises it for; it raises the
            other errors of ``load_offline`` too.
        """
        backend_loader: AnyBackendLoader = settings.backend.loader(settings.parameters, settings.execution)
        if not backend_loader.IS_ONLINE_SUPPORTED:
            raise ValueError(f"backend {settings.backend} cannot track online.")
        offline_model, open_online_model, license = cls._load(backend_loader, settings, model_downloader)
        if open_online_model is None:
            raise ValueError(f"{settings.weights.name} cannot track online; it is an offline checkpoint.")
        return OnlinePointTracker(open_online_model, license, cls._visibility_threshold(settings, offline_model))

    @staticmethod
    def _visibility_threshold(settings: PointTrackerSettings, offline_model: OfflineTrackingModel) -> float:
        if settings.visibility_threshold is None:
            return offline_model.default_visibility_threshold
        return settings.visibility_threshold

    @staticmethod
    def _load(
        backend_loader: "AnyBackendLoader", settings: PointTrackerSettings, model_downloader: ModelDownloader | None
    ) -> tuple[OfflineTrackingModel, Callable[[], OnlineTrackingModel] | None, LicenseExpression]:
        downloader: ModelDownloader = ModelDownloader() if model_downloader is None else model_downloader
        match settings.execution.runtime:
            case RuntimeKind.PYTORCH:
                checkpoint: DownloadedModel = CheckpointResolver.resolve(settings.weights, downloader)
                offline_model, open_online_model = backend_loader.load_checkpoint(checkpoint.path)
                return offline_model, open_online_model, checkpoint.license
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
                offline_model, open_online_model = backend_loader.load_export(
                    directory,
                    exported_models.graph_names,
                    JsonObject(path=directory / exported_models.FILE_NAME, values=exported_models.configuration),
                )
                return offline_model, open_online_model, license
