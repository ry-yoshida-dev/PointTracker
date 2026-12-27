from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from dataclass_initializer import DataclassInitializer
from inference_engine import GraphExportSettings, RuntimeSettings
from license_kit import License
from model_downloader import ModelDownloader

from .backends import (
    AllTrackerParameters,
    CausalTapirParameters,
    CoTracker3Parameters,
    TapirParameters,
    TapNextParameters,
    TrackerBackend,
    TrackerParameters,
)

if TYPE_CHECKING:
    from .backends.alltracker.loader import AllTrackerBackendLoader
    from .backends.causal_tapir.loader import CausalTapirBackendLoader
    from .backends.cotracker3.loader import CoTracker3BackendLoader
    from .backends.tapir.loader import TapirBackendLoader
    from .backends.tapnext.loader import TapNextBackendLoader
    from .tracker import PointTracker


@dataclass(frozen=True, kw_only=True)
class PointTrackerSettings(RuntimeSettings):
    """
    Everything needed to load and run a point tracker: the ``point_tracker`` section of a configuration.

    ``backend`` chooses the implementation and ``parameters`` holds what only that backend needs, such as
    ``{support_grid_size: 6}`` for ``cotracker3``; they build the backend's parameter dataclass, and two settings are
    equal when those are. Every other field means the same for every backend. ``device``, ``precision``, ``runtime``,
    ``onnx_runtime``, ``triton_url`` and ``triton_protocol`` are the fields of ``RuntimeSettings``.

    Attributes
    ----------
    backend : TrackerBackend
        Backend tracking the points, written by value.
    parameters : dict[str, object | None]
        Fields of the backend's parameter dataclass (``TrackerBackend.parameters_type``), as the section writes them;
        missing ones take their defaults.
    weights_path : str
        Checkpoint file: a local path, or ``<owner>/<repository>/<file>`` of a file on the Hugging Face Hub, e.g.
        ``facebook/cotracker3/scaled_offline.pth``. A Hub file ``TRACKER_WEIGHTS`` declares, as every preset names, is
        downloaded at its pinned commit and verified; any other comes from the ``main`` branch.
    weights_license : License | None
        License of a checkpoint ``TRACKER_WEIGHTS`` does not declare, written by its SPDX identifier, e.g.
        ``Apache-2.0``; ``None`` checks it as undeclared. Checkpoints of the catalog declare their own, so it must be
        ``None`` for them; for an export, it applies to the checkpoint the export was made from.
    visibility_threshold : float | None
        Visibility score from which a point counts as visible; ``None`` takes the threshold of the backend.
    backend_parameters : TrackerParameters
        The parameter dataclass built from ``parameters`` and compared in their place; not a field of the section.

    Raises
    ------
    TypeError
        If a parameter has a value of another type.
    ValueError
        If ``weights_path`` is blank, ``visibility_threshold`` lies outside ``[0, 1]``, the backend has no such
        parameter or takes no such value for it, or a field of ``RuntimeSettings`` is invalid.
    """

    backend: TrackerBackend
    parameters: dict[str, object | None] = field(default_factory=dict, compare=False)
    weights_path: str
    weights_license: License | None = None
    visibility_threshold: float | None = None
    backend_parameters: TrackerParameters = field(init=False)

    def __post_init__(self) -> None:
        super().__post_init__()
        if not self.weights_path.strip():
            raise ValueError("weights_path must not be blank.")
        if self.visibility_threshold is not None and not 0.0 <= self.visibility_threshold <= 1.0:
            raise ValueError(f"visibility_threshold must be in [0, 1]. got {self.visibility_threshold}")
        parameters: TrackerParameters = DataclassInitializer.build(self.backend.parameters_type, self.parameters)
        object.__setattr__(self, "backend_parameters", parameters)

    def build(self, model_downloader: ModelDownloader | None = None) -> "PointTracker":
        """
        Load the tracker of ``backend`` with these settings.

        With ``ONNX`` and ``TRITON``, the tracker runs the graphs of the export directory ``weights_path``.

        The intended use is checked first, before anything is downloaded, against the licensing ``TRACKER_WEIGHTS``
        declares for the checkpoint, or else ``weights_license`` or ``license_kit.UNDECLARED_LICENSE``; for an export,
        against that of the checkpoint it was made from. Downloaded pickles are scanned before they are loaded.

        Parameters
        ----------
        model_downloader : ModelDownloader | None, optional
            Downloader with its Hub settings (token source, cache directory, offline mode) and use policy; ``None``
            takes ``ModelDownloader()``, which checks no use.

        Returns
        -------
        PointTracker
            Loaded tracker, whose ``use_assessment`` holds the requirements of the use.

        Raises
        ------
        ValueError
            If an export directory holds another backend, was made for another runtime or with other parameters, or
            ``weights_license`` is given for a checkpoint of the catalog.
        FileNotFoundError
            If ``weights_path`` is neither an existing file nor a Hub file path.
        license_kit.UseRestrictionError
            If the licensing does not permit the intended use with a permission the use policy accepts.
        file_downloader.DownloadError
            If the checkpoint cannot be downloaded or does not match its digest.
        model_downloader.UnsafePickleError
            If the downloaded checkpoint imports names outside the allowlist of the downloader's pickle scan.
        """
        return self._loader().load(self, ModelDownloader() if model_downloader is None else model_downloader)

    def export(
        self,
        directory: Path,
        export_settings: GraphExportSettings = GraphExportSettings(),
        *,
        model_downloader: ModelDownloader | None = None,
    ) -> None:
        """
        Export the graphs of the checkpoint for ONNX Runtime or Triton, with ``parameters`` applied.

        Settings whose ``weights_path`` is ``directory`` and whose ``runtime`` is that of the export load it. With
        ``TRITON``, a Triton server serves ``directory/model_repository`` and is reached at ``triton_url``. Graphs are
        traced in float32 on the CPU, whatever ``device`` and ``precision`` say. Exporting needs the ``onnx`` extra.

        Parameters
        ----------
        directory : Path
            Directory to write; created when missing, and files of an earlier export are overwritten.
        export_settings : GraphExportSettings, optional
            Runtime to export for, ONNX operator set, and prefix and serving options of the Triton models. A
            ``triton_model_name_prefix`` of ``None`` takes the checkpoint file name without its suffix.
        model_downloader : ModelDownloader | None, optional
            Downloader of the checkpoint, whose use policy is checked before anything is downloaded, as by ``build``;
            ``None`` takes ``ModelDownloader()``.

        Raises
        ------
        ValueError
            If ``runtime`` of these settings is not ``PYTORCH``, ``weights_license`` is given for a checkpoint of the
            catalog, or the Triton model names are not valid directory names.
        license_kit.UseRestrictionError
            If the licensing does not permit the intended use with a permission the use policy accepts.
        """
        self._loader().export(
            self, directory, export_settings, ModelDownloader() if model_downloader is None else model_downloader
        )

    def _loader(
        self,
    ) -> """(
        CoTracker3BackendLoader | TapirBackendLoader | CausalTapirBackendLoader | TapNextBackendLoader
        | AllTrackerBackendLoader
    )""":
        # Imported here because the loaders build the tracker, which holds settings.
        match self.backend_parameters:
            case CoTracker3Parameters() as parameters:
                from .backends.cotracker3.loader import CoTracker3BackendLoader

                return CoTracker3BackendLoader(parameters)
            case TapirParameters() as parameters:
                from .backends.tapir.loader import TapirBackendLoader

                return TapirBackendLoader(parameters)
            case CausalTapirParameters() as parameters:
                from .backends.causal_tapir.loader import CausalTapirBackendLoader

                return CausalTapirBackendLoader(parameters)
            case TapNextParameters() as parameters:
                from .backends.tapnext.loader import TapNextBackendLoader

                return TapNextBackendLoader(parameters)
            case AllTrackerParameters() as parameters:
                from .backends.alltracker.loader import AllTrackerBackendLoader

                return AllTrackerBackendLoader(parameters)
