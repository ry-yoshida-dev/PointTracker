from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from inference_engine import RuntimeSettings

from .options import TrackerBackend
from .parameters import TrackingParameters

if TYPE_CHECKING:
    from inference_engine import TritonModelConfig

    from .backends.tracker_loader import TrackerLoader
    from .tracker import PointTracker


@dataclass(frozen=True, kw_only=True)
class PointTrackerSettings(RuntimeSettings):
    """
    Everything needed to load and run a point tracker, identical for every backend.

    The fields map one-to-one onto the ``point_tracker`` section of the YAML presets under ``config/``. ``device``,
    ``precision``, ``runtime``, ``onnx_providers``, ``triton_url`` and ``triton_protocol`` are the fields of
    ``RuntimeSettings``.

    Attributes
    ----------
    backend : TrackerBackend
        Model family able to load ``weights_path``.
    weights_path : str
        Checkpoint file: a local path, or ``<owner>/<repository>/<file>`` of a file on the Hugging Face Hub, e.g.
        ``facebook/cotracker3/scaled_offline.pth``.
    visibility_threshold : float | None
        Visibility score from which a point counts as visible; ``None`` takes the threshold of the backend.
    frame_batch_size : int
        Frames encoded per call of the frame encoder.
    point_batch_size : int
        Points per call of the graphs of backends that track each point on its own (TAPIR, causal TAPIR); backends
        tracking points jointly take every point at once.
    parameters : TrackingParameters
        Overrides of how the model refines its tracks.

    Raises
    ------
    ValueError
        If ``weights_path`` is blank, ``visibility_threshold`` lies outside ``[0, 1]``, ``frame_batch_size`` or
        ``point_batch_size`` is not positive or a field of ``RuntimeSettings`` is invalid.
    """

    backend: TrackerBackend
    weights_path: str
    visibility_threshold: float | None = None
    frame_batch_size: int = 16
    point_batch_size: int = 256
    parameters: TrackingParameters = field(default_factory=TrackingParameters)

    def __post_init__(self) -> None:
        super().__post_init__()
        if not self.weights_path.strip():
            raise ValueError("weights_path must not be blank.")
        if self.visibility_threshold is not None and not 0.0 <= self.visibility_threshold <= 1.0:
            raise ValueError(f"visibility_threshold must be in [0, 1]. got {self.visibility_threshold}")
        if self.frame_batch_size <= 0:
            raise ValueError(f"frame_batch_size must be positive. got {self.frame_batch_size}")
        if self.point_batch_size <= 0:
            raise ValueError(f"point_batch_size must be positive. got {self.point_batch_size}")

    def build(self) -> "PointTracker":
        """
        Load the tracker of ``backend`` with these settings.

        With ``ONNX`` and ``TRITON``, the tracker runs the graphs of the export directory ``weights_path``.

        Returns
        -------
        PointTracker
            Loaded tracker.

        Raises
        ------
        ValueError
            If an export directory holds another backend or was made for another runtime.
        """
        return self._loader().load(self)

    def export_onnx(self, directory: Path) -> None:
        """
        Export the graphs of the checkpoint to ONNX files that settings with ``runtime`` ``ONNX`` load.

        Graphs are traced in float32 on the CPU, whatever ``device`` and ``precision`` say, with ``parameters``
        applied. Exporting needs the ``onnx`` extra.

        Parameters
        ----------
        directory : Path
            Directory to write; created when missing, and files of an earlier export are overwritten.

        Raises
        ------
        ValueError
            If ``runtime`` is not ``PYTORCH``.
        """
        from .graphs import ExportTargets

        self._loader().export(self, directory, ExportTargets.onnx(directory))

    def export_triton(
        self, directory: Path, model_name_prefix: str | None = None, config: "TritonModelConfig | None" = None
    ) -> None:
        """
        Export the graphs of the checkpoint as models of a Triton model repository.

        The graphs go to ``directory/model_repository``, which a Triton server serves; ``directory`` keeps the
        manifest that settings with ``runtime`` ``TRITON`` load, the server being reached at ``triton_url``.

        Parameters
        ----------
        directory : Path
            Directory to write; created when missing, and files of an earlier export are overwritten.
        model_name_prefix : str | None, optional
            Prefix of the model names (``<prefix>_<graph>``); ``None`` takes the checkpoint file name without its
            suffix.
        config : TritonModelConfig | None, optional
            Serving options of the graphs taking a batch of frames; the others get ``max_batch_size`` 0. ``None``
            runs every request as sent with ONNX Runtime.

        Raises
        ------
        ValueError
            If ``runtime`` is not ``PYTORCH`` or the model names are not valid directory names.
        """
        from .graphs import ExportTargets

        prefix: str = Path(self.weights_path).stem if model_name_prefix is None else model_name_prefix
        self._loader().export(self, directory, ExportTargets.triton(directory, prefix, config))

    def _loader(self) -> "TrackerLoader":
        match self.backend:
            case TrackerBackend.COTRACKER3:
                from .backends.cotracker3 import CoTracker3BackendLoader

                return CoTracker3BackendLoader()
            case TrackerBackend.TAPIR:
                from .backends.tapir import TapirBackendLoader

                return TapirBackendLoader()
            case TrackerBackend.CAUSAL_TAPIR:
                from .backends.causal_tapir import CausalTapirBackendLoader

                return CausalTapirBackendLoader()
            case TrackerBackend.TAPNEXT:
                from .backends.tapnext import TapNextBackendLoader

                return TapNextBackendLoader()
            case TrackerBackend.ALLTRACKER:
                from .backends.alltracker import AllTrackerBackendLoader

                return AllTrackerBackendLoader()
