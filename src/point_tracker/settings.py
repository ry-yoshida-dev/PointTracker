from dataclasses import dataclass, field

from inference_engine import RuntimeSettings
from model_downloader import WeightsSettings

from .backends import TrackerBackend


@dataclass(frozen=True, kw_only=True)
class PointTrackerSettings:
    """
    What ``TrackerLoader`` needs to load and run a point tracker: the ``point_tracker`` section of a configuration.

    Attributes
    ----------
    backend : TrackerBackend
        Backend tracking the points, written by value.
    parameters : dict[str, object | None]
        What only that backend needs, such as ``{support_grid_size: 6}`` for ``cotracker3``: fields of the dataclass in
        ``parameters.py`` of its folder, which ``TrackerLoader`` builds; missing ones take their defaults.
    weights : WeightsSettings
        Checkpoint to load. ``name`` is weights of ``TRACKER_WEIGHTS``, as in every preset, a local file, or
        ``<owner>/<repository>/<file>`` of another file on the Hugging Face Hub, taken from ``revision``. With
        ``execution.runtime`` ``ONNX`` or ``TRITON``, ``name`` is a directory written by ``TrackerExporter`` and
        ``license`` that of the checkpoint the export was made from.
    visibility_threshold : float | None
        Visibility score from which a point counts as visible; ``None`` takes the threshold of the backend.
    execution : RuntimeSettings
        How the tracker runs, whatever the model: device, precision, frames encoded per forward pass when the whole
        video is given (online tracking, and models with memory of past frames, take one frame at a time), and PyTorch,
        ONNX Runtime or Triton.

    Raises
    ------
    ValueError
        If ``visibility_threshold`` lies outside ``[0, 1]``.
    """

    backend: TrackerBackend
    parameters: dict[str, object | None] = field(default_factory=dict[str, object | None])
    weights: WeightsSettings
    visibility_threshold: float | None = None
    execution: RuntimeSettings = field(default_factory=RuntimeSettings)

    def __post_init__(self) -> None:
        if self.visibility_threshold is not None and not 0.0 <= self.visibility_threshold <= 1.0:
            raise ValueError(f"visibility_threshold must be in [0, 1]. got {self.visibility_threshold}")
