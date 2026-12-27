from dataclasses import dataclass, field

from ..requested_model_size import RequestedModelSize


@dataclass(frozen=True, kw_only=True)
class CausalTapirParameters:
    """
    What only causal TAPIR needs: the ``parameters`` section of settings with ``backend`` ``causal_tapir``.

    Attributes
    ----------
    iteration_count : int | None
        Refinement iterations per feature level; None takes the 4 the authors use, or the count fixed in an export. More
        iterations cost time and rarely help.
    model_size : RequestedModelSize
        Size frames are resized to; none takes 256x256. Larger sizes add refinement levels, e.g. 512x512.
    point_batch_size : int
        Points tracked per call of the graphs, which take each point on its own.

    Raises
    ------
    ValueError
        If ``iteration_count`` or ``point_batch_size`` is not positive.
    """

    iteration_count: int | None = None
    model_size: RequestedModelSize = field(default_factory=RequestedModelSize)
    point_batch_size: int = 256

    def __post_init__(self) -> None:
        if self.iteration_count is not None and self.iteration_count <= 0:
            raise ValueError(f"iteration_count must be positive. got {self.iteration_count}")
        if self.point_batch_size <= 0:
            raise ValueError(f"point_batch_size must be positive. got {self.point_batch_size}")
