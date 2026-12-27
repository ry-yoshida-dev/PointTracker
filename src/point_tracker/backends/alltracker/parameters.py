from dataclasses import dataclass, field

from ..requested_model_size import RequestedModelSize


@dataclass(frozen=True, kw_only=True)
class AllTrackerParameters:
    """
    What only AllTracker needs: the ``parameters`` section of settings with ``backend`` ``alltracker``.

    Attributes
    ----------
    iteration_count : int | None
        Refinement iterations; None takes the 4 the authors use, or the count fixed in an export. More
        iterations cost time and rarely help.
    model_size : RequestedModelSize
        Size frames are resized to; none scales the longer side to 1024, as the authors' demo does. Memory grows with
        the fourth power of the side.
    frame_batch_size : int
        Frames encoded per call of the frame encoder.

    Raises
    ------
    ValueError
        If ``iteration_count`` or ``frame_batch_size`` is not positive.
    """

    iteration_count: int | None = None
    model_size: RequestedModelSize = field(default_factory=RequestedModelSize)
    frame_batch_size: int = 16

    def __post_init__(self) -> None:
        if self.iteration_count is not None and self.iteration_count <= 0:
            raise ValueError(f"iteration_count must be positive. got {self.iteration_count}")
        if self.frame_batch_size <= 0:
            raise ValueError(f"frame_batch_size must be positive. got {self.frame_batch_size}")
