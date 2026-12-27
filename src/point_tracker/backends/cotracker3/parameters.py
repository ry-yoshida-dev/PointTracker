from dataclasses import dataclass


@dataclass(frozen=True, kw_only=True)
class CoTracker3Parameters:
    """
    What only CoTracker3 needs: the ``parameters`` section of settings with ``backend`` ``cotracker3``.

    Attributes
    ----------
    iteration_count : int | None
        Refinement iterations; None takes the 6 the authors use, or the count fixed in an export. More
        iterations cost time and rarely help.
    support_grid_size : int | None
        Side of the regular grid of extra points tracked on the first frame next to the queried points, as context for
        them; 0 tracks the queried points alone. None takes 6, i.e. 36 points, for the offline checkpoint and 0 for the
        online one.
    frame_batch_size : int
        Frames encoded per call of the frame encoder by the offline checkpoint; the online one encodes frame by frame.

    Raises
    ------
    ValueError
        If ``iteration_count`` or ``frame_batch_size`` is not positive, or ``support_grid_size`` is negative.
    """

    iteration_count: int | None = None
    support_grid_size: int | None = None
    frame_batch_size: int = 16

    def __post_init__(self) -> None:
        if self.iteration_count is not None and self.iteration_count <= 0:
            raise ValueError(f"iteration_count must be positive. got {self.iteration_count}")
        if self.frame_batch_size <= 0:
            raise ValueError(f"frame_batch_size must be positive. got {self.frame_batch_size}")
        if self.support_grid_size is not None and self.support_grid_size < 0:
            raise ValueError(f"support_grid_size must not be negative. got {self.support_grid_size}")
