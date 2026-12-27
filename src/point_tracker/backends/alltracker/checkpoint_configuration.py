from dataclasses import dataclass
from typing import ClassVar


@dataclass(frozen=True)
class AllTrackerCheckpointConfiguration:
    """
    What the tracking logic around the AllTracker graphs needs of a checkpoint, saved with its exports.

    The released checkpoints refine 4 times by default. A point counts as visible from a score of 0.6, as in the
    authors' evaluation.

    Attributes
    ----------
    window_frame_count : int
        Frames the window refiner takes at once, fixed in its graph.
    window_step : int
        Frames a window slides by, at most half a window.
    iteration_count : int
        Refinement iterations of the window refiner, fixed in its graph.

    Raises
    ------
    ValueError
        If the window is shorter than 2 frames, the step is not from 1 to half the window or the iteration count is
        not positive.
    """

    DEFAULT_ITERATION_COUNT: ClassVar[int] = 4
    VISIBILITY_THRESHOLD: ClassVar[float] = 0.6

    window_frame_count: int
    window_step: int
    iteration_count: int

    def __post_init__(self) -> None:
        if self.window_frame_count < 2 or not 1 <= self.window_step <= self.window_frame_count // 2:
            raise ValueError(
                f"the window needs 2 frames and a step of 1 to half the window. got {self.window_frame_count} frames, "
                + f"step {self.window_step}"
            )
        if self.iteration_count <= 0:
            raise ValueError(f"iteration_count must be positive. got {self.iteration_count}")
