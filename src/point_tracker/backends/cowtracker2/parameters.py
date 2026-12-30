from dataclasses import dataclass


@dataclass(frozen=True, kw_only=True)
class CowTracker2Parameters:
    """
    What only CoWTracker2 needs: the ``parameters`` section of settings with ``backend`` ``cowtracker2``.

    The defaults are the settings of the authors. Distances are pixels of the model size, 640x384.

    Attributes
    ----------
    support_radius : float | None
        How far from a queried point the support points reach, which are tracked with it as its context; None tracks the
        queried points alone, which suits points dense enough to be each other's context.
    support_spacing : float
        Distance between neighboring support points.
    window_length : int
        Most frames the model sees at once, besides the query frame and memory frames; longer videos are cut. Memory
        grows with it.
    window_stride : int
        Frames from the start of a window to that of the next one; less than ``window_length`` makes them overlap.
    max_memory_frames : int
        Most frames of earlier windows a window sees again.
    max_point_frames : int | None
        Most points, support points included, times frames tracked at once, which bounds the memory. More points are
        tracked in groups that are no context for each other. None never splits them.

    Raises
    ------
    ValueError
        If ``support_radius`` is negative, ``support_spacing``, ``max_memory_frames`` or ``max_point_frames`` is not
        positive, ``window_length`` is below 2, or ``window_stride`` is not in ``[1, window_length]``.
    """

    support_radius: float | None = 28.0
    support_spacing: float = 4.5
    window_length: int = 125
    window_stride: int = 125
    max_memory_frames: int = 10
    max_point_frames: int | None = 184320

    def __post_init__(self) -> None:
        if self.support_radius is not None and self.support_radius < 0:
            raise ValueError(f"support_radius must not be negative; use None for no points. got {self.support_radius}")
        if self.support_spacing <= 0:
            raise ValueError(f"support_spacing must be positive. got {self.support_spacing}")
        if self.window_length < 2:
            raise ValueError(f"window_length must be at least 2. got {self.window_length}")
        if not 0 < self.window_stride <= self.window_length:
            raise ValueError(f"window_stride must be in [1, {self.window_length}]. got {self.window_stride}")
        if self.max_memory_frames <= 0:
            raise ValueError(f"max_memory_frames must be positive. got {self.max_memory_frames}")
        if self.max_point_frames is not None and self.max_point_frames <= 0:
            raise ValueError(f"max_point_frames must be positive. got {self.max_point_frames}")
