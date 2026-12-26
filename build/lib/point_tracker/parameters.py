from dataclasses import dataclass

from .image_size import ImageSize
from .options import TrackingParameter


@dataclass(frozen=True, kw_only=True)
class TrackingParameters:
    """
    Overrides of how a model refines its tracks; ``None`` keeps the value its authors use.

    A backend refuses to build with an override its model cannot apply (see ``TrackingParameter``).

    Attributes
    ----------
    iteration_count : int | None
        Refinement iterations of iterative models (CoTracker3: 6; TAPIR and causal TAPIR: 4 per feature level).
        More iterations cost time and rarely help.
    support_grid_size : int | None
        Side of the regular grid of extra points CoTracker3 tracks on the first frame next to the queried points, as
        context for them (6, i.e. 36 points; 0 tracks the queried points alone).
    model_size : ImageSize | None
        Size frames are resized to before the model sees them. TAPIR and causal TAPIR: 256x256, larger sizes adding
        refinement levels (e.g. 512x512); TAPNext: 256x256, 512x512 for the TAPNext++ 512 checkpoint; AllTracker:
        the longer side scaled to 1024, as in the authors' demo, with memory growing with the fourth power of the
        side. CoTracker3 runs at the size it was trained at (512x384) only.
    is_certainty_weighted : bool
        Whether TAPNext weights the visibility probability by the certainty of its coordinate head, the stricter
        rule of the authors' evaluation, instead of the visibility probability alone.

    Raises
    ------
    ValueError
        If ``iteration_count`` is not positive or ``support_grid_size`` is negative.
    """

    iteration_count: int | None = None
    support_grid_size: int | None = None
    model_size: ImageSize | None = None
    is_certainty_weighted: bool = False

    def __post_init__(self) -> None:
        if self.iteration_count is not None and self.iteration_count <= 0:
            raise ValueError(f"iteration_count must be positive. got {self.iteration_count}")
        if self.support_grid_size is not None and self.support_grid_size < 0:
            raise ValueError(f"support_grid_size must not be negative. got {self.support_grid_size}")

    def overridden(self) -> frozenset[TrackingParameter]:
        """
        Find the parameters that differ from the authors' values.

        Returns
        -------
        frozenset[TrackingParameter]
            Parameters set to a value, and certainty weighting when it is on.
        """
        overrides: dict[TrackingParameter, bool] = {
            TrackingParameter.ITERATION_COUNT: self.iteration_count is not None,
            TrackingParameter.SUPPORT_GRID_SIZE: self.support_grid_size is not None,
            TrackingParameter.MODEL_SIZE: self.model_size is not None,
            TrackingParameter.CERTAINTY_WEIGHTING: self.is_certainty_weighted,
        }
        return frozenset(parameter for parameter, is_overridden in overrides.items() if is_overridden)
