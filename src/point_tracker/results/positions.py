import numpy as np
from array_type import BoolArray, Float64Array
from geometry import Points2D

from .motion_scored import MotionScored


class PointPositions(MotionScored):
    """
    Coordinates with a visibility each: of many points on one frame, or of one point on many frames.

    Attributes
    ----------
    coordinates : Float64Array
        ``(x, y)`` pixel coordinates, shape (N, 2); NaN where a point is not tracked.
    visibility_scores : Float64Array
        Probability of being visible, in ``[0, 1]``, shape (N,).
    is_visible : BoolArray
        Whether each position is visible, shape (N,).
    motion_scores : Float64Array | None
        Probability that the point has moved in the world since its query frame, shape (N,); None when the model does
        not estimate it.
    """

    coordinates: Float64Array
    visibility_scores: Float64Array
    is_visible: BoolArray

    def to_points(self, is_visible_only: bool = True) -> Points2D:
        """
        Positions as ``geometry.Points2D``, in their order.

        Parameters
        ----------
        is_visible_only : bool, optional
            Whether to keep only the visible positions; otherwise every tracked one.

        Returns
        -------
        Points2D
            ``(x, y)`` pixel coordinates, shape (M, 2).
        """
        is_kept: BoolArray = self.is_visible if is_visible_only else ~np.isnan(self.coordinates).any(axis=1)
        return Points2D(value=self.coordinates[is_kept])

    def _require_one_visibility_per_position(self, count: int) -> None:
        if self.visibility_scores.shape != (count,) or self.is_visible.shape != (count,):
            raise ValueError(
                f"visibility_scores and is_visible must have shape ({count},). got "
                + f"{self.visibility_scores.shape} and {self.is_visible.shape}"
            )
