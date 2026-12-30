import numpy as np
from array_type import BoolArray, Float64Array


class MotionScored:
    """
    Positions with an optional motion state each, which models such as CoWTracker2 estimate.

    Attributes
    ----------
    coordinates : Float64Array
        ``(x, y)`` pixel coordinates, shape (..., 2); NaN where a point is not tracked.
    motion_scores : Float64Array | None
        Probability that each point has moved in the world, not only in the image, since its query frame, in
        ``[0, 1]``, shape (...); 0 where it is not tracked, and None when the model does not estimate it.
    """

    coordinates: Float64Array
    motion_scores: Float64Array | None

    def is_moving(self, motion_threshold: float = 0.5) -> BoolArray:
        """
        Decide which points move in the world, rather than only in the image because the camera moves.

        Parameters
        ----------
        motion_threshold : float, optional
            Motion score from which a tracked point counts as moving; 0.5 is the threshold of CoWTracker2's authors.

        Returns
        -------
        BoolArray
            Whether each point is tracked and scores at least ``motion_threshold``, visible or not, in the shape of
            ``motion_scores``.

        Raises
        ------
        ValueError
            If the model does not estimate motion.
        """
        if self.motion_scores is None:
            raise ValueError("the model that tracked these points does not estimate whether they move.")
        return (self.motion_scores >= motion_threshold) & ~np.isnan(self.coordinates).any(axis=-1)

    def _require_valid_motion_scores(self) -> None:
        if self.motion_scores is None:
            return
        if self.motion_scores.shape != self.coordinates.shape[:-1]:
            raise ValueError(
                f"motion_scores must have shape {self.coordinates.shape[:-1]}. got {self.motion_scores.shape}"
            )
        if bool(((self.motion_scores < 0.0) | (self.motion_scores > 1.0)).any()):
            raise ValueError("motion_scores must be in [0, 1].")
