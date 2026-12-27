from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from array_type import Float64Array


@dataclass(frozen=True)
class CoTracker3SupportGrid:
    """
    Regular grid of context points CoTracker3 tracks on the first frame next to the queried points.

    Tracking points jointly lets the model use their motion as context; the grid gives every query that context.
    Points span the model frame with a margin of 1/64 of its width, row by row.

    Attributes
    ----------
    size : int
        Points per side; 0 adds none.
    """

    MARGIN_FRACTION: ClassVar[float] = 1.0 / 64.0

    size: int

    def points(self, model_height: int, model_width: int) -> Float64Array:
        """
        Compute the grid in model pixel coordinates.

        Parameters
        ----------
        model_height : int
            Model height in pixels.
        model_width : int
            Model width in pixels.

        Returns
        -------
        Float64Array
            ``(x, y)`` model coordinates, shape (size * size, 2).
        """
        if self.size == 0:
            return np.zeros((0, 2))
        if self.size == 1:
            return np.array([[model_width / 2.0, model_height / 2.0]])
        margin: float = model_width * self.MARGIN_FRACTION
        xs: Float64Array = np.linspace(margin, model_width - margin, self.size)
        ys: Float64Array = np.linspace(margin, model_height - margin, self.size)
        grid_x, grid_y = np.meshgrid(xs, ys, indexing="xy")
        return np.stack([grid_x.ravel(), grid_y.ravel()], axis=1)
