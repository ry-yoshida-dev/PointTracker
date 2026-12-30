from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from array_type import Float64Array
from image_tools import ImageSize


@dataclass(frozen=True)
class TrackOnSupportGrid:
    """
    Regular grid of context points, laid over the video frame as the authors' predictor lays it.

    The points attend to each other and to the queried points, which gives a query context even when it is alone.

    Attributes
    ----------
    points_per_side : int
        Number of rows and of columns; 0 gives no points, 1 the center of the frame.
    MARGIN_FRACTION : float
        Distance of the grid from every side of the frame, as a fraction of the frame width.

    Raises
    ------
    ValueError
        If ``points_per_side`` is negative.
    """

    MARGIN_FRACTION: ClassVar[float] = 1.0 / 64.0

    points_per_side: int

    def __post_init__(self) -> None:
        if self.points_per_side < 0:
            raise ValueError(f"points_per_side must not be negative. got {self.points_per_side}")

    def coordinates(self, image_size: ImageSize) -> Float64Array:
        """
        Lay the grid over frames of one size.

        Parameters
        ----------
        image_size : ImageSize
            Size of the video frames.

        Returns
        -------
        Float64Array
            ``(x, y)`` frame coordinates with pixel centers on integers, row by row, shape (points_per_side ** 2, 2).

        Raises
        ------
        ValueError
            If the frames are too flat for the margin above and below the grid.
        """
        width, height = float(image_size.width), float(image_size.height)
        if self.points_per_side == 0:
            return np.zeros((0, 2))
        if self.points_per_side == 1:
            return np.array([[width / 2.0 - 0.5, height / 2.0 - 0.5]])
        margin: float = width * self.MARGIN_FRACTION
        if height <= 2.0 * margin:
            raise ValueError(
                f"{image_size.width}x{image_size.height} frames are too flat for a support grid; "
                + "set support_grid_size to 0."
            )
        # The authors measure positions from the corner of the frame, half a pixel before the first pixel center.
        xs: Float64Array = np.linspace(margin, width - margin, self.points_per_side) - 0.5
        ys: Float64Array = np.linspace(margin, height - margin, self.points_per_side) - 0.5
        grid_x, grid_y = np.meshgrid(xs, ys, indexing="xy")
        return np.stack([grid_x.ravel(), grid_y.ravel()], axis=1)
