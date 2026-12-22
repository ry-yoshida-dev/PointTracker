from dataclasses import dataclass

import numpy as np

from ..array_types import FloatArray
from ..image_size import ImageSize


@dataclass(frozen=True)
class GridLayout:
    """
    Regular grid of points over a frame, shared by the grid and mask queries.

    Attributes
    ----------
    spacing : float
        Distance in pixels between neighboring points, horizontally and vertically.
    margin : float | None
        Distance in pixels between the outermost points and the centers of the border pixels; ``None`` takes half of
        ``spacing``.

    Raises
    ------
    ValueError
        If ``spacing`` is not positive or ``margin`` is negative.
    """

    spacing: float
    margin: float | None = None

    def __post_init__(self) -> None:
        if not self.spacing > 0.0:
            raise ValueError(f"spacing must be positive. got {self.spacing}")
        if self.margin is not None and self.margin < 0.0:
            raise ValueError(f"margin must not be negative. got {self.margin}")

    def points(self, image_size: ImageSize) -> FloatArray:
        """
        Points of the grid on a frame, row by row from the top-left.

        Parameters
        ----------
        image_size : ImageSize
            Size of the frame.

        Returns
        -------
        FloatArray
            ``(x, y)`` pixel coordinates, shape (N, 2); empty when the margins leave no room.
        """
        margin: float = self.spacing / 2.0 if self.margin is None else self.margin
        xs: FloatArray = self._positions(image_size.width, margin)
        ys: FloatArray = self._positions(image_size.height, margin)
        grid_x, grid_y = np.meshgrid(xs, ys, indexing="xy")
        return np.stack([grid_x.ravel(), grid_y.ravel()], axis=1).astype(np.float64)

    def _positions(self, length: int, margin: float) -> FloatArray:
        last: float = float(length - 1) - margin
        if last < margin:
            return np.zeros((0,), dtype=np.float64)
        count: int = int(np.floor((last - margin) / self.spacing)) + 1
        return margin + self.spacing * np.arange(count, dtype=np.float64)
