from dataclasses import dataclass

import numpy as np
from array_type import Float64Array

from ...image_size import ImageSize
from ..point_query import PointQuery


@dataclass(frozen=True)
class DensePointQuery(PointQuery):
    """
    Every pixel of the frame, or every ``stride``-th pixel in both directions from the top-left one.

    Dense queries on large frames give many points. AllTracker estimates every pixel anyway, at the cost of one dense
    pass; TAPIR and causal TAPIR track points in batches of ``point_batch_size``; CoTracker3 and TAPNext track every
    point jointly in one call, with memory growing with the point count, so give them a ``stride``.

    Attributes
    ----------
    stride : int
        Step in pixels between neighboring points.

    Raises
    ------
    ValueError
        If ``stride`` is not positive.
    """

    stride: int = 1

    def __post_init__(self) -> None:
        if self.stride <= 0:
            raise ValueError(f"stride must be positive. got {self.stride}")

    def resolve(self, image_size: ImageSize) -> Float64Array:
        """
        Compute the pixel centers on the frame.

        Parameters
        ----------
        image_size : ImageSize
            Size of the frame.

        Returns
        -------
        Float64Array
            ``(x, y)`` pixel coordinates row by row, shape (N, 2).
        """
        xs: Float64Array = np.arange(0, image_size.width, self.stride, dtype=np.float64)
        ys: Float64Array = np.arange(0, image_size.height, self.stride, dtype=np.float64)
        grid_x, grid_y = np.meshgrid(xs, ys, indexing="xy")
        return np.stack([grid_x.ravel(), grid_y.ravel()], axis=1)
