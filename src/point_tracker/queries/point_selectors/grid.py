from dataclasses import dataclass

import numpy as np
from array_type import BoolArray, Float64Array
from geometry import Box2D, Box2DFormat
from image_tools import ImageSize

from ..grid_layout import GridLayout
from ..point_selector import PointSelector


@dataclass(frozen=True)
class GridPointSelector(PointSelector):
    """
    Points on a regular grid over the frame, optionally only those inside a box, e.g. a detected object.

    Attributes
    ----------
    layout : GridLayout
        Spacing and margin of the grid, laid over the whole frame.
    region : Box2D | None
        Box in pixel coordinates whose points are kept, edges included; ``None`` keeps every point.
    """

    layout: GridLayout
    region: Box2D | None = None

    @classmethod
    def with_spacing(
        cls, spacing: float, margin: float | None = None, region: Box2D | None = None
    ) -> "GridPointSelector":
        """
        Build a grid selector from its spacing.

        Parameters
        ----------
        spacing : float
            Distance in pixels between neighboring points.
        margin : float | None, optional
            Distance between the outermost points and the border pixel centers; ``None`` takes half the spacing.
        region : Box2D | None, optional
            Box whose points are kept; ``None`` keeps every point.

        Returns
        -------
        GridPointSelector
            Grid selector.
        """
        return cls(layout=GridLayout(spacing=spacing, margin=margin), region=region)

    def resolve(self, image_size: ImageSize) -> Float64Array:
        """
        Compute the grid points on the frame.

        Parameters
        ----------
        image_size : ImageSize
            Size of the frame.

        Returns
        -------
        Float64Array
            ``(x, y)`` pixel coordinates row by row, shape (N, 2).
        """
        points: Float64Array = self.layout.points(image_size)
        if self.region is None:
            return points
        x_min, y_min, x_max, y_max = (float(value) for value in self.region.to_format(Box2DFormat.XYXY))
        is_inside: BoolArray = (
            (points[:, 0] >= x_min) & (points[:, 0] <= x_max) & (points[:, 1] >= y_min) & (points[:, 1] <= y_max)
        )
        return points[is_inside].astype(np.float64, copy=False)
