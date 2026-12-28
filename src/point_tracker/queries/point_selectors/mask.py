from dataclasses import dataclass

import numpy as np
from array_type import BoolArray, Float64Array, Int64Array
from image_container import BinaryImage
from image_tools import ImageSize

from ..grid_layout import GridLayout
from ..point_selector import PointSelector


@dataclass(frozen=True, eq=False)
class MaskPointSelector(PointSelector):
    """
    Points of a regular grid that fall inside a mask, e.g. the mask of a segmented object.

    Attributes
    ----------
    mask : BinaryImage
        Region of the frame to place points in; same size as the frame.
    layout : GridLayout
        Spacing and margin of the grid.
    """

    mask: BinaryImage
    layout: GridLayout

    @classmethod
    def with_spacing(cls, mask: BinaryImage, spacing: float, margin: float | None = None) -> "MaskPointSelector":
        """
        Build a mask selector from the grid spacing.

        Parameters
        ----------
        mask : BinaryImage
            Region of the frame to place points in.
        spacing : float
            Distance in pixels between neighboring points.
        margin : float | None, optional
            Distance between the outermost points and the border pixel centers; ``None`` takes half the spacing.

        Returns
        -------
        MaskPointSelector
            Mask selector.
        """
        return cls(mask=mask, layout=GridLayout(spacing=spacing, margin=margin))

    def resolve(self, image_size: ImageSize) -> Float64Array:
        """
        Compute the grid points whose nearest pixel lies in the mask.

        Parameters
        ----------
        image_size : ImageSize
            Size of the frame.

        Returns
        -------
        Float64Array
            ``(x, y)`` pixel coordinates row by row, shape (N, 2).

        Raises
        ------
        ValueError
            If the mask size differs from the frame size.
        """
        if (self.mask.width, self.mask.height) != (image_size.width, image_size.height):
            raise ValueError(
                f"the mask must be {image_size.width}x{image_size.height}. got {self.mask.width}x{self.mask.height}"
            )
        points: Float64Array = self.layout.points(image_size)
        pixels: Int64Array = np.rint(points).astype(np.int64)
        is_inside: BoolArray = self.mask.value[pixels[:, 1], pixels[:, 0]]
        return points[is_inside]
