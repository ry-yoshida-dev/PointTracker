from dataclasses import dataclass

import numpy as np
from array_type import Float64Array
from image_tools import ImageSize

from .frame_adapter import FrameAdapter


@dataclass(frozen=True)
class HalfPixelFrameAdapter(FrameAdapter):
    """
    Maps coordinates for models that place pixel centers at ``+0.5``, while this package places them on integers.

    A frame coordinate ``x`` becomes ``(x + 0.5) * coordinate / frame``, in a space of ``coordinate_size``.

    Attributes
    ----------
    coordinate_size : ImageSize
        Size of the pixel space query points and tracks are given in; ``model_size`` unless the model was trained at
        another size (TAPNext keeps 256x256 coordinates whatever the model size).
    """

    coordinate_size: ImageSize

    def to_model(self, coordinates: Float64Array) -> Float64Array:
        """
        Map frame pixel coordinates to model coordinates.

        Parameters
        ----------
        coordinates : Float64Array
            ``(x, y)`` frame coordinates, shape (..., 2).

        Returns
        -------
        Float64Array
            ``(x, y)`` model coordinates, same shape.
        """
        return (coordinates + 0.5) * self._scale

    def to_frame(self, coordinates: Float64Array) -> Float64Array:
        """
        Map model coordinates to frame pixel coordinates.

        Parameters
        ----------
        coordinates : Float64Array
            ``(x, y)`` model coordinates, shape (..., 2).

        Returns
        -------
        Float64Array
            ``(x, y)`` frame coordinates, same shape.
        """
        return coordinates / self._scale - 0.5

    @property
    def _scale(self) -> Float64Array:
        return np.array(
            [
                self.coordinate_size.width / self.image_size.width,
                self.coordinate_size.height / self.image_size.height,
            ]
        )
