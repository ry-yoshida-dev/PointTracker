from dataclasses import dataclass

import numpy as np
from array_type import Float64Array
from geometry import Points2D
from image_tools import ImageSize

from ..point_selector import PointSelector


@dataclass(frozen=True, eq=False)
class CoordinatesPointSelector(PointSelector):
    """
    Points at given pixel coordinates.

    Attributes
    ----------
    points : Points2D
        ``(x, y)`` pixel coordinates of each point.

    Raises
    ------
    ValueError
        If a coordinate is not finite.
    """

    points: Points2D

    def __post_init__(self) -> None:
        if not bool(np.isfinite(np.asarray(self.points.value, dtype=np.float64)).all()):
            raise ValueError("coordinates must be finite.")

    @classmethod
    def from_coordinates(cls, coordinates: list[tuple[float, float]]) -> "CoordinatesPointSelector":
        """
        Build the selector from ``(x, y)`` pairs.

        Parameters
        ----------
        coordinates : list[tuple[float, float]]
            Pixel coordinates of each point.

        Returns
        -------
        CoordinatesPointSelector
            Query of the points.
        """
        return cls(points=Points2D(value=np.asarray(coordinates, dtype=np.float64).reshape(-1, 2)))

    def resolve(self, image_size: ImageSize) -> Float64Array:
        """
        Return the coordinates after checking that they lie on the frame.

        Parameters
        ----------
        image_size : ImageSize
            Size of the frame.

        Returns
        -------
        Float64Array
            Copy of the coordinates, shape (N, 2).

        Raises
        ------
        ValueError
            If a point lies outside ``[0, width - 1] x [0, height - 1]``.
        """
        coordinates: Float64Array = np.array(self.points.value, dtype=np.float64)
        upper: Float64Array = np.array([image_size.width - 1, image_size.height - 1], dtype=np.float64)
        if bool(((coordinates < 0.0) | (coordinates > upper)).any()):
            raise ValueError(
                f"points must lie in [0, {image_size.width - 1}] x [0, {image_size.height - 1}]. "
                + f"got {coordinates.min(axis=0).tolist()} to {coordinates.max(axis=0).tolist()}"
            )
        return coordinates
