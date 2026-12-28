from abc import ABC, abstractmethod

from array_type import Float64Array
from image_tools import ImageSize


class PointSelector(ABC):
    """
    Selects the points to track on one frame.

    A selector only says where the points lie on the frame it is given with: offline sessions take it with the index of
    the frame (``TrackingSession.add_points``) and streams with the frame itself (``TrackingStream.push``), so every
    selector serves both. Subclass it to select points in other ways, e.g. at detected keypoints.

    Coordinates are pixel coordinates of the frame: ``(0, 0)`` is the center of the top-left pixel and
    ``(width - 1, height - 1)`` the center of the bottom-right pixel.
    """

    @abstractmethod
    def resolve(self, image_size: ImageSize) -> Float64Array:
        """
        Compute the points on a frame of the given size.

        Parameters
        ----------
        image_size : ImageSize
            Size of the frame.

        Returns
        -------
        Float64Array
            ``(x, y)`` pixel coordinates of each point, shape (N, 2); may be empty.

        Raises
        ------
        ValueError
            If the selector does not fit a frame of this size.
        """
