from dataclasses import dataclass

import numpy as np
from array_type import BoolArray, Float64Array, Int64Array
from image_tools import ImageSize

from .positions import PointPositions


@dataclass(frozen=True, eq=False)
class PointFrame(PointPositions):
    """
    Positions of every tracked point on one frame.

    Attributes
    ----------
    frame_index : int
        Index of the frame in the video.
    point_ids : Int64Array
        Identifiers of the points, shape (N,).
    coordinates : Float64Array
        ``(x, y)`` pixel coordinates of each point, shape (N, 2); NaN where a point is not tracked on the frame
        (before its query frame when tracking forward only).
    visibility_scores : Float64Array
        Probability that each point is visible, in ``[0, 1]``, shape (N,); 0 where it is not tracked.
    is_visible : BoolArray
        Whether each point is visible: its score reaches the visibility threshold of the tracker, shape (N,).
    image_size : ImageSize
        Size of the frame.
    motion_scores : Float64Array | None, optional
        Probability that each point has moved in the world since its query frame, in ``[0, 1]``, shape (N,); 0 where it
        is not tracked, None when the model does not estimate it.

    Raises
    ------
    ValueError
        If the frame index is negative, the array shapes disagree or a motion score lies outside ``[0, 1]``.
    """

    frame_index: int
    point_ids: Int64Array
    coordinates: Float64Array
    visibility_scores: Float64Array
    is_visible: BoolArray
    image_size: ImageSize
    motion_scores: Float64Array | None = None

    def __post_init__(self) -> None:
        if self.frame_index < 0:
            raise ValueError(f"frame_index must not be negative. got {self.frame_index}")
        point_count: int = int(self.point_ids.shape[0]) if self.point_ids.ndim == 1 else -1
        if point_count < 0 or self.coordinates.shape != (point_count, 2):
            raise ValueError(
                f"point_ids must have shape (N,) and coordinates (N, 2). got {self.point_ids.shape} and "
                + f"{self.coordinates.shape}"
            )
        self._require_one_visibility_per_position(point_count)
        self._require_valid_motion_scores()

    def __len__(self) -> int:
        """
        Count the points.

        Returns
        -------
        int
            Point count.
        """
        return int(self.point_ids.shape[0])

    def visible(self) -> "PointFrame":
        """
        Keep the visible points.

        Returns
        -------
        PointFrame
            Points whose ``is_visible`` holds.
        """
        return self.select(self.is_visible)

    def select(self, is_kept: BoolArray) -> "PointFrame":
        """
        Keep some points.

        Parameters
        ----------
        is_kept : BoolArray
            Whether to keep each point, shape (N,).

        Returns
        -------
        PointFrame
            The kept points in their order.

        Raises
        ------
        ValueError
            If ``is_kept`` does not have shape (N,).
        """
        if is_kept.shape != self.point_ids.shape:
            raise ValueError(f"is_kept must have shape {self.point_ids.shape}. got {is_kept.shape}")
        return PointFrame(
            frame_index=self.frame_index,
            point_ids=self.point_ids[is_kept],
            coordinates=self.coordinates[is_kept],
            visibility_scores=self.visibility_scores[is_kept],
            is_visible=self.is_visible[is_kept],
            image_size=self.image_size,
            motion_scores=None if self.motion_scores is None else self.motion_scores[is_kept],
        )

    def __repr__(self) -> str:
        """
        Summary without the arrays.

        Returns
        -------
        str
            Frame index, point count and visible count.
        """
        return (
            f"{self.__class__.__name__}(frame_index={self.frame_index}, points={len(self)}, "
            + f"visible={int(np.count_nonzero(self.is_visible))})"
        )
