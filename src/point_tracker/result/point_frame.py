from dataclasses import dataclass

import numpy as np
from array_type import BoolArray, Float64Array, Int64Array
from geometry import Points2D

from ..image_size import ImageSize


@dataclass(frozen=True, eq=False)
class PointFrame:
    """
    Positions of every tracked point on one frame.

    Attributes
    ----------
    frame_index : int
        Index of the frame in the video or stream.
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

    Raises
    ------
    ValueError
        If the frame index is negative or the array shapes disagree.
    """

    frame_index: int
    point_ids: Int64Array
    coordinates: Float64Array
    visibility_scores: Float64Array
    is_visible: BoolArray
    image_size: ImageSize

    def __post_init__(self) -> None:
        if self.frame_index < 0:
            raise ValueError(f"frame_index must not be negative. got {self.frame_index}")
        point_count: int = int(self.point_ids.shape[0]) if self.point_ids.ndim == 1 else -1
        if point_count < 0 or self.coordinates.shape != (point_count, 2):
            raise ValueError(
                f"point_ids must have shape (N,) and coordinates (N, 2). got {self.point_ids.shape} and "
                + f"{self.coordinates.shape}"
            )
        if self.visibility_scores.shape != (point_count,) or self.is_visible.shape != (point_count,):
            raise ValueError(
                f"visibility_scores and is_visible must have shape ({point_count},). got "
                + f"{self.visibility_scores.shape} and {self.is_visible.shape}"
            )

    def __len__(self) -> int:
        """
        Count the points.

        Returns
        -------
        int
            Point count.
        """
        return int(self.point_ids.shape[0])

    def to_points(self, is_visible_only: bool = True) -> Points2D:
        """
        Positions of the points as ``geometry.Points2D``.

        Parameters
        ----------
        is_visible_only : bool, optional
            Whether to keep only the visible points; otherwise every tracked point, without the untracked ones.

        Returns
        -------
        Points2D
            ``(x, y)`` pixel coordinates in point order, shape (M, 2).
        """
        is_kept: BoolArray = self.is_visible if is_visible_only else ~np.isnan(self.coordinates).any(axis=1)
        return Points2D(value=self.coordinates[is_kept])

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
