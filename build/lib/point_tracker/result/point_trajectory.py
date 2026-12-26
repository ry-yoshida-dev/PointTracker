from dataclasses import dataclass

import numpy as np
from array_type import BoolArray, Float64Array
from geometry import Points2D


@dataclass(frozen=True, eq=False)
class PointTrajectory:
    """
    Positions of one point on every frame of a video.

    Attributes
    ----------
    point_id : int
        Identifier of the point.
    query_frame_index : int
        Frame the point was queried on.
    coordinates : Float64Array
        ``(x, y)`` pixel coordinates on each frame, shape (T, 2); NaN where the point is not tracked.
    visibility_scores : Float64Array
        Probability that the point is visible on each frame, shape (T,).
    is_visible : BoolArray
        Whether the point is visible on each frame, shape (T,).

    Raises
    ------
    ValueError
        If the array shapes disagree or the query frame lies outside the video.
    """

    point_id: int
    query_frame_index: int
    coordinates: Float64Array
    visibility_scores: Float64Array
    is_visible: BoolArray

    def __post_init__(self) -> None:
        if self.coordinates.ndim != 2 or self.coordinates.shape[1] != 2:
            raise ValueError(f"coordinates must have shape (T, 2). got {self.coordinates.shape}")
        frame_count: int = int(self.coordinates.shape[0])
        if self.visibility_scores.shape != (frame_count,) or self.is_visible.shape != (frame_count,):
            raise ValueError(
                f"visibility_scores and is_visible must have shape ({frame_count},). got "
                + f"{self.visibility_scores.shape} and {self.is_visible.shape}"
            )
        if not 0 <= self.query_frame_index < frame_count:
            raise ValueError(f"query_frame_index must be in [0, {frame_count}). got {self.query_frame_index}")

    def __len__(self) -> int:
        """
        Count the frames.

        Returns
        -------
        int
            Frame count.
        """
        return int(self.coordinates.shape[0])

    def to_points(self, is_visible_only: bool = True) -> Points2D:
        """
        Positions of the point along the video as ``geometry.Points2D``.

        Parameters
        ----------
        is_visible_only : bool, optional
            Whether to keep only the frames where the point is visible; otherwise every frame it is tracked on.

        Returns
        -------
        Points2D
            ``(x, y)`` pixel coordinates in temporal order, shape (M, 2).
        """
        is_kept: BoolArray = self.is_visible if is_visible_only else ~np.isnan(self.coordinates).any(axis=1)
        return Points2D(value=self.coordinates[is_kept])
