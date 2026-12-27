from dataclasses import dataclass

import numpy as np
from array_type import Float64Array, Int64Array


@dataclass(frozen=True, eq=False)
class QueryPoints:
    """
    Points to track, each given on the frame it is queried on.

    Attributes
    ----------
    frame_indices : Int64Array
        Frame of each point, shape (N,).
    coordinates : Float64Array
        ``(x, y)`` pixel coordinates of each point on its frame, shape (N, 2).

    Raises
    ------
    ValueError
        If the shapes disagree, a frame index is negative or a coordinate is not finite.
    """

    frame_indices: Int64Array
    coordinates: Float64Array

    def __post_init__(self) -> None:
        point_count: int = int(self.frame_indices.shape[0]) if self.frame_indices.ndim == 1 else -1
        if point_count < 0 or self.coordinates.shape != (point_count, 2):
            raise ValueError(
                f"frame_indices must have shape (N,) and coordinates (N, 2). got {self.frame_indices.shape} and "
                + f"{self.coordinates.shape}"
            )
        if bool((self.frame_indices < 0).any()):
            raise ValueError("frame_indices must not be negative.")
        if not bool(np.isfinite(self.coordinates).all()):
            raise ValueError("coordinates must be finite.")

    @classmethod
    def on_frame(cls, frame_index: int, coordinates: Float64Array) -> "QueryPoints":
        """
        Build the queries of points all on one frame.

        Parameters
        ----------
        frame_index : int
            Frame of every point.
        coordinates : Float64Array
            ``(x, y)`` pixel coordinates, shape (N, 2).

        Returns
        -------
        QueryPoints
            Queries of the points.
        """
        return cls(
            frame_indices=np.full((coordinates.shape[0],), frame_index, dtype=np.int64),
            coordinates=coordinates.astype(np.float64, copy=False),
        )

    def __len__(self) -> int:
        """
        Count the points.

        Returns
        -------
        int
            Point count.
        """
        return int(self.frame_indices.shape[0])

    def take(self, indices: Int64Array) -> "QueryPoints":
        """
        Keep some points.

        Parameters
        ----------
        indices : Int64Array
            Positions of the points to keep, in the order to keep them.

        Returns
        -------
        QueryPoints
            The selected points.
        """
        return QueryPoints(frame_indices=self.frame_indices[indices], coordinates=self.coordinates[indices])

    def reversed(self, frame_count: int) -> "QueryPoints":
        """
        Give the same points on a video of ``frame_count`` frames played backward.

        Parameters
        ----------
        frame_count : int
            Frames of the video.

        Returns
        -------
        QueryPoints
            The points with frame ``t`` renumbered ``frame_count - 1 - t``.

        Raises
        ------
        ValueError
            If a point lies on a frame at or after ``frame_count``.
        """
        if len(self) and int(self.frame_indices.max()) >= frame_count:
            raise ValueError(f"frame_indices must be below {frame_count}. got {int(self.frame_indices.max())}")
        return QueryPoints(frame_indices=frame_count - 1 - self.frame_indices, coordinates=self.coordinates)

    @staticmethod
    def concatenate(parts: "list[QueryPoints]") -> "QueryPoints":
        """
        Join queries in order.

        Parameters
        ----------
        parts : list[QueryPoints]
            Queries to join.

        Returns
        -------
        QueryPoints
            Every point of ``parts`` in order; empty if there is none.
        """
        if not parts:
            return QueryPoints(frame_indices=np.zeros((0,), dtype=np.int64), coordinates=np.zeros((0, 2)))
        return QueryPoints(
            frame_indices=np.concatenate([part.frame_indices for part in parts]),
            coordinates=np.concatenate([part.coordinates for part in parts]),
        )
