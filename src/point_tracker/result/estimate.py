import itertools
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from array_type import BoolArray, Float64Array, Int64Array


@dataclass(frozen=True, eq=False)
class TrackEstimate:
    """
    Positions and visibility of points on consecutive frames, as a tracking model estimates them.

    Attributes
    ----------
    first_frame_index : int
        Index of the first frame in the video or stream.
    coordinates : Float64Array
        ``(x, y)`` pixel coordinates of each point on each frame, shape (F, N, 2); NaN where a point is not tracked.
    visibility_scores : Float64Array
        Probability that each point is visible on each frame, in ``[0, 1]``, shape (F, N); 0 where it is not
        tracked.

    Raises
    ------
    ValueError
        If the first frame index is negative, the shapes disagree or a score lies outside ``[0, 1]``.
    """

    first_frame_index: int
    coordinates: Float64Array
    visibility_scores: Float64Array

    def __post_init__(self) -> None:
        if self.first_frame_index < 0:
            raise ValueError(f"first_frame_index must not be negative. got {self.first_frame_index}")
        if self.coordinates.ndim != 3 or self.coordinates.shape[2] != 2:
            raise ValueError(f"coordinates must have shape (F, N, 2). got {self.coordinates.shape}")
        if self.visibility_scores.shape != self.coordinates.shape[:2]:
            raise ValueError(
                f"visibility_scores must have shape {self.coordinates.shape[:2]}. got {self.visibility_scores.shape}"
            )
        if bool(((self.visibility_scores < 0.0) | (self.visibility_scores > 1.0)).any()):
            raise ValueError("visibility_scores must be in [0, 1].")

    @classmethod
    def untracked(cls, first_frame_index: int, frame_count: int, point_count: int) -> "TrackEstimate":
        """
        Build an estimate without any position.

        Parameters
        ----------
        first_frame_index : int
            Index of the first frame.
        frame_count : int
            Number of frames.
        point_count : int
            Number of points.

        Returns
        -------
        TrackEstimate
            NaN coordinates and zero scores.
        """
        return cls(
            first_frame_index=first_frame_index,
            coordinates=np.full((frame_count, point_count, 2), np.nan),
            visibility_scores=np.zeros((frame_count, point_count)),
        )

    @classmethod
    def concatenate(
        cls, estimates: Sequence["TrackEstimate"], first_frame_index: int, point_count: int
    ) -> "TrackEstimate":
        """
        Join estimates of consecutive frames, giving points missing from an estimate no position.

        Parameters
        ----------
        estimates : Sequence[TrackEstimate]
            Estimates in frame order, each starting where the previous non-empty one ends; empty ones are skipped.
        first_frame_index : int
            First frame index of the result when no estimate has a frame.
        point_count : int
            Points of the result; estimates holding fewer points lack the last ones.

        Returns
        -------
        TrackEstimate
            Every frame of the estimates.

        Raises
        ------
        ValueError
            If the estimates are not consecutive or one holds more than ``point_count`` points.
        """
        parts: list[TrackEstimate] = [estimate for estimate in estimates if estimate.frame_count]
        if not parts:
            return cls.untracked(first_frame_index, 0, point_count)
        for previous, estimate in itertools.pairwise(parts):
            if estimate.first_frame_index != previous.first_frame_index + previous.frame_count:
                raise ValueError(
                    f"estimates must be consecutive. got frame {estimate.first_frame_index} after "
                    + f"{previous.first_frame_index + previous.frame_count - 1}"
                )
        if max(estimate.point_count for estimate in parts) > point_count:
            raise ValueError(f"an estimate holds more than {point_count} points.")
        return cls(
            first_frame_index=parts[0].first_frame_index,
            coordinates=np.concatenate(
                [
                    np.pad(
                        part.coordinates, ((0, 0), (0, point_count - part.point_count), (0, 0)), constant_values=np.nan
                    )
                    for part in parts
                ]
            ),
            visibility_scores=np.concatenate(
                [np.pad(part.visibility_scores, ((0, 0), (0, point_count - part.point_count))) for part in parts]
            ),
        )

    @property
    def frame_count(self) -> int:
        """
        Number of frames.

        Returns
        -------
        int
            Frame count F.
        """
        return int(self.coordinates.shape[0])

    @property
    def point_count(self) -> int:
        """
        Number of points.

        Returns
        -------
        int
            Point count N.
        """
        return int(self.coordinates.shape[1])

    def is_visible(self, visibility_threshold: float) -> BoolArray:
        """
        Decide which points are visible on each frame.

        Parameters
        ----------
        visibility_threshold : float
            Score from which a tracked point counts as visible.

        Returns
        -------
        BoolArray
            Whether each point is tracked and scores at least ``visibility_threshold`` on each frame, shape (F, N).
        """
        return (self.visibility_scores >= visibility_threshold) & ~np.isnan(self.coordinates).any(axis=2)

    def with_backward(
        self, backward: "TrackEstimate", columns: Int64Array, query_frame_indices: Int64Array
    ) -> "TrackEstimate":
        """
        Take the frames before the query frames of some points from a run over the reversed video.

        Parameters
        ----------
        backward : TrackEstimate
            Estimate of the points of ``columns`` over the reversed frames of this estimate, shape (F, M).
        columns : Int64Array
            Point of this estimate each point of ``backward`` is, shape (M,).
        query_frame_indices : Int64Array
            Query frame of each point of ``columns``, counted in this estimate, shape (M,).

        Returns
        -------
        TrackEstimate
            This estimate with the frames before each query frame of ``columns`` taken from ``backward``.

        Raises
        ------
        ValueError
            If ``backward`` does not cover the frames and points it replaces.
        """
        if (backward.frame_count, backward.point_count, len(query_frame_indices)) != (
            self.frame_count,
            len(columns),
            len(columns),
        ):
            raise ValueError(
                f"backward must cover {self.frame_count} frames of {len(columns)} points. got "
                + f"{backward.frame_count} frames of {backward.point_count} points"
            )
        is_before: BoolArray = np.arange(self.frame_count)[:, None] < query_frame_indices[None, :]
        coordinates: Float64Array = self.coordinates.copy()
        scores: Float64Array = self.visibility_scores.copy()
        coordinates[:, columns] = np.where(is_before[..., None], backward.coordinates[::-1], coordinates[:, columns])
        scores[:, columns] = np.where(is_before, backward.visibility_scores[::-1], scores[:, columns])
        return TrackEstimate(
            first_frame_index=self.first_frame_index, coordinates=coordinates, visibility_scores=scores
        )
