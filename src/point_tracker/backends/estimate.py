import itertools
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from array_type import BoolArray, Float64Array, Int64Array

from ..queries import QueryPoints


@dataclass(frozen=True, eq=False)
class TrackEstimate:
    """
    Positions, visibility and optionally motion of points on consecutive frames, as a tracking model estimates them.

    Attributes
    ----------
    first_frame_index : int
        Index of the first frame in the video.
    coordinates : Float64Array
        ``(x, y)`` pixel coordinates of each point on each frame, shape (F, N, 2); NaN where a point is not tracked.
    visibility_scores : Float64Array
        Probability that each point is visible on each frame, in ``[0, 1]``, shape (F, N); 0 where it is not
        tracked.
    motion_scores : Float64Array | None, optional
        Probability that each point has moved in the world since its query frame, in ``[0, 1]``, shape (F, N); 0 where
        it is not tracked, None when the model does not estimate it.

    Raises
    ------
    ValueError
        If the first frame index is negative, the shapes disagree or a score lies outside ``[0, 1]``.
    """

    first_frame_index: int
    coordinates: Float64Array
    visibility_scores: Float64Array
    motion_scores: Float64Array | None = None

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
        if self.motion_scores is None:
            return
        if self.motion_scores.shape != self.coordinates.shape[:2]:
            raise ValueError(
                f"motion_scores must have shape {self.coordinates.shape[:2]}. got {self.motion_scores.shape}"
            )
        if bool(((self.motion_scores < 0.0) | (self.motion_scores > 1.0)).any()):
            raise ValueError("motion_scores must be in [0, 1].")

    @classmethod
    def untracked(
        cls, first_frame_index: int, frame_count: int, point_count: int, *, is_motion_estimated: bool = False
    ) -> "TrackEstimate":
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
        is_motion_estimated : bool, optional
            Whether the model estimates motion, so that the estimate has motion scores.

        Returns
        -------
        TrackEstimate
            NaN coordinates and zero scores.
        """
        return cls(
            first_frame_index=first_frame_index,
            coordinates=np.full((frame_count, point_count, 2), np.nan),
            visibility_scores=np.zeros((frame_count, point_count)),
            motion_scores=np.zeros((frame_count, point_count)) if is_motion_estimated else None,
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
            If the estimates are not consecutive, one holds more than ``point_count`` points, or only some have motion
            scores.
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
        motion_parts: list[Float64Array] = [part.motion_scores for part in parts if part.motion_scores is not None]
        if len(motion_parts) not in (0, len(parts)):
            raise ValueError("either every estimate or none must have motion scores.")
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
            visibility_scores=cls._joined_scores([part.visibility_scores for part in parts], point_count),
            motion_scores=cls._joined_scores(motion_parts, point_count) if motion_parts else None,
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
        self, queries: QueryPoints, track_reversed: Callable[[QueryPoints], "TrackEstimate"]
    ) -> "TrackEstimate":
        """
        Replace the frames before each query frame, tracked forward only, by tracking the reversed video.

        Parameters
        ----------
        queries : QueryPoints
            Points of this estimate, which starts at frame 0 of the video.
        track_reversed : Callable[[QueryPoints], TrackEstimate]
            Tracks points forward through the reversed video; called with those queried after the first frame, if any.

        Returns
        -------
        TrackEstimate
            Estimate with every frame of every point.

        Raises
        ------
        ValueError
            If only one of both estimates has motion scores.
        """
        columns: Int64Array = np.flatnonzero(queries.frame_indices > 0).astype(np.int64)
        if not len(columns):
            return self
        late: QueryPoints = queries.take(columns)
        backward: TrackEstimate = track_reversed(late.reversed(self.frame_count))
        is_before: BoolArray = np.arange(self.frame_count)[:, None] < late.frame_indices[None, :]
        coordinates: Float64Array = self.coordinates.copy()
        scores: Float64Array = self.visibility_scores.copy()
        coordinates[:, columns] = np.where(is_before[..., None], backward.coordinates[::-1], coordinates[:, columns])
        scores[:, columns] = np.where(is_before, backward.visibility_scores[::-1], scores[:, columns])
        if (self.motion_scores is None) != (backward.motion_scores is None):
            raise ValueError("either both estimates or none must have motion scores.")
        motion_scores: Float64Array | None = None
        if self.motion_scores is not None and backward.motion_scores is not None:
            motion_scores = self.motion_scores.copy()
            motion_scores[:, columns] = np.where(is_before, backward.motion_scores[::-1], motion_scores[:, columns])
        return TrackEstimate(
            first_frame_index=self.first_frame_index,
            coordinates=coordinates,
            visibility_scores=scores,
            motion_scores=motion_scores,
        )

    @staticmethod
    def _joined_scores(parts: Sequence[Float64Array], point_count: int) -> Float64Array:
        return np.concatenate([np.pad(part, ((0, 0), (0, point_count - part.shape[1]))) for part in parts])
