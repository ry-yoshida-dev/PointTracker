from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import numpy as np
from array_type import BoolArray, Float64Array, Int64Array
from image_tools import ImageSize

from .frame import PointFrame
from .motion_scored import MotionScored
from .trajectory import PointTrajectory


@dataclass(frozen=True, eq=False)
class PointTracks(MotionScored):
    """
    Tracks of points through every frame of a video.

    Attributes
    ----------
    point_ids : Int64Array
        Identifiers of the points, shape (N,).
    query_frame_indices : Int64Array
        Frame each point was queried on, shape (N,).
    coordinates : Float64Array
        ``(x, y)`` pixel coordinates of each point on each frame, shape (T, N, 2); NaN where a point is not tracked.
    visibility_scores : Float64Array
        Probability that each point is visible on each frame, in ``[0, 1]``, shape (T, N); 0 where it is not
        tracked.
    is_visible : BoolArray
        Whether each point is visible on each frame, shape (T, N); false where it is not tracked.
    image_size : ImageSize
        Size of the frames.
    motion_scores : Float64Array | None, optional
        Probability that each point has moved in the world since its query frame, in ``[0, 1]``, shape (T, N); 0 where
        it is not tracked, None when the model does not estimate it.

    Raises
    ------
    ValueError
        If the array shapes disagree, point identifiers repeat, a query frame lies outside the video, a score lies
        outside ``[0, 1]`` or a point is visible without coordinates.
    """

    point_ids: Int64Array
    query_frame_indices: Int64Array
    coordinates: Float64Array
    visibility_scores: Float64Array
    is_visible: BoolArray
    image_size: ImageSize
    motion_scores: Float64Array | None = None

    def __post_init__(self) -> None:
        if self.coordinates.ndim != 3 or self.coordinates.shape[2] != 2:
            raise ValueError(f"coordinates must have shape (T, N, 2). got {self.coordinates.shape}")
        frame_count, point_count = int(self.coordinates.shape[0]), int(self.coordinates.shape[1])
        if self.point_ids.shape != (point_count,) or self.query_frame_indices.shape != (point_count,):
            raise ValueError(
                f"point_ids and query_frame_indices must have shape ({point_count},). got {self.point_ids.shape} "
                + f"and {self.query_frame_indices.shape}"
            )
        if self.visibility_scores.shape != (frame_count, point_count) or self.is_visible.shape != (
            frame_count,
            point_count,
        ):
            raise ValueError(
                f"visibility_scores and is_visible must have shape ({frame_count}, {point_count}). got "
                + f"{self.visibility_scores.shape} and {self.is_visible.shape}"
            )
        if len(np.unique(self.point_ids)) != point_count:
            raise ValueError("point_ids must be unique.")
        if bool(((self.query_frame_indices < 0) | (self.query_frame_indices >= frame_count)).any()):
            raise ValueError(f"query_frame_indices must be in [0, {frame_count}).")
        if bool(((self.visibility_scores < 0.0) | (self.visibility_scores > 1.0)).any()):
            raise ValueError("visibility_scores must be in [0, 1].")
        if bool((self.is_visible & np.isnan(self.coordinates).any(axis=2)).any()):
            raise ValueError("a visible point must have coordinates.")
        self._require_valid_motion_scores()

    @property
    def frame_count(self) -> int:
        """
        Number of frames.

        Returns
        -------
        int
            Frame count T.
        """
        return int(self.coordinates.shape[0])

    def __len__(self) -> int:
        """
        Count the points.

        Returns
        -------
        int
            Point count N.
        """
        return int(self.point_ids.shape[0])

    def __iter__(self) -> Iterator[PointFrame]:
        """
        Iterate over the frames.

        Yields
        ------
        PointFrame
            Positions of every point on each frame, in temporal order.
        """
        for frame_index in range(self.frame_count):
            yield self.frame(frame_index)

    def frame(self, frame_index: int) -> PointFrame:
        """
        Positions of every point on one frame.

        Parameters
        ----------
        frame_index : int
            Index of the frame.

        Returns
        -------
        PointFrame
            Points on the frame.

        Raises
        ------
        IndexError
            If the frame index is out of range.
        """
        if not 0 <= frame_index < self.frame_count:
            raise IndexError(f"frame_index must be in [0, {self.frame_count}). got {frame_index}")
        return PointFrame(
            frame_index=frame_index,
            point_ids=self.point_ids,
            coordinates=self.coordinates[frame_index],
            visibility_scores=self.visibility_scores[frame_index],
            is_visible=self.is_visible[frame_index],
            image_size=self.image_size,
            motion_scores=None if self.motion_scores is None else self.motion_scores[frame_index],
        )

    def trajectory(self, point_id: int) -> PointTrajectory:
        """
        Positions of one point on every frame.

        Parameters
        ----------
        point_id : int
            Identifier of the point.

        Returns
        -------
        PointTrajectory
            Track of the point.

        Raises
        ------
        KeyError
            If no point has ``point_id``.
        """
        positions: Int64Array = np.flatnonzero(self.point_ids == point_id).astype(np.int64)
        if not len(positions):
            raise KeyError(f"point {point_id} is not tracked.")
        index: int = int(positions[0])
        return PointTrajectory(
            point_id=point_id,
            query_frame_index=int(self.query_frame_indices[index]),
            coordinates=self.coordinates[:, index],
            visibility_scores=self.visibility_scores[:, index],
            is_visible=self.is_visible[:, index],
            motion_scores=None if self.motion_scores is None else self.motion_scores[:, index],
        )

    def select(self, point_ids: Int64Array) -> "PointTracks":
        """
        Keep some points.

        Parameters
        ----------
        point_ids : Int64Array
            Identifiers of the points to keep, each once, in the order to keep them.

        Returns
        -------
        PointTracks
            Tracks of the selected points.

        Raises
        ------
        KeyError
            If an identifier is not tracked.
        ValueError
            If an identifier repeats.
        """
        if len(np.unique(point_ids)) != len(point_ids):
            raise ValueError(f"point_ids must not repeat. got {point_ids.tolist()}")
        is_missing: BoolArray = ~np.isin(point_ids, self.point_ids)
        if bool(is_missing.any()):
            raise KeyError(f"every point must be tracked. missing {point_ids[is_missing].tolist()}")
        order: Int64Array = np.argsort(self.point_ids).astype(np.int64)
        indices: Int64Array = order[np.searchsorted(self.point_ids, point_ids, sorter=order)]
        return PointTracks(
            point_ids=self.point_ids[indices],
            query_frame_indices=self.query_frame_indices[indices],
            coordinates=self.coordinates[:, indices],
            visibility_scores=self.visibility_scores[:, indices],
            is_visible=self.is_visible[:, indices],
            image_size=self.image_size,
            motion_scores=None if self.motion_scores is None else self.motion_scores[:, indices],
        )

    @classmethod
    def from_frames(cls, frames: Sequence[PointFrame], query_frame_indices: Int64Array) -> "PointTracks":
        """
        Gather the frames an online tracker returned into tracks.

        An online tracker settles frames holding the points added so far, so earlier frames may hold fewer points than
        later ones; the missing points get no position there.

        Parameters
        ----------
        frames : Sequence[PointFrame]
            Frames 0, 1, ... in order, e.g. every frame ``OnlinePointTracker.track`` and
            ``finish`` returned.
        query_frame_indices : Int64Array
            Frame each point of the last frame was queried on, e.g. ``OnlinePointTracker.query_frame_indices``.

        Returns
        -------
        PointTracks
            Tracks of the points of the last frame.

        Raises
        ------
        ValueError
            If there is no frame, the frames are not numbered from 0 in order, or the point identifiers of a frame
            are not the first identifiers of the last frame, or only some frames have motion scores.
        """
        if not frames:
            raise ValueError("there must be at least one frame.")
        frame_indices: list[int] = [frame.frame_index for frame in frames]
        if frame_indices != list(range(len(frames))):
            raise ValueError(f"frames must be numbered from 0 in order. got {frame_indices}")
        point_ids: Int64Array = frames[-1].point_ids
        point_count: int = len(point_ids)
        coordinates: Float64Array = np.full((len(frames), point_count, 2), np.nan)
        scores: Float64Array = np.zeros((len(frames), point_count))
        is_visible: BoolArray = np.zeros((len(frames), point_count), dtype=np.bool_)
        motion_scores: Float64Array | None = (
            None if frames[-1].motion_scores is None else np.zeros((len(frames), point_count))
        )
        for frame in frames:
            count: int = len(frame)
            if not np.array_equal(frame.point_ids, point_ids[:count]):
                raise ValueError(f"frame {frame.frame_index} holds other points than the last frame.")
            coordinates[frame.frame_index, :count] = frame.coordinates
            scores[frame.frame_index, :count] = frame.visibility_scores
            is_visible[frame.frame_index, :count] = frame.is_visible
            if (frame.motion_scores is None) != (motion_scores is None):
                raise ValueError("either every frame or none must have motion scores.")
            if motion_scores is not None and frame.motion_scores is not None:
                motion_scores[frame.frame_index, :count] = frame.motion_scores
        return cls(
            point_ids=point_ids,
            query_frame_indices=query_frame_indices,
            coordinates=coordinates,
            visibility_scores=scores,
            is_visible=is_visible,
            image_size=frames[-1].image_size,
            motion_scores=motion_scores,
        )

    def __repr__(self) -> str:
        """
        Summary without the arrays.

        Returns
        -------
        str
            Frame and point counts and frame size.
        """
        return (
            f"{self.__class__.__name__}(frames={self.frame_count}, points={len(self)}, "
            + f"image_size=({self.image_size.width}, {self.image_size.height}))"
        )
