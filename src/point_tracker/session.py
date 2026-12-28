import numpy as np
from array_type import BoolArray, Float64Array, Int64Array
from image_container import ChannelOrder, ImageBatch
from image_tools import ImageSize

from .backends import TrackEstimate, VideoTrackingModel
from .queries import PointSelector, QueryPoints
from .results import PointTracks


class TrackingSession:
    """
    Points tracked through one whole video.

    Points are added on any frame with ``add_points``, which numbers them with identifiers unique within the session,
    then tracked together with ``track``. Models that track points jointly (CoTracker3) use every point of the
    session as context for the others.
    """

    def __init__(self, model: VideoTrackingModel, frames: ImageBatch, visibility_threshold: float) -> None:
        """
        Open a session over a video.

        Parameters
        ----------
        model : VideoTrackingModel
            Model tracking the video.
        frames : ImageBatch
            RGB frames of the video, all of one size.
        visibility_threshold : float
            Score from which a point counts as visible.

        Raises
        ------
        ValueError
            If there is no frame, the frames differ in size or they are not RGB.
        """
        if not len(frames):
            raise ValueError("a video needs at least one frame.")
        if frames.is_padded:
            raise ValueError(f"every frame must have the same size. got {np.unique(frames.sizes, axis=0).tolist()}")
        if frames.channel_order is not ChannelOrder.RGB:
            raise ValueError(f"frames must be RGB. got {frames.channel_order}")
        self._model: VideoTrackingModel = model
        self._frames: ImageBatch = frames
        self._visibility_threshold: float = visibility_threshold
        self._point_ids: list[int] = []
        self._queries: list[QueryPoints] = []
        self._next_point_id: int = 0

    @property
    def frames(self) -> ImageBatch:
        """
        Frames of the video.

        Returns
        -------
        ImageBatch
            RGB frames, all of one size.
        """
        return self._frames

    @property
    def frame_count(self) -> int:
        """
        Number of frames of the video.

        Returns
        -------
        int
            Frame count.
        """
        return len(self._frames)

    @property
    def image_size(self) -> ImageSize:
        """
        Size of the frames.

        Returns
        -------
        ImageSize
            Frame size.
        """
        return ImageSize(width=self._frames.sizes.item(0, 0), height=self._frames.sizes.item(0, 1))

    @property
    def point_ids(self) -> Int64Array:
        """
        Identifiers of the points, in the order they were added.

        Returns
        -------
        Int64Array
            Point identifiers, shape (N,).
        """
        return np.array(self._point_ids, dtype=np.int64)

    def add_points(self, frame_index: int, selector: PointSelector) -> Int64Array:
        """
        Add the points a selector gives on one frame.

        Parameters
        ----------
        frame_index : int
            Index of the frame the points are selected on.
        selector : PointSelector
            Points to track.

        Returns
        -------
        Int64Array
            Identifiers given to the new points, in the order of the selector; empty if it selects none.

        Raises
        ------
        ValueError
            If the frame index is out of range or the selector does not fit the frames.
        """
        if not 0 <= frame_index < self.frame_count:
            raise ValueError(f"frame_index must be in [0, {self.frame_count}). got {frame_index}")
        coordinates: Float64Array = selector.resolve(self.image_size)
        new_ids: Int64Array = np.arange(self._next_point_id, self._next_point_id + len(coordinates), dtype=np.int64)
        self._next_point_id += len(coordinates)
        self._point_ids.extend(int(point_id) for point_id in new_ids)
        self._queries.append(QueryPoints.on_frame(frame_index, coordinates))
        return new_ids

    def remove_points(self, point_ids: Int64Array) -> None:
        """
        Stop tracking some points.

        Parameters
        ----------
        point_ids : Int64Array
            Identifiers of the points to remove.

        Raises
        ------
        KeyError
            If an identifier is not in the session.
        """
        missing: Int64Array = np.setdiff1d(point_ids, self.point_ids)
        if len(missing):
            raise KeyError(f"points {missing.tolist()} are not in the session.")
        is_kept: BoolArray = ~np.isin(self.point_ids, point_ids)
        queries: QueryPoints = QueryPoints.concatenate(self._queries).take(np.flatnonzero(is_kept).astype(np.int64))
        self._point_ids = [point_id for point_id, keep in zip(self._point_ids, is_kept, strict=True) if keep]
        self._queries = [queries]

    def clear(self) -> None:
        """
        Remove every point; identifiers keep counting from where they were.
        """
        self._point_ids.clear()
        self._queries.clear()

    def track(self, is_bidirectional: bool = True) -> PointTracks:
        """
        Track every point of the session through the video.

        Parameters
        ----------
        is_bidirectional : bool, optional
            Whether each point is tracked on every frame; False leaves the frames before its query frame without a
            position.

        Returns
        -------
        PointTracks
            Tracks of every point in the order of ``point_ids``.
        """
        queries: QueryPoints = QueryPoints.concatenate(self._queries)
        estimate: TrackEstimate = (
            self._model.track(self._frames, queries, is_bidirectional)
            if len(queries)
            else TrackEstimate.untracked(0, self.frame_count, 0)
        )
        coordinates: Float64Array = estimate.coordinates.astype(np.float64, copy=True)
        scores: Float64Array = estimate.visibility_scores.astype(np.float64, copy=True)
        is_visible: BoolArray = estimate.is_visible(self._visibility_threshold)
        if not is_bidirectional:
            is_before: BoolArray = np.arange(self.frame_count, dtype=np.int64)[:, None] < queries.frame_indices[None, :]
            coordinates[is_before] = np.nan
            scores[is_before] = 0.0
            is_visible[is_before] = False
        return PointTracks(
            point_ids=self.point_ids,
            query_frame_indices=queries.frame_indices,
            coordinates=coordinates,
            visibility_scores=scores,
            is_visible=is_visible,
            image_size=self.image_size,
        )
