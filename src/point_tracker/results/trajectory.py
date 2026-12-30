from dataclasses import dataclass

from array_type import BoolArray, Float64Array

from .positions import PointPositions


@dataclass(frozen=True, eq=False)
class PointTrajectory(PointPositions):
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
    motion_scores : Float64Array | None, optional
        Probability that the point has moved in the world since its query frame, in ``[0, 1]``, shape (T,);
        0 where it is not tracked, None when the model does not estimate it.

    Raises
    ------
    ValueError
        If the array shapes disagree, a motion score lies outside ``[0, 1]`` or the query frame lies outside the video.
    """

    point_id: int
    query_frame_index: int
    coordinates: Float64Array
    visibility_scores: Float64Array
    is_visible: BoolArray
    motion_scores: Float64Array | None = None

    def __post_init__(self) -> None:
        if self.coordinates.ndim != 2 or self.coordinates.shape[1] != 2:
            raise ValueError(f"coordinates must have shape (T, 2). got {self.coordinates.shape}")
        frame_count: int = int(self.coordinates.shape[0])
        self._require_one_visibility_per_position(frame_count)
        self._require_valid_motion_scores()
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
