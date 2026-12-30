from abc import ABC, abstractmethod
from typing import ClassVar

from image_container import ImageBatch

from ..queries import QueryPoints
from .estimate import TrackEstimate


class OfflineTrackingModel(ABC):
    """
    Tracks points through a whole video at once: the contract every backend fulfils for offline tracking.

    Attributes
    ----------
    default_visibility_threshold : float
        Visibility score in ``[0, 1]`` from which a point counts as visible, as the model's authors use it.
    is_motion_estimated : bool
        Whether the estimates have motion scores, telling points that move in the world from those that
        only the camera moves.
    """

    default_visibility_threshold: float
    is_motion_estimated: ClassVar[bool] = False

    @abstractmethod
    def track(self, frames: ImageBatch, queries: QueryPoints, is_bidirectional: bool) -> TrackEstimate:
        """
        Track points through every frame of a video.

        Parameters
        ----------
        frames : ImageBatch
            RGB frames of the video, all of one size.
        queries : QueryPoints
            Points with their query frames, all within the video and on the frames.
        is_bidirectional : bool
            Whether the frames before each query frame must be tracked too; a model may estimate them anyway.

        Returns
        -------
        TrackEstimate
            Estimate of every point, in query order, on every frame from frame 0.
        """
