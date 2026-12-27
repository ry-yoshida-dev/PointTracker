from abc import ABC, abstractmethod

from ..frames import VideoFrames
from ..queries import QueryPoints
from .estimate import TrackEstimate


class VideoTrackingModel(ABC):
    """
    Tracks points through a whole video at once: the contract every backend fulfils for offline sessions.

    Attributes
    ----------
    default_visibility_threshold : float
        Visibility score in ``[0, 1]`` from which a point counts as visible, as the model's authors use it.
    """

    default_visibility_threshold: float

    @abstractmethod
    def track(self, frames: VideoFrames, queries: QueryPoints, is_bidirectional: bool) -> TrackEstimate:
        """
        Track points through every frame of a video.

        Parameters
        ----------
        frames : VideoFrames
            Frames of the video.
        queries : QueryPoints
            Points with their query frames, all within the video and on the frames.
        is_bidirectional : bool
            Whether the frames before each query frame must be tracked too; a model may estimate them anyway.

        Returns
        -------
        TrackEstimate
            Estimate of every point, in query order, on every frame from frame 0.
        """
