from abc import ABC, abstractmethod

from ..direction import TrackingDirection
from ..frames import VideoFrames
from ..queries import QueryPoints
from ..result import TrackEstimate


class VideoTrackingModel(ABC):
    """
    Tracks points through a whole video at once: the contract every backend fulfils for offline sessions.
    """

    @property
    @abstractmethod
    def default_visibility_threshold(self) -> float:
        """
        Visibility score from which a point counts as visible, as the model's authors use it.

        Returns
        -------
        float
            Threshold in ``[0, 1]``.
        """

    @abstractmethod
    def track(self, frames: VideoFrames, queries: QueryPoints, direction: TrackingDirection) -> TrackEstimate:
        """
        Track points through every frame of a video.

        Parameters
        ----------
        frames : VideoFrames
            Frames of the video.
        queries : QueryPoints
            Points with their query frames, all within the video and on the frames.
        direction : TrackingDirection
            Frames each point must be tracked on; a model may estimate more frames than requested.

        Returns
        -------
        TrackEstimate
            Estimate of every point, in query order, on every frame from frame 0.
        """
