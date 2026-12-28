from abc import ABC, abstractmethod

from array_type import Float64Array
from image_container import ImageBatch

from .estimate import TrackEstimate


class OnlineTrackingModel(ABC):
    """
    Tracks points through one video frame by frame: the contract a backend fulfils for online tracking.

    It holds the points added so far and what the model keeps of past frames, so each video has its own.

    Points are numbered in the order they were added. A model may need later frames before it settles the positions
    on a frame; ``track`` then returns the frames settled so far, which may be none, and ``finish`` the rest.
    """

    @abstractmethod
    def track(self, frame: ImageBatch, new_coordinates: Float64Array) -> TrackEstimate:
        """
        Add the next frame and the points queried on it.

        Parameters
        ----------
        frame : ImageBatch
            The RGB frame, a batch of one, of the size of every frame of the video.
        new_coordinates : Float64Array
            ``(x, y)`` pixel coordinates of the points queried on this frame, shape (M, 2); may be empty.

        Returns
        -------
        TrackEstimate
            Estimates of every point added so far on the frames settled by this frame, consecutive after the frames
            returned before; zero frames when none is settled yet.
        """

    @abstractmethod
    def finish(self) -> TrackEstimate:
        """
        Settle the frames still waiting for later frames, at the end of the video.

        Returns
        -------
        TrackEstimate
            Estimates of every point on the remaining frames; zero frames when every frame is settled.
        """
