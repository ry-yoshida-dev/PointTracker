from abc import ABC, abstractmethod

from .stream_tracking_state import StreamTrackingState


class StreamTrackingModel(ABC):
    """
    Tracks points through frames that arrive one by one: the contract of backends able to stream.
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
    def start(self) -> StreamTrackingState:
        """
        Open the state of a new stream.

        Returns
        -------
        StreamTrackingState
            State without frames and points.
        """
