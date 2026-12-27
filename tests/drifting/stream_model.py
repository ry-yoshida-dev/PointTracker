from point_tracker import (
    StreamTrackingModel,
    StreamTrackingState,
)

from .stream_state import DelayedDriftingState


class DelayedDriftingModel(StreamTrackingModel):
    """Streaming model opening ``DelayedDriftingState`` states."""

    def __init__(self, delay: int) -> None:
        self._delay: int = delay

    @property
    def default_visibility_threshold(self) -> float:
        return 0.5

    def start(self) -> StreamTrackingState:
        return DelayedDriftingState(self._delay)
