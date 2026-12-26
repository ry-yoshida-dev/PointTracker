from ...image_size import ImageSize
from ..stream_tracking_model import StreamTrackingModel
from ..stream_tracking_state import StreamTrackingState
from .configuration import AllTrackerConfiguration
from .graph_runtimes import AllTrackerGraphRuntimes
from .stream_tracking_state import AllTrackerStreamTrackingState


class AllTrackerStreamTrackingModel(StreamTrackingModel):
    """
    Starts streams of an AllTracker checkpoint.
    """

    def __init__(
        self, graphs: AllTrackerGraphRuntimes, configuration: AllTrackerConfiguration, model_size: ImageSize | None
    ) -> None:
        """
        Run an AllTracker checkpoint on its graphs.

        Parameters
        ----------
        graphs : AllTrackerGraphRuntimes
            Graphs of the checkpoint.
        configuration : AllTrackerConfiguration
            Configuration of the checkpoint.
        model_size : ImageSize | None
            Size frames are resized to; ``None`` follows the authors' demo.
        """
        self._graphs: AllTrackerGraphRuntimes = graphs
        self._configuration: AllTrackerConfiguration = configuration
        self._model_size: ImageSize | None = model_size

    @property
    def default_visibility_threshold(self) -> float:
        """
        Score from which the authors' evaluation counts a point as visible.

        Returns
        -------
        float
            0.6.
        """
        return AllTrackerConfiguration.VISIBILITY_THRESHOLD

    def start(self) -> StreamTrackingState:
        """
        Open the state of a new stream.

        Returns
        -------
        StreamTrackingState
            State without frames and points.
        """
        return AllTrackerStreamTrackingState(self._graphs, self._configuration, self._model_size)
