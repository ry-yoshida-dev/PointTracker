from ..stream_model import StreamTrackingModel
from ..stream_state import StreamTrackingState
from .checkpoint_configuration import CoTracker3CheckpointConfiguration
from .graph_runtimes import CoTracker3GraphRuntimes
from .stream_state import CoTracker3StreamTrackingState


class CoTracker3StreamTrackingModel(StreamTrackingModel):
    """
    Online CoTracker3: opens streams sliding windows of the online checkpoint over the frames.
    """

    def __init__(
        self, graphs: CoTracker3GraphRuntimes, configuration: CoTracker3CheckpointConfiguration, support_grid_size: int
    ) -> None:
        """
        Run the online checkpoint on its graphs.

        Parameters
        ----------
        graphs : CoTracker3GraphRuntimes
            Graphs of the online checkpoint.
        configuration : CoTracker3CheckpointConfiguration
            Configuration of the checkpoint.
        support_grid_size : int
            Side of the grid of context points tracked from the first frame; 0 adds none.
        """
        self._graphs: CoTracker3GraphRuntimes = graphs
        self._configuration: CoTracker3CheckpointConfiguration = configuration
        self._support_grid_size: int = support_grid_size

    @property
    def default_visibility_threshold(self) -> float:
        """
        Product of visibility and confidence probabilities from which the authors count a point as visible.

        Returns
        -------
        float
            0.6.
        """
        return CoTracker3StreamTrackingState.VISIBILITY_THRESHOLD

    def start(self) -> StreamTrackingState:
        """
        Open a stream.

        Returns
        -------
        StreamTrackingState
            Empty stream state.
        """
        return CoTracker3StreamTrackingState(self._graphs, self._configuration, self._support_grid_size)
