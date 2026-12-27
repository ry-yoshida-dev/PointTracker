from ..stream_model import StreamTrackingModel
from ..stream_state import StreamTrackingState
from .checkpoint_configuration import CausalTapirCheckpointConfiguration
from .graph_runtimes import CausalTapirGraphRuntimes
from .stream_state import CausalTapirStreamTrackingState


class CausalTapirStreamTrackingModel(StreamTrackingModel):
    """
    Starts streams of the causal BootsTAPIR checkpoint.
    """

    def __init__(
        self,
        graphs: CausalTapirGraphRuntimes,
        configuration: CausalTapirCheckpointConfiguration,
        point_batch_size: int,
    ) -> None:
        """
        Run the causal checkpoint on its graphs.

        Parameters
        ----------
        graphs : CausalTapirGraphRuntimes
            Graphs of the checkpoint.
        configuration : CausalTapirCheckpointConfiguration
            Configuration of the checkpoint.
        point_batch_size : int
            Points per call of the step.
        """
        self._graphs: CausalTapirGraphRuntimes = graphs
        self._configuration: CausalTapirCheckpointConfiguration = configuration
        self._point_batch_size: int = point_batch_size

    @property
    def default_visibility_threshold(self) -> float:
        """
        Visibility probability from which the authors count a point as visible.

        Returns
        -------
        float
            0.5.
        """
        return CausalTapirStreamTrackingState.VISIBILITY_THRESHOLD

    def start(self) -> StreamTrackingState:
        """
        Open the state of a new stream.

        Returns
        -------
        StreamTrackingState
            State without frames and points.
        """
        return CausalTapirStreamTrackingState(self._graphs, self._configuration, self._point_batch_size)
