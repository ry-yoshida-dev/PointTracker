from ..stream_model import StreamTrackingModel
from ..stream_state import StreamTrackingState
from .checkpoint_configuration import TapNextCheckpointConfiguration
from .graph_runtimes import TapNextGraphRuntimes
from .stream_state import TapNextStreamTrackingState


class TapNextStreamTrackingModel(StreamTrackingModel):
    """
    Starts streams of a TAPNext checkpoint.
    """

    def __init__(
        self,
        graphs: TapNextGraphRuntimes,
        configuration: TapNextCheckpointConfiguration,
        is_certainty_weighted: bool,
    ) -> None:
        """
        Run a TAPNext checkpoint on its graphs.

        Parameters
        ----------
        graphs : TapNextGraphRuntimes
            Graphs of the checkpoint.
        configuration : TapNextCheckpointConfiguration
            Configuration of the checkpoint.
        is_certainty_weighted : bool
            Whether visibility scores are weighted by the certainty of the coordinate head.
        """
        self._graphs: TapNextGraphRuntimes = graphs
        self._configuration: TapNextCheckpointConfiguration = configuration
        self._is_certainty_weighted: bool = is_certainty_weighted

    @property
    def default_visibility_threshold(self) -> float:
        """
        Score from which the authors count a point as visible.

        Returns
        -------
        float
            0.5, i.e. a positive visibility logit.
        """
        return TapNextCheckpointConfiguration.VISIBILITY_THRESHOLD

    def start(self) -> StreamTrackingState:
        """
        Open the state of a new stream.

        Returns
        -------
        StreamTrackingState
            State without frames and points.
        """
        return TapNextStreamTrackingState(self._graphs, self._configuration, self._is_certainty_weighted)
