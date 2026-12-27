from dataclasses import dataclass
from typing import ClassVar

import torch

from .checkpoint_configuration import CausalTapirCheckpointConfiguration


@dataclass(frozen=True, eq=False)
class CausalTapirPointHistory:
    """
    What causal TAPIR keeps of each point between frames, points first.

    Attributes
    ----------
    low_resolution_query_features : torch.Tensor
        Query features of every level, shape (N, L, 256).
    high_resolution_query_features : torch.Tensor
        Query features of every level, shape (N, L, 128).
    input_history : torch.Tensor
        Inputs of the first causal convolution of every refinement step and mixer block over the last frames, shape
        (N, J, B, 2, hidden).
    hidden_history : torch.Tensor
        Inputs of the second causal convolution, shape (N, J, B, 2, 4 * hidden).
    """

    HISTORY_LENGTH: ClassVar[int] = 2

    low_resolution_query_features: torch.Tensor
    high_resolution_query_features: torch.Tensor
    input_history: torch.Tensor
    hidden_history: torch.Tensor

    @classmethod
    def started(
        cls,
        configuration: CausalTapirCheckpointConfiguration,
        low_resolution_query_features: torch.Tensor,
        high_resolution_query_features: torch.Tensor,
    ) -> "CausalTapirPointHistory":
        """
        Build the history of points that have seen no frame yet.

        Parameters
        ----------
        configuration : CausalTapirCheckpointConfiguration
            Configuration of the checkpoint.
        low_resolution_query_features : torch.Tensor
            Query features of the points, shape (N, L, 256).
        high_resolution_query_features : torch.Tensor
            Query features of the points, shape (N, L, 128).

        Returns
        -------
        CausalTapirPointHistory
            The query features with zero convolution histories.
        """
        shape: tuple[int, ...] = (
            low_resolution_query_features.shape[0],
            configuration.refinement_step_count,
            configuration.block_count,
            cls.HISTORY_LENGTH,
        )
        return cls(
            low_resolution_query_features=low_resolution_query_features,
            high_resolution_query_features=high_resolution_query_features,
            input_history=torch.zeros(*shape, configuration.hidden_dimension),
            hidden_history=torch.zeros(*shape, 4 * configuration.hidden_dimension),
        )

    @property
    def point_count(self) -> int:
        """
        Number of points.

        Returns
        -------
        int
            Point count N.
        """
        return int(self.input_history.shape[0])

    def rows(self, start: int, stop: int) -> "CausalTapirPointHistory":
        """
        Take the history of consecutive points.

        Parameters
        ----------
        start : int
            First point.
        stop : int
            Point after the last.

        Returns
        -------
        CausalTapirPointHistory
            History of points ``start`` to ``stop - 1``.
        """
        return CausalTapirPointHistory(
            self.low_resolution_query_features[start:stop],
            self.high_resolution_query_features[start:stop],
            self.input_history[start:stop],
            self.hidden_history[start:stop],
        )

    @staticmethod
    def concatenate(histories: "list[CausalTapirPointHistory]") -> "CausalTapirPointHistory":
        """
        Join histories of consecutive points.

        Parameters
        ----------
        histories : list[CausalTapirPointHistory]
            Histories in point order; at least one.

        Returns
        -------
        CausalTapirPointHistory
            History of every point.

        Raises
        ------
        ValueError
            If there is no history.
        """
        if not histories:
            raise ValueError("there must be at least one history.")
        return CausalTapirPointHistory(
            torch.cat([history.low_resolution_query_features for history in histories]),
            torch.cat([history.high_resolution_query_features for history in histories]),
            torch.cat([history.input_history for history in histories]),
            torch.cat([history.hidden_history for history in histories]),
        )
