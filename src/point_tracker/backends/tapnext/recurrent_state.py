from dataclasses import dataclass

import torch

from .checkpoint_configuration import TapNextCheckpointConfiguration


@dataclass(frozen=True, eq=False)
class TapNextRecurrentState:
    """
    Recurrent state TAPNext carries from one frame to the next, tokens first.

    Attributes
    ----------
    video_recurrent_state : torch.Tensor
        Recurrent states of the video tokens, shape (P, depth, lru_width).
    video_convolution_state : torch.Tensor
        Temporal convolution inputs of the video tokens, shape (P, depth, history, lru_width).
    query_recurrent_state : torch.Tensor
        Recurrent states of the query tokens, shape (Q, depth, lru_width).
    query_convolution_state : torch.Tensor
        Temporal convolution inputs of the query tokens, shape (Q, depth, history, lru_width).
    """

    video_recurrent_state: torch.Tensor
    video_convolution_state: torch.Tensor
    query_recurrent_state: torch.Tensor
    query_convolution_state: torch.Tensor

    @classmethod
    def zeros(cls, configuration: TapNextCheckpointConfiguration, query_count: int) -> "TapNextRecurrentState":
        """
        Build the state before the first frame.

        Parameters
        ----------
        configuration : TapNextCheckpointConfiguration
            Configuration of the checkpoint.
        query_count : int
            Number of queries.

        Returns
        -------
        TapNextRecurrentState
            All-zero state.
        """
        recurrent, convolution = cls._zero_tokens(configuration, configuration.patch_count)
        query_recurrent, query_convolution = cls._zero_tokens(configuration, query_count)
        return cls(recurrent, convolution, query_recurrent, query_convolution)

    def with_new_queries(self, query_count: int) -> "TapNextRecurrentState":
        """
        Append zero states of new queries.

        Parameters
        ----------
        query_count : int
            Number of new queries.

        Returns
        -------
        TapNextRecurrentState
            The state with ``query_count`` more query rows, all zeros.
        """
        recurrent, convolution = self.query_recurrent_state, self.query_convolution_state
        return TapNextRecurrentState(
            self.video_recurrent_state,
            self.video_convolution_state,
            torch.cat([recurrent, recurrent.new_zeros(query_count, *recurrent.shape[1:])]),
            torch.cat([convolution, convolution.new_zeros(query_count, *convolution.shape[1:])]),
        )

    @staticmethod
    def _zero_tokens(
        configuration: TapNextCheckpointConfiguration, token_count: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        depth, history, width = configuration.depth, configuration.convolution_history, configuration.lru_width
        return torch.zeros(token_count, depth, width), torch.zeros(token_count, depth, history, width)
