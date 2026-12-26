from dataclasses import dataclass

import torch

from .configuration import TapNextConfiguration


@dataclass(frozen=True, eq=False)
class RecurrentState:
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
    def zeros(cls, configuration: TapNextConfiguration, query_count: int) -> "RecurrentState":
        """
        Build the state before the first frame.

        Parameters
        ----------
        configuration : TapNextConfiguration
            Configuration of the checkpoint.
        query_count : int
            Number of queries.

        Returns
        -------
        RecurrentState
            All-zero state.
        """
        recurrent, convolution = cls._zero_tokens(configuration, configuration.patch_count)
        query_recurrent, query_convolution = cls._zero_tokens(configuration, query_count)
        return cls(recurrent, convolution, query_recurrent, query_convolution)

    def with_new_queries(self, configuration: TapNextConfiguration, query_count: int) -> "RecurrentState":
        """
        Append zero states of new queries.

        Parameters
        ----------
        configuration : TapNextConfiguration
            Configuration of the checkpoint.
        query_count : int
            Number of new queries.

        Returns
        -------
        RecurrentState
            The state with ``query_count`` more query rows, all zeros.
        """
        recurrent, convolution = self._zero_tokens(configuration, query_count)
        return RecurrentState(
            self.video_recurrent_state,
            self.video_convolution_state,
            torch.cat([self.query_recurrent_state, recurrent.to(self.query_recurrent_state)]),
            torch.cat([self.query_convolution_state, convolution.to(self.query_convolution_state)]),
        )

    @staticmethod
    def _zero_tokens(configuration: TapNextConfiguration, token_count: int) -> tuple[torch.Tensor, torch.Tensor]:
        depth, history, width = configuration.depth, configuration.convolution_history, configuration.lru_width
        return torch.zeros(token_count, depth, width), torch.zeros(token_count, depth, history, width)
