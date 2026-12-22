from collections.abc import Sequence

import torch

from .configuration import TapNextConfiguration
from .graph_runtimes import TapNextGraphRuntimes
from .recurrent_state import RecurrentState


class Recurrence:
    """
    One run of TAPNext over consecutive frames: its queries and the recurrent state between frames.

    Frames are counted from the start of the run; a query is given the index of its frame in the run, and the step
    feeds it as unknown before that frame, as a point on it and as masked after it, so it is tracked from its frame
    on. Queries added during a run start from a zero state.
    """

    def __init__(
        self, graphs: TapNextGraphRuntimes, configuration: TapNextConfiguration, is_certainty_weighted: bool
    ) -> None:
        """
        Start a run without frames and queries.

        Parameters
        ----------
        graphs : TapNextGraphRuntimes
            Graphs of the checkpoint.
        configuration : TapNextConfiguration
            Configuration of the checkpoint.
        is_certainty_weighted : bool
            Whether visibility scores are weighted by the certainty of the coordinate head.
        """
        self._graphs: TapNextGraphRuntimes = graphs
        self._configuration: TapNextConfiguration = configuration
        self._is_certainty_weighted: bool = is_certainty_weighted
        self._query_points: torch.Tensor = torch.zeros(0, 3)
        self._state: RecurrentState = RecurrentState.zeros(configuration, 0)
        self._frame_count: int = 0

    @property
    def frame_count(self) -> int:
        """
        Frames run so far.

        Returns
        -------
        int
            Frame count.
        """
        return self._frame_count

    @property
    def query_count(self) -> int:
        """
        Queries of the run.

        Returns
        -------
        int
            Query count.
        """
        return int(self._query_points.shape[0])

    def add(self, query_points: torch.Tensor) -> None:
        """
        Add queries.

        Parameters
        ----------
        query_points : torch.Tensor
            ``[t, y, x]`` of each query, ``t`` the index of its frame in the run and ``(y, x)`` model coordinates,
            shape (M, 3).
        """
        if not query_points.shape[0]:
            return
        self._query_points = torch.cat([self._query_points, query_points.float()])
        self._state = self._state.with_new_queries(self._configuration, int(query_points.shape[0]))

    def advance(self, frame: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Track every query on the next frame.

        Parameters
        ----------
        frame : torch.Tensor
            RGB values in ``[-1, 1]`` at the model size, shape (3, H, W).

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            ``(x, y)`` model coordinates (Q, 2) and visibility scores in ``[0, 1]`` (Q,), on the CPU in float32.
        """
        prediction, self._state = self._graphs.advance(frame, self._query_points, self._frame_count, self._state)
        self._frame_count += 1
        scores: torch.Tensor = torch.sigmoid(prediction.visible_logits.float())
        if self._is_certainty_weighted:
            scores = scores * self._graphs.certainty_of(prediction).float()
        return prediction.tracks.float().cpu().flip(-1), scores.cpu()

    def run(self, frames: Sequence[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Track every query on consecutive frames.

        Parameters
        ----------
        frames : Sequence[torch.Tensor]
            RGB values of each frame in ``[-1, 1]`` at the model size, shape (3, H, W); at least one.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            ``(x, y)`` model coordinates (F, Q, 2) and visibility scores (F, Q).

        Raises
        ------
        ValueError
            If there is no frame.
        """
        if not frames:
            raise ValueError("there must be at least one frame.")
        steps: list[tuple[torch.Tensor, torch.Tensor]] = [self.advance(frame) for frame in frames]
        return torch.stack([step[0] for step in steps]), torch.stack([step[1] for step in steps])
