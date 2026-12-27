from typing import ClassVar

import torch

from ..model_runtimes import ModelRuntimes
from .recurrent_state import TapNextRecurrentState


class TapNextModelRuntimes(ModelRuntimes):
    """
    The two models of a TAPNext checkpoint with the calls the tracking logic makes of them.

    Attributes
    ----------
    STEP : str
        Role of the model tracking on one frame with explicit recurrent state.
    CERTAINTY : str
        Role of the model giving the probability mass of the coordinate head near each track.
    """

    STEP: ClassVar[str] = "step"
    CERTAINTY: ClassVar[str] = "certainty"

    def advance(
        self,
        frame: torch.Tensor,
        query_points: torch.Tensor,
        frame_index: int,
        state: TapNextRecurrentState,
        is_certainty_weighted: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, TapNextRecurrentState]:
        """
        Track the queries on the next frame.

        Parameters
        ----------
        frame : torch.Tensor
            RGB values in ``[-1, 1]`` at the model size, shape (3, H, W).
        query_points : torch.Tensor
            ``[t, y, x]`` of each query, ``t`` its absolute frame index and ``(y, x)`` model coordinates, shape
            (Q, 3).
        frame_index : int
            Index of the frame since the recurrence started; 0 resets it.
        state : TapNextRecurrentState
            State after the previous frame, zeros before frame 0.
        is_certainty_weighted : bool
            Whether the scores are weighted by how concentrated the coordinate head is around each track, which runs the
            certainty model too.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor, TapNextRecurrentState]
            ``(x, y)`` model coordinates (Q, 2) and visibility scores in ``[0, 1]`` (Q,), on the CPU in float32, and the
            state after the frame.
        """
        outputs: dict[str, torch.Tensor] = self.runtimes[self.STEP].run_tensors(
            {
                "frame": frame,
                "query_points": query_points,
                "frame_index": torch.tensor(frame_index, dtype=torch.int64),
                "video_recurrent_state": state.video_recurrent_state,
                "video_convolution_state": state.video_convolution_state,
                "query_recurrent_state": state.query_recurrent_state,
                "query_convolution_state": state.query_convolution_state,
            }
        )
        next_state: TapNextRecurrentState = TapNextRecurrentState(
            video_recurrent_state=outputs["next_video_recurrent_state"],
            video_convolution_state=outputs["next_video_convolution_state"],
            query_recurrent_state=outputs["next_query_recurrent_state"],
            query_convolution_state=outputs["next_query_convolution_state"],
        )
        tracks: torch.Tensor = outputs["tracks"]
        scores: torch.Tensor = torch.sigmoid(outputs["visible_logits"].float())
        if is_certainty_weighted:
            certainty: torch.Tensor = self.runtimes[self.CERTAINTY].run_tensors(
                {"tracks": tracks, "track_logits": outputs["track_logits"]}
            )["certainty"]
            scores = scores * certainty.float()
        return tracks.float().cpu().flip(-1), scores.cpu(), next_state
