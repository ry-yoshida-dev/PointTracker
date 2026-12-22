from dataclasses import dataclass
from typing import ClassVar

import torch
from inference_engine import GraphRuntime

from .recurrent_state import RecurrentState
from .step_output import StepOutput


@dataclass(frozen=True, eq=False)
class TapNextGraphRuntimes:
    """
    The two TAPNext graphs, run by any runtime, with the calls the tracking logic makes of them.

    Attributes
    ----------
    step : GraphRuntime
        One frame of tracking with explicit recurrent state.
    certainty : GraphRuntime
        Probability mass of the coordinate head near each track.
    """

    STEP_ROLE: ClassVar[str] = "step"
    CERTAINTY_ROLE: ClassVar[str] = "certainty"

    step: GraphRuntime
    certainty: GraphRuntime

    def advance(
        self, frame: torch.Tensor, query_points: torch.Tensor, frame_index: int, state: RecurrentState
    ) -> tuple[StepOutput, RecurrentState]:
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
        state : RecurrentState
            State after the previous frame, zeros before frame 0.

        Returns
        -------
        tuple[StepOutput, RecurrentState]
            Predictions on the frame and the state after it.
        """
        outputs: dict[str, torch.Tensor] = self.step.run_tensors(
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
        prediction: StepOutput = StepOutput(
            tracks=outputs["tracks"],
            track_logits=outputs["track_logits"],
            visible_logits=outputs["visible_logits"],
        )
        next_state: RecurrentState = RecurrentState(
            video_recurrent_state=outputs["next_video_recurrent_state"],
            video_convolution_state=outputs["next_video_convolution_state"],
            query_recurrent_state=outputs["next_query_recurrent_state"],
            query_convolution_state=outputs["next_query_convolution_state"],
        )
        return prediction, next_state

    def certainty_of(self, prediction: StepOutput) -> torch.Tensor:
        """
        Measure how concentrated the coordinate head is around each track.

        Parameters
        ----------
        prediction : StepOutput
            Predictions on one frame.

        Returns
        -------
        torch.Tensor
            Certainty in ``[0, 1]``, shape (Q,).
        """
        return self.certainty.run_tensors({"tracks": prediction.tracks, "track_logits": prediction.track_logits})[
            "certainty"
        ]
