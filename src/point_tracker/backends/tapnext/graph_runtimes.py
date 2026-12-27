from dataclasses import dataclass

import torch
from inference_engine import GraphRuntime

from .recurrent_state import TapNextRecurrentState
from .step_prediction import TapNextStepPrediction
from .tensor_name import TapNextTensorName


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

    step: GraphRuntime
    certainty: GraphRuntime

    def advance(
        self, frame: torch.Tensor, query_points: torch.Tensor, frame_index: int, state: TapNextRecurrentState
    ) -> tuple[TapNextStepPrediction, TapNextRecurrentState]:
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

        Returns
        -------
        tuple[TapNextStepPrediction, TapNextRecurrentState]
            Predictions on the frame and the state after it.
        """
        outputs: dict[str, torch.Tensor] = self.step.run_tensors(
            {
                TapNextTensorName.FRAME: frame,
                TapNextTensorName.QUERY_POINTS: query_points,
                TapNextTensorName.FRAME_INDEX: torch.tensor(frame_index, dtype=torch.int64),
                TapNextTensorName.VIDEO_RECURRENT_STATE: state.video_recurrent_state,
                TapNextTensorName.VIDEO_CONVOLUTION_STATE: state.video_convolution_state,
                TapNextTensorName.QUERY_RECURRENT_STATE: state.query_recurrent_state,
                TapNextTensorName.QUERY_CONVOLUTION_STATE: state.query_convolution_state,
            }
        )
        prediction: TapNextStepPrediction = TapNextStepPrediction(
            tracks=outputs[TapNextTensorName.TRACKS],
            track_logits=outputs[TapNextTensorName.TRACK_LOGITS],
            visible_logits=outputs[TapNextTensorName.VISIBLE_LOGITS],
        )
        next_state: TapNextRecurrentState = TapNextRecurrentState(
            video_recurrent_state=outputs[TapNextTensorName.NEXT_VIDEO_RECURRENT_STATE],
            video_convolution_state=outputs[TapNextTensorName.NEXT_VIDEO_CONVOLUTION_STATE],
            query_recurrent_state=outputs[TapNextTensorName.NEXT_QUERY_RECURRENT_STATE],
            query_convolution_state=outputs[TapNextTensorName.NEXT_QUERY_CONVOLUTION_STATE],
        )
        return prediction, next_state

    def certainty_of(self, prediction: TapNextStepPrediction) -> torch.Tensor:
        """
        Measure how concentrated the coordinate head is around each track.

        Parameters
        ----------
        prediction : TapNextStepPrediction
            Predictions on one frame.

        Returns
        -------
        torch.Tensor
            Certainty in ``[0, 1]``, shape (Q,).
        """
        return self.certainty.run_tensors(
            {TapNextTensorName.TRACKS: prediction.tracks, TapNextTensorName.TRACK_LOGITS: prediction.track_logits}
        )[TapNextTensorName.CERTAINTY]
