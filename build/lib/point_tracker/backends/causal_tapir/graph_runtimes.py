from dataclasses import dataclass
from typing import ClassVar

import torch
from inference_engine import GraphRuntime

from ..tapir.logits import TapirLogits
from .configuration import CausalTapirConfiguration
from .history import CausalHistory


@dataclass(frozen=True, eq=False)
class CausalTapirGraphRuntimes:
    """
    The two causal TAPIR graphs, run by any runtime, with the calls the tracking logic makes of them.

    Attributes
    ----------
    query_encoder : GraphRuntime
        Frames and queries to the query features of every level.
    step : GraphRuntime
        One frame of tracking with explicit causal history.
    """

    QUERY_ENCODER_ROLE: ClassVar[str] = "query_encoder"
    STEP_ROLE: ClassVar[str] = "step"

    query_encoder: GraphRuntime
    step: GraphRuntime

    def start(
        self, configuration: CausalTapirConfiguration, frame: torch.Tensor, points: torch.Tensor
    ) -> CausalHistory:
        """
        Start the history of points queried on a frame.

        Parameters
        ----------
        configuration : CausalTapirConfiguration
            Configuration of the checkpoint.
        frame : torch.Tensor
            RGB values in ``[-1, 1]`` at the model size, shape (3, H, W).
        points : torch.Tensor
            ``(y, x)`` model coordinates of the points, shape (N, 2).

        Returns
        -------
        CausalHistory
            Query features of the points with zero histories.
        """
        query_points: torch.Tensor = torch.cat([points.new_zeros(points.shape[0], 1), points], dim=1)
        outputs: dict[str, torch.Tensor] = self.query_encoder.run_tensors(
            {"frames": frame[None], "query_points": query_points}
        )
        return CausalHistory.started(
            configuration,
            outputs["low_resolution_query_features"].float().cpu(),
            outputs["high_resolution_query_features"].float().cpu(),
        )

    def track(self, frame: torch.Tensor, history: CausalHistory) -> tuple[TapirLogits, CausalHistory]:
        """
        Track points on the next frame.

        Parameters
        ----------
        frame : torch.Tensor
            RGB values in ``[-1, 1]`` at the model size, shape (3, H, W).
        history : CausalHistory
            History of the points.

        Returns
        -------
        tuple[TapirLogits, CausalHistory]
            Tracks of the points on the frame, with one frame each, and their next history.
        """
        outputs: dict[str, torch.Tensor] = self.step.run_tensors(
            {
                "frame": frame,
                "low_resolution_query_features": history.low_resolution_query_features,
                "high_resolution_query_features": history.high_resolution_query_features,
                "input_history": history.input_history,
                "hidden_history": history.hidden_history,
            }
        )
        logits: TapirLogits = TapirLogits(
            tracks=outputs["tracks"].float().cpu()[:, None],
            occlusion_logits=outputs["occlusion_logits"].float().cpu()[:, None],
            expected_distance_logits=outputs["expected_distance_logits"].float().cpu()[:, None],
        )
        next_history: CausalHistory = CausalHistory(
            history.low_resolution_query_features,
            history.high_resolution_query_features,
            outputs["next_input_history"].float().cpu(),
            outputs["next_hidden_history"].float().cpu(),
        )
        return logits, next_history
