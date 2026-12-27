from dataclasses import dataclass

import torch
from inference_engine import GraphRuntime

from ..tapir_logits import TapirLogits
from .checkpoint_configuration import CausalTapirCheckpointConfiguration
from .history import CausalTapirPointHistory
from .tensor_name import CausalTapirTensorName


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

    query_encoder: GraphRuntime
    step: GraphRuntime

    def start(
        self, configuration: CausalTapirCheckpointConfiguration, frame: torch.Tensor, points: torch.Tensor
    ) -> CausalTapirPointHistory:
        """
        Start the history of points queried on a frame.

        Parameters
        ----------
        configuration : CausalTapirCheckpointConfiguration
            Configuration of the checkpoint.
        frame : torch.Tensor
            RGB values in ``[-1, 1]`` at the model size, shape (3, H, W).
        points : torch.Tensor
            ``(y, x)`` model coordinates of the points, shape (N, 2).

        Returns
        -------
        CausalTapirPointHistory
            Query features of the points with zero histories.
        """
        query_points: torch.Tensor = torch.cat([points.new_zeros(points.shape[0], 1), points], dim=1)
        outputs: dict[str, torch.Tensor] = self.query_encoder.run_tensors(
            {CausalTapirTensorName.FRAMES: frame[None], CausalTapirTensorName.QUERY_POINTS: query_points}
        )
        return CausalTapirPointHistory.started(
            configuration,
            outputs[CausalTapirTensorName.LOW_RESOLUTION_QUERY_FEATURES].float().cpu(),
            outputs[CausalTapirTensorName.HIGH_RESOLUTION_QUERY_FEATURES].float().cpu(),
        )

    def track(
        self, frame: torch.Tensor, history: CausalTapirPointHistory
    ) -> tuple[TapirLogits, CausalTapirPointHistory]:
        """
        Track points on the next frame.

        Parameters
        ----------
        frame : torch.Tensor
            RGB values in ``[-1, 1]`` at the model size, shape (3, H, W).
        history : CausalTapirPointHistory
            History of the points.

        Returns
        -------
        tuple[TapirLogits, CausalTapirPointHistory]
            Tracks of the points on the frame, with one frame each, and their next history.
        """
        outputs: dict[str, torch.Tensor] = self.step.run_tensors(
            {
                CausalTapirTensorName.FRAME: frame,
                CausalTapirTensorName.LOW_RESOLUTION_QUERY_FEATURES: history.low_resolution_query_features,
                CausalTapirTensorName.HIGH_RESOLUTION_QUERY_FEATURES: history.high_resolution_query_features,
                CausalTapirTensorName.INPUT_HISTORY: history.input_history,
                CausalTapirTensorName.HIDDEN_HISTORY: history.hidden_history,
            }
        )
        logits: TapirLogits = TapirLogits(
            tracks=outputs[CausalTapirTensorName.TRACKS].float().cpu()[:, None],
            occlusion_logits=outputs[CausalTapirTensorName.OCCLUSION_LOGITS].float().cpu()[:, None],
            expected_distance_logits=outputs[CausalTapirTensorName.EXPECTED_DISTANCE_LOGITS].float().cpu()[:, None],
        )
        next_history: CausalTapirPointHistory = CausalTapirPointHistory(
            history.low_resolution_query_features,
            history.high_resolution_query_features,
            outputs[CausalTapirTensorName.NEXT_INPUT_HISTORY].float().cpu(),
            outputs[CausalTapirTensorName.NEXT_HIDDEN_HISTORY].float().cpu(),
        )
        return logits, next_history
