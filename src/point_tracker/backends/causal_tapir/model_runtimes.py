from typing import ClassVar

import torch

from ..model_runtimes import ModelRuntimes
from ..tapir_logits import TapirLogits
from .checkpoint_configuration import CausalTapirCheckpointConfiguration
from .history import CausalTapirPointHistory


class CausalTapirModelRuntimes(ModelRuntimes):
    """
    The two models of a causal TAPIR checkpoint with the calls the tracking logic makes of them.

    Attributes
    ----------
    QUERY_ENCODER : str
        Role of the model from frames and queries to the query features of every level.
    STEP : str
        Role of the model tracking on one frame with explicit causal history.
    """

    QUERY_ENCODER: ClassVar[str] = "query_encoder"
    STEP: ClassVar[str] = "step"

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
        outputs: dict[str, torch.Tensor] = self.runtimes[self.QUERY_ENCODER].run_tensors(
            {"frames": frame[None], "query_points": query_points}
        )
        return CausalTapirPointHistory.started(
            configuration,
            outputs["low_resolution_query_features"].float().cpu(),
            outputs["high_resolution_query_features"].float().cpu(),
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
        outputs: dict[str, torch.Tensor] = self.runtimes[self.STEP].run_tensors(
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
        next_history: CausalTapirPointHistory = CausalTapirPointHistory(
            history.low_resolution_query_features,
            history.high_resolution_query_features,
            outputs["next_input_history"].float().cpu(),
            outputs["next_hidden_history"].float().cpu(),
        )
        return logits, next_history
