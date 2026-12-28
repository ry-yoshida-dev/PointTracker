from collections.abc import Mapping

import torch

from point_tracker.backends.causal_tapir.checkpoint_configuration import CausalTapirCheckpointConfiguration
from point_tracker.backends.causal_tapir.model_runtimes import CausalTapirModelRuntimes
from point_tracker.backends.causal_tapir.online_model import CausalTapirOnlineTrackingModel

from ..function_model import FunctionModel
from .values import CONFIDENT, SIZE


class StubCausalTapir:
    """Query features hold the query position; each step moves a point by one model pixel."""

    CONFIGURATION: CausalTapirCheckpointConfiguration = CausalTapirCheckpointConfiguration(
        model_height=SIZE,
        model_width=SIZE,
        iteration_count=1,
        refinement_step_count=1,
        block_count=1,
        hidden_dimension=1,
    )

    def __init__(self) -> None:
        self.query_encoder: FunctionModel = FunctionModel(
            ("frames", "query_points"),
            ("low_resolution_query_features", "high_resolution_query_features"),
            self._encode,
        )
        self.step: FunctionModel = FunctionModel(
            (
                "frame",
                "low_resolution_query_features",
                "high_resolution_query_features",
                "input_history",
                "hidden_history",
            ),
            ("tracks", "occlusion_logits", "expected_distance_logits", "next_input_history", "next_hidden_history"),
            self._step,
        )

    def open_online_model(self, point_batch_size: int) -> CausalTapirOnlineTrackingModel:
        models: CausalTapirModelRuntimes = CausalTapirModelRuntimes(
            {"query_encoder": self.query_encoder, "step": self.step}
        )
        return CausalTapirOnlineTrackingModel(models, self.CONFIGURATION, point_batch_size)

    @staticmethod
    def _encode(inputs: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        query_points: torch.Tensor = inputs["query_points"]
        return {
            "low_resolution_query_features": query_points[:, None, [2, 1]],
            "high_resolution_query_features": torch.zeros(query_points.shape[0], 1, 2),
        }

    @staticmethod
    def _step(inputs: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        history: torch.Tensor = inputs["input_history"]
        steps: torch.Tensor = history[:, 0, 0, 0, :1]
        logits: torch.Tensor = torch.full((history.shape[0],), -CONFIDENT)
        return {
            "tracks": inputs["low_resolution_query_features"][:, 0] + steps,
            "occlusion_logits": logits,
            "expected_distance_logits": logits,
            "next_input_history": history + 1.0,
            "next_hidden_history": inputs["hidden_history"],
        }
