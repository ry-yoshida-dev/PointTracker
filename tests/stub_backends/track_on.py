from collections.abc import Mapping

import torch

from point_tracker.backends.track_on.checkpoint_configuration import TrackOnCheckpointConfiguration
from point_tracker.backends.track_on.model_runtimes import TrackOnModelRuntimes
from point_tracker.backends.track_on.online_model import TrackOnOnlineTrackingModel
from point_tracker.backends.track_on.support_grid import TrackOnSupportGrid

from ..function_model import FunctionModel
from .values import CONFIDENT, SIZE


class StubTrackOn:
    """Each point moves by one model pixel per frame after its query frame, which its last memory entry counts."""

    MEMORY_SIZE: int = 3
    CONFIGURATION: TrackOnCheckpointConfiguration = TrackOnCheckpointConfiguration(
        model_height=SIZE, model_width=SIZE, memory_size=MEMORY_SIZE
    )

    def __init__(self) -> None:
        self.frame_encoder: FunctionModel = FunctionModel(
            ("frame",),
            ("fused_features", "multiscale_features"),
            lambda inputs: {"fused_features": torch.zeros(4, 2), "multiscale_features": torch.zeros(5, 2)},
        )
        self.query_sampler: FunctionModel = FunctionModel(
            ("fused_features", "query_points"),
            ("query_features",),
            lambda inputs: {"query_features": inputs["query_points"]},
        )
        self.step: FunctionModel = FunctionModel(
            ("fused_features", "multiscale_features", "query_features", "memory", "is_memory_empty"),
            ("points", "visibility_logits", "memory_entry"),
            self._step,
        )

    def runtimes(self) -> dict[str, FunctionModel]:
        return {"frame_encoder": self.frame_encoder, "query_sampler": self.query_sampler, "step": self.step}

    def open_online_model(self, support_grid_size: int) -> TrackOnOnlineTrackingModel:
        return TrackOnOnlineTrackingModel(
            TrackOnModelRuntimes(self.runtimes()), self.CONFIGURATION, TrackOnSupportGrid(support_grid_size)
        )

    @staticmethod
    def _step(inputs: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        elapsed: torch.Tensor = inputs["memory"][:, -1]
        return {
            "points": inputs["query_features"] + elapsed,
            "visibility_logits": torch.full((elapsed.shape[0],), CONFIDENT),
            "memory_entry": elapsed + 1.0,
        }
