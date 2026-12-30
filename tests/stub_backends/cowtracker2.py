from collections.abc import Mapping

import torch

from point_tracker.backends.cowtracker2.checkpoint_configuration import CowTracker2CheckpointConfiguration

from ..function_model import FunctionModel
from .values import SIZE


class StubCowTracker2:
    """Each point moves right by one model pixel per frame of its clip, its motion score growing by 0.1."""

    CONFIGURATION: CowTracker2CheckpointConfiguration = CowTracker2CheckpointConfiguration(
        model_height=SIZE, model_width=SIZE
    )
    VISIBILITY: float = 0.75

    def __init__(self) -> None:
        self.clip_encoder: FunctionModel = FunctionModel(
            ("frames",), ("clip_features",), lambda inputs: {"clip_features": inputs["frames"][:, :, ::16, ::16]}
        )
        self.feature_decoder: FunctionModel = FunctionModel(
            ("clip_features", "frames"),
            ("feature_maps",),
            lambda inputs: {"feature_maps": inputs["frames"][:, :, ::2, ::2]},
        )
        self.track_head: FunctionModel = FunctionModel(
            ("feature_maps", "query_points"), ("points", "visibility", "confidence", "motion"), self._track
        )

    def runtimes(self) -> dict[str, FunctionModel]:
        return {
            "clip_encoder": self.clip_encoder,
            "feature_decoder": self.feature_decoder,
            "track_head": self.track_head,
        }

    @classmethod
    def _track(cls, inputs: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        elapsed: torch.Tensor = torch.arange(len(inputs["feature_maps"]), dtype=torch.float32)[:, None]
        scores: torch.Tensor = torch.ones(len(elapsed), len(inputs["query_points"]))
        return {
            "points": inputs["query_points"][None] + torch.stack([elapsed, torch.zeros_like(elapsed)], dim=2),
            "visibility": cls.VISIBILITY * scores,
            "confidence": scores,
            "motion": 0.1 * elapsed * scores,
        }
