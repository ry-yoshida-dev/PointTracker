from collections.abc import Mapping

import torch

from point_tracker.backends.tapnext.checkpoint_configuration import TapNextCheckpointConfiguration
from point_tracker.backends.tapnext.model_runtimes import TapNextModelRuntimes

from ..function_model import FunctionModel
from .values import CONFIDENT, SIZE


class StubTapNext:
    """Each query moves by one model pixel per frame after its query frame; the state counts nothing."""

    CONFIGURATION: TapNextCheckpointConfiguration = TapNextCheckpointConfiguration(
        model_height=SIZE,
        model_width=SIZE,
        coordinate_height=SIZE,
        coordinate_width=SIZE,
        patch_count=4,
        depth=1,
        convolution_history=1,
        lru_width=1,
    )
    CERTAINTY: float = 0.5

    def __init__(self) -> None:
        self.step: FunctionModel = FunctionModel(
            (
                "frame",
                "query_points",
                "frame_index",
                "video_recurrent_state",
                "video_convolution_state",
                "query_recurrent_state",
                "query_convolution_state",
            ),
            (
                "tracks",
                "track_logits",
                "visible_logits",
                "next_video_recurrent_state",
                "next_video_convolution_state",
                "next_query_recurrent_state",
                "next_query_convolution_state",
            ),
            self._step,
        )
        self.certainty: FunctionModel = FunctionModel(
            ("tracks", "track_logits"),
            ("certainty",),
            lambda inputs: {"certainty": torch.full((inputs["tracks"].shape[0],), self.CERTAINTY)},
        )

    def runtimes(self) -> TapNextModelRuntimes:
        return TapNextModelRuntimes({"step": self.step, "certainty": self.certainty})

    @staticmethod
    def _step(inputs: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        query_points: torch.Tensor = inputs["query_points"]
        elapsed: torch.Tensor = inputs["frame_index"].float() - query_points[:, :1]
        return {
            "tracks": query_points[:, 1:] + elapsed,
            "track_logits": torch.zeros(query_points.shape[0], 4),
            "visible_logits": torch.full((query_points.shape[0],), CONFIDENT),
            "next_video_recurrent_state": inputs["video_recurrent_state"],
            "next_video_convolution_state": inputs["video_convolution_state"],
            "next_query_recurrent_state": inputs["query_recurrent_state"],
            "next_query_convolution_state": inputs["query_convolution_state"],
        }
