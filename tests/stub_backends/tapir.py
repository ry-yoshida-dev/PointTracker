from collections.abc import Mapping

import torch
from image_tools import ImageSize

from point_tracker.backends.tapir.feature_levels import TapirFeatureLevels
from point_tracker.backends.tapir.model_runtimes import TapirModelRuntimes
from point_tracker.backends.tapir.offline_model import TapirOfflineTrackingModel

from ..function_model import FunctionModel
from .values import CONFIDENT, IMAGE_SIZE, SIZE


class StubTapir:
    """Initial tracks stay on the query; each refinement level moves them by one model pixel."""

    LEVELS: TapirFeatureLevels = TapirFeatureLevels(
        initial=ImageSize(width=16, height=16),
        refinements=(ImageSize(width=16, height=16), ImageSize(width=SIZE, height=SIZE)),
    )

    def __init__(self) -> None:
        self.models: dict[str, FunctionModel] = {}
        for size in self.LEVELS.distinct:
            self.models[TapirModelRuntimes.get_role(TapirModelRuntimes.ENCODER, size)] = FunctionModel(
                ("frames",), ("low_resolution_features", "high_resolution_features"), self._encode
            )
            self.models[TapirModelRuntimes.get_role(TapirModelRuntimes.QUERY_SAMPLER, size)] = FunctionModel(
                ("low_resolution_features", "high_resolution_features", "query_points"),
                ("low_resolution_query_features", "high_resolution_query_features"),
                self._sample,
            )
        for size in self.LEVELS.refinements:
            self.models[TapirModelRuntimes.get_role(TapirModelRuntimes.TRACK_REFINER, size)] = FunctionModel(
                (
                    "low_resolution_features",
                    "high_resolution_features",
                    "low_resolution_query_features",
                    "high_resolution_query_features",
                    "tracks",
                    "occlusion_logits",
                    "expected_distance_logits",
                ),
                ("refined_tracks", "refined_occlusion_logits", "refined_expected_distance_logits"),
                self._refine,
            )
        self.models[TapirModelRuntimes.INITIAL_ESTIMATOR] = FunctionModel(
            ("low_resolution_features", "low_resolution_query_features", "query_points"),
            ("tracks", "occlusion_logits", "expected_distance_logits"),
            self._estimate,
        )

    def model(self, frame_batch_size: int, point_batch_size: int) -> TapirOfflineTrackingModel:
        return TapirOfflineTrackingModel(
            TapirModelRuntimes(self.models), IMAGE_SIZE, self.LEVELS, frame_batch_size, point_batch_size
        )

    @staticmethod
    def _encode(inputs: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        frames: torch.Tensor = inputs["frames"]
        count, height, width = frames.shape[0], frames.shape[2], frames.shape[3]
        return {
            "low_resolution_features": torch.zeros(count, height // 8, width // 8, 2),
            "high_resolution_features": torch.zeros(count, height // 4, width // 4, 2),
        }

    @staticmethod
    def _sample(inputs: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        count: int = inputs["query_points"].shape[0]
        return {
            "low_resolution_query_features": torch.zeros(count, 2),
            "high_resolution_query_features": torch.zeros(count, 2),
        }

    @staticmethod
    def _estimate(inputs: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        query_points, frame_count = inputs["query_points"], inputs["low_resolution_features"].shape[0]
        tracks: torch.Tensor = query_points[:, None, [2, 1]].expand(-1, frame_count, 2)
        logits: torch.Tensor = torch.full(tracks.shape[:2], -CONFIDENT)
        return {"tracks": tracks, "occlusion_logits": logits, "expected_distance_logits": logits}

    @staticmethod
    def _refine(inputs: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {
            "refined_tracks": inputs["tracks"] + 1.0,
            "refined_occlusion_logits": inputs["occlusion_logits"],
            "refined_expected_distance_logits": inputs["expected_distance_logits"],
        }
