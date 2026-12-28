import numpy as np
from array_type import Float32Array
from image_container import ImageBatch
from inference_engine import Array, ModelRuntime

from point_tracker import (
    OfflineTrackingModel,
    TrackEstimate,
)
from point_tracker.queries import QueryPoints


class DriftOfflineTrackingModel(OfflineTrackingModel):
    default_visibility_threshold: float = 0.5

    def __init__(self, model: ModelRuntime, score: float) -> None:
        self._model: ModelRuntime = model
        self._score: float = score

    def track(self, frames: ImageBatch, queries: QueryPoints, is_bidirectional: bool) -> TrackEstimate:
        steps: Float32Array = (np.arange(len(frames))[:, None] - queries.frame_indices[None, :]).astype(np.float32)
        offsets: Array = self._model.run({"steps": steps.reshape(-1)})["offsets"].reshape(*steps.shape, 2)
        return TrackEstimate(
            first_frame_index=0,
            coordinates=queries.coordinates[None] + offsets.astype(np.float64),
            visibility_scores=np.full(steps.shape, self._score),
        )
