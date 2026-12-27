import numpy as np
from array_type import Float32Array
from inference_engine import Array, GraphRuntime

from point_tracker import (
    TrackEstimate,
    TrackingDirection,
    VideoFrames,
    VideoTrackingModel,
)
from point_tracker.queries import QueryPoints


class GraphDriftModel(VideoTrackingModel):
    def __init__(self, graph: GraphRuntime, score: float) -> None:
        self._graph: GraphRuntime = graph
        self._score: float = score

    @property
    def default_visibility_threshold(self) -> float:
        return 0.5

    def track(self, frames: VideoFrames, queries: QueryPoints, direction: TrackingDirection) -> TrackEstimate:
        steps: Float32Array = (np.arange(len(frames))[:, None] - queries.frame_indices[None, :]).astype(np.float32)
        offsets: Array = self._graph.run({"steps": steps.reshape(-1)})["offsets"].reshape(*steps.shape, 2)
        return TrackEstimate(
            first_frame_index=0,
            coordinates=queries.coordinates[None] + offsets.astype(np.float64),
            visibility_scores=np.full(steps.shape, self._score),
        )
