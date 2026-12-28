from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial

import numpy as np
import torch
from array_type import Float64Array
from image_container import ImageBatch

from ...queries import QueryPoints
from ..estimate import TrackEstimate
from ..offline_model import OfflineTrackingModel
from ..tapnet_frame_adapter import TapnetFrameAdapter
from .checkpoint_configuration import TapNextCheckpointConfiguration
from .model_runtimes import TapNextModelRuntimes
from .recurrent_run import TapNextRecurrentRun


@dataclass(frozen=True, eq=False)
class TapNextOfflineTrackingModel(OfflineTrackingModel):
    """
    TAPNext over a whole video, as the authors evaluate it.

    Every point is a query from the first frame on, tracked forward from its query frame. In both directions, the
    frames before a query frame come from a second run over the reversed video holding the points queried after the
    first frame. The visibility score is the visibility probability, weighted by the certainty of the coordinate head
    if asked; 0.5, the default threshold, is a visibility logit of 0.

    Attributes
    ----------
    models : TapNextModelRuntimes
        Models of the checkpoint.
    configuration : TapNextCheckpointConfiguration
        Configuration of the checkpoint.
    is_certainty_weighted : bool
        Whether visibility scores are weighted by the certainty of the coordinate head.
    """

    default_visibility_threshold = 0.5

    models: TapNextModelRuntimes
    configuration: TapNextCheckpointConfiguration
    is_certainty_weighted: bool

    def track(self, frames: ImageBatch, queries: QueryPoints, is_bidirectional: bool) -> TrackEstimate:
        """
        Track every point forward from its query frame, and backward before it in both directions.

        Parameters
        ----------
        frames : ImageBatch
            RGB frames of the video, all of one size.
        queries : QueryPoints
            Points with their query frames.
        is_bidirectional : bool
            False skips the backward run; frames before each query frame are then not meaningful.

        Returns
        -------
        TrackEstimate
            Estimate of every point on every frame.
        """
        frame_count: int = len(frames)
        if not len(queries):
            return TrackEstimate.untracked(0, frame_count, 0)
        frame_adapter: TapnetFrameAdapter = TapnetFrameAdapter(
            image_size=TapnetFrameAdapter.size_of(frames),
            model_size=self.configuration.model_size,
            coordinate_size=self.configuration.coordinate_size,
        )
        model_frames: tuple[torch.Tensor, ...] = frame_adapter.prepare(frames).unbind(0)
        estimate: TrackEstimate = self._run(frame_adapter, model_frames, queries)
        if not is_bidirectional:
            return estimate
        return estimate.with_backward(queries, partial(self._run, frame_adapter, model_frames[::-1]))

    def _run(
        self, frame_adapter: TapnetFrameAdapter, model_frames: Sequence[torch.Tensor], queries: QueryPoints
    ) -> TrackEstimate:
        run: TapNextRecurrentRun = TapNextRecurrentRun(self.models, self.configuration, self.is_certainty_weighted)
        points: Float64Array = frame_adapter.to_model(queries.coordinates)[:, ::-1]
        run.add(torch.from_numpy(np.column_stack([queries.frame_indices, points])).float())
        coordinates, scores = run.run(model_frames)
        return TrackEstimate(
            first_frame_index=0,
            coordinates=frame_adapter.to_frame(coordinates.double().numpy()),
            visibility_scores=scores.double().numpy(),
        )
