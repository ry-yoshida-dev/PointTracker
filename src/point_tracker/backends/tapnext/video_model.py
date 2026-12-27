from collections.abc import Sequence

import numpy as np
import torch
from array_type import BoolArray, Float64Array, Int64Array

from ...direction import TrackingDirection
from ...frames import VideoFrames
from ...queries import QueryPoints
from ...result import TrackEstimate
from ..tapnet_model_frame import TapnetModelFrame
from ..video_model import VideoTrackingModel
from .checkpoint_configuration import TapNextCheckpointConfiguration
from .graph_runtimes import TapNextGraphRuntimes
from .recurrent_run import TapNextRecurrentRun


class TapNextVideoTrackingModel(VideoTrackingModel):
    """
    TAPNext over a whole video, as the authors evaluate it.

    Every point is a query from the first frame on, tracked forward from its query frame. In both directions, the
    frames before a query frame come from a second run over the reversed video holding the points queried after the
    first frame. The visibility score is the visibility probability, weighted by the certainty of the coordinate head
    if asked.
    """

    def __init__(
        self, graphs: TapNextGraphRuntimes, configuration: TapNextCheckpointConfiguration, is_certainty_weighted: bool
    ) -> None:
        """
        Run a TAPNext checkpoint on its graphs.

        Parameters
        ----------
        graphs : TapNextGraphRuntimes
            Graphs of the checkpoint.
        configuration : TapNextCheckpointConfiguration
            Configuration of the checkpoint.
        is_certainty_weighted : bool
            Whether visibility scores are weighted by the certainty of the coordinate head.
        """
        self._graphs: TapNextGraphRuntimes = graphs
        self._configuration: TapNextCheckpointConfiguration = configuration
        self._is_certainty_weighted: bool = is_certainty_weighted

    @property
    def default_visibility_threshold(self) -> float:
        """
        Score from which the authors count a point as visible.

        Returns
        -------
        float
            0.5, i.e. a positive visibility logit.
        """
        return TapNextCheckpointConfiguration.VISIBILITY_THRESHOLD

    def track(self, frames: VideoFrames, queries: QueryPoints, direction: TrackingDirection) -> TrackEstimate:
        """
        Track every point forward from its query frame, and backward before it in both directions.

        Parameters
        ----------
        frames : VideoFrames
            Frames of the video.
        queries : QueryPoints
            Points with their query frames.
        direction : TrackingDirection
            ``FORWARD`` skips the backward run; frames before each query frame are then not meaningful.

        Returns
        -------
        TrackEstimate
            Estimate of every point on every frame.
        """
        frame_count: int = len(frames)
        if not len(queries):
            return TrackEstimate.untracked(0, frame_count, 0)
        model_frame: TapnetModelFrame = TapnetModelFrame(
            image_size=frames.image_size,
            model_size=self._configuration.model_size,
            coordinate_size=self._configuration.coordinate_size,
        )
        model_frames: tuple[torch.Tensor, ...] = model_frame.prepare(frames).unbind(0)
        estimate: TrackEstimate = self._run(model_frame, model_frames, queries)
        is_late: BoolArray = queries.frame_indices > 0
        if direction is TrackingDirection.FORWARD or not bool(is_late.any()):
            return estimate
        columns: Int64Array = np.flatnonzero(is_late).astype(np.int64)
        late: QueryPoints = queries.take(columns)
        backward: TrackEstimate = self._run(model_frame, model_frames[::-1], late.reversed(frame_count))
        return estimate.with_backward(backward, columns, late.frame_indices)

    def _run(
        self, model_frame: TapnetModelFrame, model_frames: Sequence[torch.Tensor], queries: QueryPoints
    ) -> TrackEstimate:
        run: TapNextRecurrentRun = TapNextRecurrentRun(self._graphs, self._configuration, self._is_certainty_weighted)
        points: Float64Array = model_frame.to_model(queries.coordinates)[:, ::-1]
        run.add(torch.from_numpy(np.column_stack([queries.frame_indices, points])).float())
        coordinates, scores = run.run(model_frames)
        return TrackEstimate(
            first_frame_index=0,
            coordinates=model_frame.to_frame(coordinates.double().numpy()),
            visibility_scores=scores.double().numpy(),
        )
