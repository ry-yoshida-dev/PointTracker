from typing import ClassVar

import torch
from array_type import Float64Array, UInt8Array
from image_tools import ImageSize

from ...frames import VideoFrames
from ..estimate import TrackEstimate
from ..stream_tracker import StreamTracker
from ..tapir_logits import TapirLogits
from ..tapnet_frame_adapter import TapnetFrameAdapter
from .checkpoint_configuration import CausalTapirCheckpointConfiguration
from .history import CausalTapirPointHistory
from .model_runtimes import CausalTapirModelRuntimes


class CausalTapirStreamTracker(StreamTracker):
    """
    Causal TAPIR over a stream: every frame settles as it arrives.

    A point's query features are sampled on the frame it is added on, and its causal history starts there, as in
    the authors' online model. Points are tracked independently, in batches of ``point_batch_size``. The visibility
    score is the probability of being visible and well tracked, from the last refinement iteration.
    """

    VISIBILITY_THRESHOLD: ClassVar[float] = 0.5

    def __init__(
        self,
        models: CausalTapirModelRuntimes,
        configuration: CausalTapirCheckpointConfiguration,
        point_batch_size: int,
    ) -> None:
        """
        Open an empty stream.

        Parameters
        ----------
        models : CausalTapirModelRuntimes
            Models of the checkpoint.
        configuration : CausalTapirCheckpointConfiguration
            Configuration of the checkpoint.
        point_batch_size : int
            Points per call of the step.
        """
        self._models: CausalTapirModelRuntimes = models
        self._configuration: CausalTapirCheckpointConfiguration = configuration
        self._point_batch_size: int = point_batch_size
        self._frame_adapter: TapnetFrameAdapter | None = None
        self._history: CausalTapirPointHistory | None = None
        self._frame_count: int = 0

    def push(self, frame: UInt8Array, new_coordinates: Float64Array) -> TrackEstimate:
        """
        Add the points queried on the next frame and track every point on it.

        Parameters
        ----------
        frame : UInt8Array
            RGB values, shape (H, W, 3).
        new_coordinates : Float64Array
            ``(x, y)`` frame coordinates of the points queried on this frame, shape (M, 2).

        Returns
        -------
        TrackEstimate
            Every point on this frame.
        """
        video: VideoFrames = VideoFrames(pixels=frame[None])
        if self._frame_adapter is None:
            model_size: ImageSize = self._configuration.model_size
            self._frame_adapter = TapnetFrameAdapter(
                image_size=video.image_size,
                model_size=model_size,
                coordinate_size=model_size,
            )
        frame_adapter: TapnetFrameAdapter = self._frame_adapter
        model_input: torch.Tensor = frame_adapter.prepare(video)[0]
        if len(new_coordinates):
            model_coordinates: Float64Array = frame_adapter.to_model(new_coordinates)
            points: torch.Tensor = torch.from_numpy(model_coordinates[:, ::-1].copy()).float()
            started: list[CausalTapirPointHistory] = [
                self._models.start(self._configuration, model_input, points[start : start + self._point_batch_size])
                for start in range(0, len(points), self._point_batch_size)
            ]
            self._history = CausalTapirPointHistory.concatenate(
                started if self._history is None else [self._history, *started]
            )
        frame_index: int = self._frame_count
        self._frame_count += 1
        history: CausalTapirPointHistory | None = self._history
        if history is None:
            return TrackEstimate.untracked(frame_index, 1, 0)
        chunks: list[tuple[TapirLogits, CausalTapirPointHistory]] = [
            self._models.track(model_input, history.rows(start, start + self._point_batch_size))
            for start in range(0, history.point_count, self._point_batch_size)
        ]
        self._history = CausalTapirPointHistory.concatenate([chunk[1] for chunk in chunks])
        tracks: Float64Array = torch.cat([chunk[0].tracks for chunk in chunks]).transpose(0, 1).double().numpy()
        scores: Float64Array = (
            torch.cat([chunk[0].visibility_scores for chunk in chunks]).transpose(0, 1).double().numpy()
        )
        return TrackEstimate(
            first_frame_index=frame_index,
            coordinates=frame_adapter.to_frame(tracks),
            visibility_scores=scores,
        )

    def finish(self) -> TrackEstimate:
        """
        End the stream; every frame has settled already.

        Returns
        -------
        TrackEstimate
            No frame.
        """
        point_count: int = 0 if self._history is None else self._history.point_count
        return TrackEstimate.untracked(self._frame_count, 0, point_count)
