from typing import ClassVar

import torch
from array_type import Float64Array, UInt8Array

from ...frames import VideoFrames
from ...image_size import ImageSize
from ...resizing import TapnetModelFrame
from ...result import TrackEstimate
from ..stream_tracking_state import StreamTrackingState
from ..tapir.logits import TapirLogits
from .configuration import CausalTapirConfiguration
from .graph_runtimes import CausalTapirGraphRuntimes
from .history import CausalHistory


class CausalTapirStreamTrackingState(StreamTrackingState):
    """
    Causal TAPIR over a stream: every frame settles as it arrives.

    A point's query features are sampled on the frame it is added on, and its causal history starts there, as in
    the authors' online model. Points are tracked independently, in batches of ``point_batch_size``. The visibility
    score is the probability of being visible and well tracked, from the last refinement iteration.
    """

    VISIBILITY_THRESHOLD: ClassVar[float] = 0.5

    def __init__(
        self,
        graphs: CausalTapirGraphRuntimes,
        configuration: CausalTapirConfiguration,
        point_batch_size: int,
    ) -> None:
        """
        Open an empty stream.

        Parameters
        ----------
        graphs : CausalTapirGraphRuntimes
            Graphs of the checkpoint.
        configuration : CausalTapirConfiguration
            Configuration of the checkpoint.
        point_batch_size : int
            Points per call of the step.
        """
        self._graphs: CausalTapirGraphRuntimes = graphs
        self._configuration: CausalTapirConfiguration = configuration
        self._point_batch_size: int = point_batch_size
        self._model_frame: TapnetModelFrame | None = None
        self._history: CausalHistory | None = None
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
        if self._model_frame is None:
            model_size: ImageSize = self._configuration.model_size
            self._model_frame = TapnetModelFrame(
                image_size=ImageSize(width=int(frame.shape[1]), height=int(frame.shape[0])),
                model_size=model_size,
                coordinate_size=model_size,
            )
        model_frame: TapnetModelFrame = self._model_frame
        model_input: torch.Tensor = model_frame.prepare(VideoFrames(pixels=frame[None]))[0]
        if len(new_coordinates):
            model_coordinates: Float64Array = model_frame.to_model(new_coordinates)
            points: torch.Tensor = torch.from_numpy(model_coordinates[:, ::-1].copy()).float()
            started: list[CausalHistory] = [
                self._graphs.start(self._configuration, model_input, points[start : start + self._point_batch_size])
                for start in range(0, len(points), self._point_batch_size)
            ]
            self._history = CausalHistory.concatenate(started if self._history is None else [self._history, *started])
        frame_index: int = self._frame_count
        self._frame_count += 1
        history: CausalHistory | None = self._history
        if history is None:
            return TrackEstimate.untracked(frame_index, 1, 0)
        chunks: list[tuple[TapirLogits, CausalHistory]] = [
            self._graphs.track(model_input, history.rows(start, start + self._point_batch_size))
            for start in range(0, history.point_count, self._point_batch_size)
        ]
        self._history = CausalHistory.concatenate([chunk[1] for chunk in chunks])
        tracks: Float64Array = torch.cat([chunk[0].tracks for chunk in chunks]).transpose(0, 1).double().numpy()
        scores: Float64Array = (
            torch.cat([chunk[0].visibility_scores for chunk in chunks]).transpose(0, 1).double().numpy()
        )
        return TrackEstimate(
            first_frame_index=frame_index,
            coordinates=model_frame.to_frame(tracks),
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
