import numpy as np
import torch
from array_type import Float64Array, UInt8Array

from ...frames import VideoFrames
from ...image_size import ImageSize
from ...resizing import AllTrackerModelFrame
from ...result import TrackEstimate
from ..stream_tracking_state import StreamTrackingState
from .anchor_run import AnchorRun
from .configuration import AllTrackerConfiguration
from .graph_runtimes import AllTrackerGraphRuntimes
from .run_slot import RunSlot


class AllTrackerStreamTrackingState(StreamTrackingState):
    """
    AllTracker over a stream: the points of each query frame tracked forward from it, window by window.

    Each frame is encoded once, when it arrives, and its feature map goes to every run. The points of one frame form
    a run anchored there, which settles the first ``window_frame_count`` frames from its anchor at once and then
    ``window_step`` frames at a time, exactly as offline forward tracking does; a frame settles once every run has
    settled it, so a run started late holds back the frames after its anchor until its first window is complete.
    """

    def __init__(
        self, graphs: AllTrackerGraphRuntimes, configuration: AllTrackerConfiguration, model_size: ImageSize | None
    ) -> None:
        """
        Open an empty stream.

        Parameters
        ----------
        graphs : AllTrackerGraphRuntimes
            Graphs of the checkpoint.
        configuration : AllTrackerConfiguration
            Configuration of the checkpoint.
        model_size : ImageSize | None
            Size frames are resized to; ``None`` follows the authors' demo.
        """
        self._graphs: AllTrackerGraphRuntimes = graphs
        self._configuration: AllTrackerConfiguration = configuration
        self._model_size: ImageSize | None = model_size
        self._model_frame: AllTrackerModelFrame | None = None
        self._slots: list[RunSlot] = []
        self._frame_count: int = 0
        self._settled_count: int = 0

    def push(self, frame: UInt8Array, new_coordinates: Float64Array) -> TrackEstimate:
        """
        Encode the next frame, start a run for its points and refine the windows it completes.

        Parameters
        ----------
        frame : UInt8Array
            RGB values, shape (H, W, 3).
        new_coordinates : Float64Array
            ``(x, y)`` frame coordinates of the points queried on this frame, shape (M, 2).

        Returns
        -------
        TrackEstimate
            Every point on the frames settled by this frame.
        """
        if self._model_frame is None:
            self._model_frame = AllTrackerModelFrame.for_frames(
                ImageSize(width=int(frame.shape[1]), height=int(frame.shape[0])), self._model_size
            )
        model_frame: AllTrackerModelFrame = self._model_frame
        feature_map: torch.Tensor = self._graphs.encode(model_frame.prepare(VideoFrames(pixels=frame[None])), 1)[0]
        if len(new_coordinates):
            run: AnchorRun = AnchorRun(
                self._graphs, self._configuration, feature_map, model_frame.to_model(new_coordinates)
            )
            self._slots.append(RunSlot(run, self._frame_count))
        self._frame_count += 1
        for slot in self._slots:
            estimate: TrackEstimate = slot.run.push(feature_map)
            slot.store(estimate.first_frame_index, estimate.coordinates, estimate.visibility_scores)
        return self._settled()

    def finish(self) -> TrackEstimate:
        """
        Refine the last windows of every run on padded frames and settle every remaining frame.

        Returns
        -------
        TrackEstimate
            Every point on the remaining frames.
        """
        for slot in self._slots:
            estimate: TrackEstimate = slot.run.finish()
            slot.store(estimate.first_frame_index, estimate.coordinates, estimate.visibility_scores)
        return self._settled()

    @property
    def _point_count(self) -> int:
        return sum(slot.run.point_count for slot in self._slots)

    def _settled(self) -> TrackEstimate:
        until: int = min([slot.settled_until for slot in self._slots] + [self._frame_count])
        start: int = self._settled_count
        self._settled_count = max(until, start)
        frame_count: int = self._settled_count - start
        if not frame_count or not self._slots:
            return TrackEstimate.untracked(start, frame_count, self._point_count)
        model_frame: AllTrackerModelFrame | None = self._model_frame
        if model_frame is None:
            raise RuntimeError("a frame settled before the first frame.")
        coordinates: list[Float64Array] = []
        scores: list[Float64Array] = []
        for frame in range(start, self._settled_count):
            taken: list[tuple[Float64Array, Float64Array]] = [slot.take(frame) for slot in self._slots]
            coordinates.append(np.concatenate([values[0] for values in taken]))
            scores.append(np.concatenate([values[1] for values in taken]))
        return TrackEstimate(
            first_frame_index=start,
            coordinates=model_frame.to_frame(np.stack(coordinates)),
            visibility_scores=np.stack(scores),
        )
