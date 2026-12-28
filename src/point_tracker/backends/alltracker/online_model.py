import numpy as np
import torch
from array_type import Float64Array
from image_container import ImageBatch
from image_tools import ImageSize

from ..estimate import TrackEstimate
from ..online_model import OnlineTrackingModel
from .anchor_run import AllTrackerAnchorRun
from .checkpoint_configuration import AllTrackerCheckpointConfiguration
from .frame_adapter import AllTrackerFrameAdapter
from .model_runtimes import AllTrackerModelRuntimes
from .online_anchor_run import AllTrackerOnlineAnchorRun


class AllTrackerOnlineTrackingModel(OnlineTrackingModel):
    """
    AllTracker frame by frame: the points of each query frame tracked forward from it, window by window.

    Each frame is encoded once, when it arrives, and its feature map goes to every run. The points of one frame form
    a run anchored there, which settles the first ``window_frame_count`` frames from its anchor at once and then
    ``window_step`` frames at a time, exactly as offline forward tracking does; a frame settles once every run has
    settled it, so a run started late holds back the frames after its anchor until its first window is complete.
    """

    def __init__(
        self,
        models: AllTrackerModelRuntimes,
        configuration: AllTrackerCheckpointConfiguration,
        model_size: ImageSize | None,
    ) -> None:
        """
        Start a video without frames and points.

        Parameters
        ----------
        models : AllTrackerModelRuntimes
            Models of the checkpoint.
        configuration : AllTrackerCheckpointConfiguration
            Configuration of the checkpoint.
        model_size : ImageSize | None
            Size frames are resized to; ``None`` follows the authors' demo.
        """
        self._models: AllTrackerModelRuntimes = models
        self._configuration: AllTrackerCheckpointConfiguration = configuration
        self._model_size: ImageSize | None = model_size
        self._frame_adapter: AllTrackerFrameAdapter | None = None
        self._runs: list[AllTrackerOnlineAnchorRun] = []
        self._frame_count: int = 0
        self._settled_count: int = 0

    def track(self, frame: ImageBatch, new_coordinates: Float64Array) -> TrackEstimate:
        """
        Encode the next frame, start a run for its points and refine the windows it completes.

        Parameters
        ----------
        frame : ImageBatch
            The RGB frame, a batch of one.
        new_coordinates : Float64Array
            ``(x, y)`` frame coordinates of the points queried on this frame, shape (M, 2).

        Returns
        -------
        TrackEstimate
            Every point on the frames settled by this frame.
        """
        if self._frame_adapter is None:
            image_size: ImageSize = AllTrackerFrameAdapter.size_of(frame)
            self._frame_adapter = AllTrackerFrameAdapter.for_frames(image_size, self._model_size)
        frame_adapter: AllTrackerFrameAdapter = self._frame_adapter
        feature_map: torch.Tensor = self._models.encode(frame_adapter.prepare(frame), 1)[0]
        if len(new_coordinates):
            run: AllTrackerAnchorRun = AllTrackerAnchorRun(
                self._models, self._configuration, feature_map, frame_adapter.to_model(new_coordinates)
            )
            self._runs.append(AllTrackerOnlineAnchorRun(run, self._frame_count))
        self._frame_count += 1
        for online_run in self._runs:
            online_run.store(online_run.run.push(feature_map))
        return self._settled()

    def finish(self) -> TrackEstimate:
        """
        Refine the last windows of every run on padded frames and settle every remaining frame.

        Returns
        -------
        TrackEstimate
            Every point on the remaining frames.
        """
        for online_run in self._runs:
            online_run.store(online_run.run.finish())
        return self._settled()

    @property
    def _point_count(self) -> int:
        return sum(online_run.run.point_count for online_run in self._runs)

    def _settled(self) -> TrackEstimate:
        until: int = min([online_run.settled_until for online_run in self._runs] + [self._frame_count])
        start: int = self._settled_count
        self._settled_count = max(until, start)
        frame_count: int = self._settled_count - start
        frame_adapter: AllTrackerFrameAdapter | None = self._frame_adapter
        if frame_adapter is None or not frame_count or not self._runs:
            return TrackEstimate.untracked(start, frame_count, self._point_count)
        coordinates: list[Float64Array] = []
        scores: list[Float64Array] = []
        for frame in range(start, self._settled_count):
            taken: list[tuple[Float64Array, Float64Array]] = [online_run.take(frame) for online_run in self._runs]
            coordinates.append(np.concatenate([values[0] for values in taken]))
            scores.append(np.concatenate([values[1] for values in taken]))
        return TrackEstimate(
            first_frame_index=start,
            coordinates=frame_adapter.to_frame(np.stack(coordinates)),
            visibility_scores=np.stack(scores),
        )
