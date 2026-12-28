import numpy as np
import torch
from array_type import Float64Array, UInt8Array

from ...frames import VideoFrames
from ..estimate import TrackEstimate
from ..stream_tracker import StreamTracker
from ..tapnet_frame_adapter import TapnetFrameAdapter
from .checkpoint_configuration import TapNextCheckpointConfiguration
from .model_runtimes import TapNextModelRuntimes
from .recurrent_run import TapNextRecurrentRun


class TapNextStreamTracker(StreamTracker):
    """
    TAPNext over a stream: every frame settles as it arrives.

    Points queried on the first frame are tracked exactly as in the authors' online model. A point added on a later
    frame joins the running recurrence with a zero state, which the authors' model cannot do: it knows every query
    from the first frame on, feeding it as unknown until its frame.
    """

    def __init__(
        self,
        models: TapNextModelRuntimes,
        configuration: TapNextCheckpointConfiguration,
        is_certainty_weighted: bool,
    ) -> None:
        """
        Open an empty stream.

        Parameters
        ----------
        models : TapNextModelRuntimes
            Models of the checkpoint.
        configuration : TapNextCheckpointConfiguration
            Configuration of the checkpoint.
        is_certainty_weighted : bool
            Whether visibility scores are weighted by the certainty of the coordinate head.
        """
        self._configuration: TapNextCheckpointConfiguration = configuration
        self._run: TapNextRecurrentRun = TapNextRecurrentRun(models, configuration, is_certainty_weighted)
        self._frame_adapter: TapnetFrameAdapter | None = None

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
            self._frame_adapter = TapnetFrameAdapter(
                image_size=video.image_size,
                model_size=self._configuration.model_size,
                coordinate_size=self._configuration.coordinate_size,
            )
        frame_adapter: TapnetFrameAdapter = self._frame_adapter
        frame_index: int = self._run.frame_count
        points: Float64Array = frame_adapter.to_model(new_coordinates.reshape(-1, 2))[:, ::-1]
        self._run.add(
            torch.from_numpy(np.column_stack([np.full(len(points), frame_index, dtype=np.float64), points])).float()
        )
        coordinates, scores = self._run.advance(frame_adapter.prepare(video)[0])
        return TrackEstimate(
            first_frame_index=frame_index,
            coordinates=frame_adapter.to_frame(coordinates[None].double().numpy()),
            visibility_scores=scores[None].double().numpy(),
        )

    def finish(self) -> TrackEstimate:
        """
        End the stream; every frame has settled already.

        Returns
        -------
        TrackEstimate
            No frame.
        """
        return TrackEstimate.untracked(self._run.frame_count, 0, self._run.query_count)
