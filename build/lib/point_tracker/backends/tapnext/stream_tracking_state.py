import numpy as np
import torch
from array_type import Float64Array, UInt8Array

from ...frames import VideoFrames
from ...image_size import ImageSize
from ...resizing import TapnetModelFrame
from ...result import TrackEstimate
from ..stream_tracking_state import StreamTrackingState
from .configuration import TapNextConfiguration
from .graph_runtimes import TapNextGraphRuntimes
from .recurrence import Recurrence


class TapNextStreamTrackingState(StreamTrackingState):
    """
    TAPNext over a stream: every frame settles as it arrives.

    Points queried on the first frame are tracked exactly as in the authors' online model. A point added on a later
    frame joins the running recurrence with a zero state, which the authors' model cannot do: it knows every query
    from the first frame on, feeding it as unknown until its frame.
    """

    def __init__(
        self,
        graphs: TapNextGraphRuntimes,
        configuration: TapNextConfiguration,
        is_certainty_weighted: bool,
    ) -> None:
        """
        Open an empty stream.

        Parameters
        ----------
        graphs : TapNextGraphRuntimes
            Graphs of the checkpoint.
        configuration : TapNextConfiguration
            Configuration of the checkpoint.
        is_certainty_weighted : bool
            Whether visibility scores are weighted by the certainty of the coordinate head.
        """
        self._configuration: TapNextConfiguration = configuration
        self._recurrence: Recurrence = Recurrence(graphs, configuration, is_certainty_weighted)
        self._model_frame: TapnetModelFrame | None = None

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
            self._model_frame = TapnetModelFrame(
                image_size=ImageSize(width=int(frame.shape[1]), height=int(frame.shape[0])),
                model_size=self._configuration.model_size,
                coordinate_size=self._configuration.coordinate_size,
            )
        model_frame: TapnetModelFrame = self._model_frame
        frame_index: int = self._recurrence.frame_count
        points: Float64Array = model_frame.to_model(new_coordinates.reshape(-1, 2))[:, ::-1]
        self._recurrence.add(
            torch.from_numpy(np.column_stack([np.full(len(points), frame_index, dtype=np.float64), points])).float()
        )
        coordinates, scores = self._recurrence.advance(model_frame.prepare(VideoFrames(pixels=frame[None]))[0])
        return TrackEstimate(
            first_frame_index=frame_index,
            coordinates=model_frame.to_frame(coordinates[None].double().numpy()),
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
        return TrackEstimate.untracked(self._recurrence.frame_count, 0, self._recurrence.query_count)
