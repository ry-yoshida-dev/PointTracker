from typing import ClassVar

import numpy as np
import torch
from array_type import BoolArray, Float64Array, Int64Array, UInt8Array

from ...frames import VideoFrames
from ...result import TrackEstimate
from ..frame_window import FrameWindow
from ..stream_state import StreamTrackingState
from .checkpoint_configuration import CoTracker3CheckpointConfiguration
from .graph_runtimes import CoTracker3GraphRuntimes
from .model_frame import CoTracker3ModelFrame
from .support_grid import CoTracker3SupportGrid
from .window_tracks import CoTracker3WindowTracks


class CoTracker3StreamTrackingState(StreamTrackingState):
    """
    Online CoTracker3 over a stream: windows of ``window_frame_count`` frames sliding by half a window.

    A window is refined once its last frame arrives, which settles its first half; ``finish`` refines the last
    windows on frames padded by repeating the last one and settles the rest. Each frame is encoded once, when it
    arrives, and only the feature maps of the next window are kept. A point joins the first window refined after it
    is added: its support features are sampled there, on its query frame, and later windows start from the positions
    the previous window refined, as in the authors' online model, which instead fixes every query before the first
    frame.

    The visibility score is the product of the visibility and confidence probabilities.
    """

    VISIBILITY_THRESHOLD: ClassVar[float] = 0.6

    def __init__(
        self, graphs: CoTracker3GraphRuntimes, configuration: CoTracker3CheckpointConfiguration, support_grid_size: int
    ) -> None:
        """
        Open an empty stream.

        Parameters
        ----------
        graphs : CoTracker3GraphRuntimes
            Graphs of the online checkpoint.
        configuration : CoTracker3CheckpointConfiguration
            Configuration of the checkpoint.
        support_grid_size : int
            Side of the grid of context points tracked from the first frame; 0 adds none.
        """
        self._graphs: CoTracker3GraphRuntimes = graphs
        self._configuration: CoTracker3CheckpointConfiguration = configuration
        self._window: FrameWindow[torch.Tensor] = FrameWindow(
            configuration.window_frame_count, configuration.window_step
        )
        self._support_points: Float64Array = CoTracker3SupportGrid(support_grid_size).points(
            configuration.model_height, configuration.model_width
        )
        self._model_frame: CoTracker3ModelFrame | None = None
        self._query_frames: Int64Array = np.zeros((0,), dtype=np.int64)
        self._query_coordinates: Float64Array = np.zeros((0, 2))
        self._is_support: BoolArray = np.zeros((0,), dtype=np.bool_)
        self._track_support: torch.Tensor | None = None
        self._previous: CoTracker3WindowTracks | None = None
        self._settled_count: int = 0

    def push(self, frame: UInt8Array, new_coordinates: Float64Array) -> TrackEstimate:
        """
        Encode the next frame, add its points and refine the windows it completes.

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
        video: VideoFrames = VideoFrames(pixels=frame[None])
        if self._model_frame is None:
            self._model_frame = CoTracker3ModelFrame(
                image_size=video.image_size,
                model_size=self._configuration.model_size,
            )
            self._add_points(0, self._support_points, is_support=True)
        model_frame: CoTracker3ModelFrame = self._model_frame
        self._add_points(self._window.frame_count, model_frame.to_model(new_coordinates), is_support=False)
        self._window.add(self._graphs.encode(model_frame.prepare(video), 1)[0])
        estimates: list[TrackEstimate] = []
        while self._window.is_complete:
            output: CoTracker3WindowTracks = self._refine_window()
            estimates.append(self._settle(model_frame, output, output.start + self._configuration.window_step))
        return TrackEstimate.concatenate(estimates, self._settled_count, self._user_count)

    def finish(self) -> TrackEstimate:
        """
        Refine the last windows on padded frames and settle every remaining frame.

        Returns
        -------
        TrackEstimate
            Every point on the remaining frames; a stream shorter than a window is refined in one padded window.
        """
        model_frame: CoTracker3ModelFrame | None = self._model_frame
        if model_frame is None:
            return TrackEstimate.untracked(0, 0, 0)
        frame_count: int = self._window.frame_count
        step: int = self._configuration.window_step
        estimates: list[TrackEstimate] = []
        while self._window.start < frame_count - step or self._previous is None:
            output: CoTracker3WindowTracks = self._refine_window()
            estimates.append(self._settle(model_frame, output, output.start + step))
        estimates.append(self._settle(model_frame, self._previous, frame_count))
        return TrackEstimate.concatenate(estimates, self._settled_count, self._user_count)

    @property
    def _user_count(self) -> int:
        return int(np.count_nonzero(~self._is_support))

    def _add_points(self, frame_index: int, model_coordinates: Float64Array, is_support: bool) -> None:
        count: int = len(model_coordinates)
        self._query_frames = np.concatenate([self._query_frames, np.full((count,), frame_index, dtype=np.int64)])
        self._query_coordinates = np.concatenate([self._query_coordinates, model_coordinates.reshape(-1, 2)])
        self._is_support = np.concatenate([self._is_support, np.full((count,), is_support, dtype=np.bool_)])

    def _refine_window(self) -> CoTracker3WindowTracks:
        start, feature_maps = self._window.take()
        window: int = self._configuration.window_frame_count
        output: CoTracker3WindowTracks = (
            self._refined_tracks(start, torch.stack(feature_maps))
            if len(self._query_frames)
            else CoTracker3WindowTracks(
                start, torch.zeros(window, 0, 2), torch.zeros(window, 0), torch.zeros(window, 0)
            )
        )
        self._previous = output
        return output

    def _refined_tracks(self, start: int, feature_maps: torch.Tensor) -> CoTracker3WindowTracks:
        query_coordinates: torch.Tensor = torch.from_numpy(self._query_coordinates).float()
        track_support: torch.Tensor = self._sampled_support(start, feature_maps, query_coordinates)
        coordinates, visibility, confidence = self._initial_tracks(query_coordinates)
        return CoTracker3WindowTracks(
            start, *self._graphs.refine(feature_maps, track_support, coordinates, visibility, confidence)
        )

    def _sampled_support(self, start: int, feature_maps: torch.Tensor, query_coordinates: torch.Tensor) -> torch.Tensor:
        # Points added since the previous window all lie on frames of this window, after the frames it shares with
        # the previous one; the support of earlier points was sampled in their own window and is kept.
        earlier: torch.Tensor | None = self._track_support
        sampled: int = 0 if earlier is None else int(earlier.shape[1])
        if earlier is not None and sampled == len(self._query_frames):
            return earlier
        added: torch.Tensor = (
            self._graphs.sample(
                feature_maps, torch.from_numpy(self._query_frames[sampled:] - start), query_coordinates[sampled:]
            )
            .float()
            .cpu()
        )
        support: torch.Tensor = added if earlier is None else torch.cat([earlier, added], dim=1)
        self._track_support = support
        return support

    def _initial_tracks(self, query_coordinates: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        window: int = self._configuration.window_frame_count
        track_count: int = query_coordinates.shape[0]
        coordinates: torch.Tensor = query_coordinates[None].expand(window, track_count, 2).clone()
        visibility: torch.Tensor = torch.zeros(window, track_count)
        confidence: torch.Tensor = torch.zeros(window, track_count)
        previous: CoTracker3WindowTracks | None = self._previous
        if previous is None:
            return coordinates, visibility, confidence
        step: int = self._configuration.window_step
        carried: int = previous.coordinates.shape[1]
        tail: slice = slice(step, window)
        coordinates[:, :carried] = self._hold_last(previous.coordinates[tail])
        visibility[:, :carried] = self._hold_last(previous.visibility_logits[tail])
        confidence[:, :carried] = self._hold_last(previous.confidence_logits[tail])
        return coordinates, visibility, confidence

    def _hold_last(self, values: torch.Tensor) -> torch.Tensor:
        padding: torch.Tensor = values[-1:].expand(
            self._configuration.window_frame_count - values.shape[0], *values.shape[1:]
        )
        return torch.cat([values, padding])

    def _settle(
        self, model_frame: CoTracker3ModelFrame, output: CoTracker3WindowTracks, settled_until: int
    ) -> TrackEstimate:
        start: int = self._settled_count
        end: int = min(settled_until, self._window.frame_count)
        self._settled_count = max(end, start)
        rows: slice = slice(start - output.start, end - output.start)
        user_columns: Int64Array = np.flatnonzero(~self._is_support[: output.coordinates.shape[1]]).astype(np.int64)
        columns: torch.Tensor = torch.from_numpy(user_columns)
        coordinates: Float64Array = model_frame.to_frame(output.coordinates[rows][:, columns].double().numpy())
        scores: Float64Array = (
            (torch.sigmoid(output.visibility_logits[rows]) * torch.sigmoid(output.confidence_logits[rows]))[:, columns]
            .double()
            .numpy()
        )
        is_before: BoolArray = (
            np.arange(start, end, dtype=np.int64)[:, None] < self._query_frames[user_columns][None, :]
        )
        coordinates[is_before] = np.nan
        scores[is_before] = 0.0
        return TrackEstimate(first_frame_index=start, coordinates=coordinates, visibility_scores=scores)
