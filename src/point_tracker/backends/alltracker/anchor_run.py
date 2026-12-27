import torch
import torch.nn.functional as functional
from array_type import Float64Array

from ..estimate import TrackEstimate
from ..frame_window import FrameWindow
from .checkpoint_configuration import AllTrackerCheckpointConfiguration
from .model_runtimes import AllTrackerModelRuntimes
from .window_flows import AllTrackerWindowFlows


class AllTrackerAnchorRun:
    """
    Points of one anchor frame tracked over the frames that follow it, window by window.

    The anchor frame is the first frame of the run. A window is refined once its last frame arrives, or, at the
    end, on frames padded by repeating the last one; each window settles the frames no earlier window produced, and
    the next one slides by ``window_step``, carrying the coarse state of the frames both share, as the authors'
    sliding inference does. Estimates are read at the points from the dense maps by bilinear interpolation.
    """

    def __init__(
        self,
        models: AllTrackerModelRuntimes,
        configuration: AllTrackerCheckpointConfiguration,
        anchor_feature_map: torch.Tensor,
        points: Float64Array,
    ) -> None:
        """
        Start a run on its anchor frame.

        Parameters
        ----------
        models : AllTrackerModelRuntimes
            Models of the checkpoint.
        configuration : AllTrackerCheckpointConfiguration
            Configuration of the checkpoint.
        anchor_feature_map : torch.Tensor
            Feature map of the anchor frame, shape (C, h, w); push it as the first frame too.
        points : Float64Array
            ``(x, y)`` padded model coordinates of the points on the anchor frame, shape (M, 2).
        """
        self._models: AllTrackerModelRuntimes = models
        self._configuration: AllTrackerCheckpointConfiguration = configuration
        self._window: FrameWindow[torch.Tensor] = FrameWindow(
            configuration.window_frame_count, configuration.window_step
        )
        self._anchor: torch.Tensor = anchor_feature_map
        self._points: Float64Array = points
        self._previous: AllTrackerWindowFlows | None = None
        self._produced: int = 0

    @property
    def point_count(self) -> int:
        """
        Points of the run.

        Returns
        -------
        int
            Point count.
        """
        return int(self._points.shape[0])

    @property
    def settled_count(self) -> int:
        """
        Frames of the run settled so far, from the anchor frame.

        Returns
        -------
        int
            Settled frame count.
        """
        return min(self._produced, self._window.frame_count)

    def push(self, feature_map: torch.Tensor) -> TrackEstimate:
        """
        Add the feature map of the next frame and refine the window it completes.

        Parameters
        ----------
        feature_map : torch.Tensor
            Feature map of the frame, shape (C, h, w).

        Returns
        -------
        TrackEstimate
            The points on the frames this frame settles, in padded model coordinates, frames counted from the
            anchor frame.
        """
        self._window.add(feature_map)
        estimates: list[TrackEstimate] = []
        while self._window.is_complete:
            estimates.append(self._refine_window())
        return TrackEstimate.concatenate(estimates, self.settled_count, self.point_count)

    def finish(self) -> TrackEstimate:
        """
        Refine the last windows on padded frames and settle every remaining frame.

        Returns
        -------
        TrackEstimate
            The points on the remaining frames, in padded model coordinates, frames counted from the anchor frame.
        """
        estimates: list[TrackEstimate] = []
        while self._produced < self._window.frame_count:
            estimates.append(self._refine_window())
        return TrackEstimate.concatenate(estimates, self.settled_count, self.point_count)

    def _refine_window(self) -> TrackEstimate:
        start, feature_maps = self._window.take()
        refined: AllTrackerWindowFlows = self._models.refine(
            self._anchor, torch.stack(feature_maps), *self._initial_state()
        )
        self._previous = refined
        first_new: int = self._produced
        self._produced = start + self._configuration.window_frame_count
        rows: slice = slice(first_new - start, min(self._produced, self._window.frame_count) - start)
        return self._sampled(first_new, refined, rows)

    def _initial_state(self) -> tuple[torch.Tensor, torch.Tensor]:
        window, step = self._configuration.window_frame_count, self._configuration.window_step
        previous: AllTrackerWindowFlows | None = self._previous
        if previous is None:
            shape: tuple[int, ...] = (window, 2, *self._anchor.shape[1:])
            return torch.zeros(shape), torch.zeros(shape)
        half: int = window // 2
        kept: slice = slice(step, step + half)
        last: slice = slice(step + half - 1, step + half)
        repeated: int = window - half
        return (
            torch.cat([previous.coarse_flows[kept], previous.coarse_flows[last].expand(repeated, -1, -1, -1)]),
            torch.cat([previous.coarse_logits[kept], previous.coarse_logits[last].expand(repeated, -1, -1, -1)]),
        )

    def _sampled(self, first_frame: int, refined: AllTrackerWindowFlows, rows: slice) -> TrackEstimate:
        flows: torch.Tensor = refined.flows[rows]
        height, width = flows.shape[2], flows.shape[3]
        points: torch.Tensor = torch.from_numpy(self._points).float()
        normalized: torch.Tensor = torch.stack(
            [points[:, 0] / max(width - 1, 1) * 2.0 - 1.0, points[:, 1] / max(height - 1, 1) * 2.0 - 1.0], dim=-1
        )
        grid: torch.Tensor = normalized[None, None].expand(flows.shape[0], 1, -1, 2)
        maps: torch.Tensor = torch.cat(
            [flows, refined.visibilities[rows, None], refined.confidences[rows, None]], dim=1
        )
        values: torch.Tensor = functional.grid_sample(maps, grid, mode="bilinear", align_corners=True)[:, :, 0]
        coordinates: Float64Array = (values[:, :2].transpose(1, 2) + points[None]).double().numpy()
        scores: Float64Array = (values[:, 2] * values[:, 3]).clamp(0.0, 1.0).double().numpy()
        return TrackEstimate(first_frame_index=first_frame, coordinates=coordinates, visibility_scores=scores)
