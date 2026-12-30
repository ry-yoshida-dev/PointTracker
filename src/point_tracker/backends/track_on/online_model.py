from typing import ClassVar

import numpy as np
import torch
from array_type import Float64Array
from image_container import ImageBatch

from ..estimate import TrackEstimate
from ..online_model import OnlineTrackingModel
from .checkpoint_configuration import TrackOnCheckpointConfiguration
from .frame_adapter import TrackOnFrameAdapter
from .memory import TrackOnMemory
from .model_runtimes import TrackOnModelRuntimes
from .support_grid import TrackOnSupportGrid


class TrackOnOnlineTrackingModel(OnlineTrackingModel):
    """
    Track-On frame by frame, as the authors' predictor tracks: every frame settles as it arrives.

    Points join on their query frame with an empty memory. The support grid joins on the first frame of the video,
    whether or not a point is queried there, and is left out of the estimates. A frame is encoded only when there is a
    point to track on it, so without a support grid the frames before the first query cost nothing.
    """

    VISIBILITY_THRESHOLD: ClassVar[float] = 0.8

    def __init__(
        self,
        models: TrackOnModelRuntimes,
        configuration: TrackOnCheckpointConfiguration,
        support_grid: TrackOnSupportGrid,
    ) -> None:
        """
        Start a video without frames and points.

        Parameters
        ----------
        models : TrackOnModelRuntimes
            Models of the checkpoint.
        configuration : TrackOnCheckpointConfiguration
            Configuration of the checkpoint.
        support_grid : TrackOnSupportGrid
            Context points tracked from the first frame on.
        """
        self._models: TrackOnModelRuntimes = models
        self._configuration: TrackOnCheckpointConfiguration = configuration
        self._support_grid: TrackOnSupportGrid = support_grid
        self._frame_adapter: TrackOnFrameAdapter | None = None
        self._memory: TrackOnMemory | None = None
        self._frame_count: int = 0
        self._support_count: int = 0
        self._user_count: int = 0

    def track(self, frame: ImageBatch, new_coordinates: Float64Array) -> TrackEstimate:
        """
        Add the points queried on the next frame and track every point on it.

        Parameters
        ----------
        frame : ImageBatch
            The RGB frame, a batch of one.
        new_coordinates : Float64Array
            ``(x, y)`` frame coordinates of the points queried on this frame, shape (M, 2).

        Returns
        -------
        TrackEstimate
            Every point on this frame.

        Raises
        ------
        ValueError
            If the frame is not RGB or not of the size of the first one, or too flat for the support grid.
        """
        joining: Float64Array = new_coordinates.reshape(-1, 2)
        if self._frame_adapter is None:
            self._frame_adapter = TrackOnFrameAdapter(
                image_size=TrackOnFrameAdapter.size_of(frame),
                model_size=self._configuration.model_size,
                coordinate_size=self._configuration.model_size,
            )
            # The support points take the first rows, in front of every queried point.
            support: Float64Array = self._support_grid.coordinates(self._frame_adapter.image_size)
            self._support_count = len(support)
            joining = np.concatenate([support, joining])
        self._user_count += len(new_coordinates)
        frame_index: int = self._frame_count
        self._frame_count += 1
        if self._memory is None and not len(joining):
            return TrackEstimate.untracked(frame_index, 1, 0)
        points, scores = self._advance(self._frame_adapter, frame, joining)
        return TrackEstimate(
            first_frame_index=frame_index,
            coordinates=self._frame_adapter.to_frame(points[None, self._support_count :].double().numpy()),
            visibility_scores=scores[None, self._support_count :].double().numpy(),
        )

    def finish(self) -> TrackEstimate:
        """
        End the video; every frame has settled already.

        Returns
        -------
        TrackEstimate
            No frame.
        """
        return TrackEstimate.untracked(self._frame_count, 0, self._user_count)

    def _advance(
        self, frame_adapter: TrackOnFrameAdapter, frame: ImageBatch, joining: Float64Array
    ) -> tuple[torch.Tensor, torch.Tensor]:
        fused_features, multiscale_features = self._models.encode(frame_adapter.prepare(frame)[0])
        memories: list[TrackOnMemory] = [] if self._memory is None else [self._memory]
        if len(joining):
            query_points: torch.Tensor = torch.from_numpy(frame_adapter.to_model(joining)).float()
            query_features: torch.Tensor = self._models.sample(fused_features, query_points)
            memories.append(TrackOnMemory.blank(query_features, self._configuration.memory_size))
        points, scores, self._memory = self._models.advance(
            fused_features, multiscale_features, TrackOnMemory.concatenate(memories)
        )
        return points, scores
