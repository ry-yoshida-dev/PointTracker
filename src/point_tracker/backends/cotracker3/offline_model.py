import numpy as np
import torch
from array_type import Float64Array, Int64Array
from image_container import ImageBatch
from image_tools import ImageSize

from ...queries import QueryPoints
from ..estimate import TrackEstimate
from ..offline_model import OfflineTrackingModel
from .checkpoint_configuration import CoTracker3CheckpointConfiguration
from .frame_adapter import CoTracker3FrameAdapter
from .model_runtimes import CoTracker3ModelRuntimes


class CoTracker3OfflineTrackingModel(OfflineTrackingModel):
    """
    Offline CoTracker3: refines every point over the whole video in one window.

    The model attends to every frame at once, so points are tracked before their query frame too, whatever the
    direction. The visibility score is the visibility probability; on its own query frame a point keeps its queried
    position and counts as surely visible, as in the authors' predictor.
    """

    default_visibility_threshold: float = 0.9

    def __init__(
        self,
        models: CoTracker3ModelRuntimes,
        configuration: CoTracker3CheckpointConfiguration,
        support_grid_size: int,
        frame_batch_size: int,
    ) -> None:
        """
        Run the offline checkpoint on its models.

        Parameters
        ----------
        models : CoTracker3ModelRuntimes
            Models of the checkpoint.
        configuration : CoTracker3CheckpointConfiguration
            Configuration of the checkpoint.
        support_grid_size : int
            Side of the grid of context points tracked from the first frame; 0 adds none.
        frame_batch_size : int
            Frames per call of the encoder.
        """
        self._models: CoTracker3ModelRuntimes = models
        self._model_size: ImageSize = configuration.model_size
        self._support_points: Float64Array = configuration.support_points(support_grid_size)
        self._frame_batch_size: int = frame_batch_size

    def track(self, frames: ImageBatch, queries: QueryPoints, is_bidirectional: bool) -> TrackEstimate:
        """
        Track the points through the whole video in one window.

        Parameters
        ----------
        frames : ImageBatch
            RGB frames of the video, all of one size.
        queries : QueryPoints
            Points with their query frames.
        is_bidirectional : bool
            Ignored: every frame is estimated.

        Returns
        -------
        TrackEstimate
            Estimate of every point on every frame.
        """
        frame_adapter: CoTracker3FrameAdapter = CoTracker3FrameAdapter(
            image_size=CoTracker3FrameAdapter.size_of(frames), model_size=self._model_size
        )
        point_count: int = len(queries)
        query_frames: Int64Array = np.concatenate(
            [queries.frame_indices, np.zeros((len(self._support_points),), dtype=np.int64)]
        )
        model_coordinates: Float64Array = np.concatenate(
            [frame_adapter.to_model(queries.coordinates), self._support_points]
        )
        feature_maps: torch.Tensor = self._models.encode(frame_adapter.prepare(frames), self._frame_batch_size)
        query_frames_tensor: torch.Tensor = torch.from_numpy(query_frames)
        coordinates_tensor: torch.Tensor = torch.from_numpy(model_coordinates).float()
        track_support: torch.Tensor = self._models.sample(feature_maps, query_frames_tensor, coordinates_tensor)
        frame_count, track_count = len(frames), len(query_frames)
        refined, visibility_logits, _ = self._models.refine(
            feature_maps,
            track_support,
            coordinates_tensor[None].expand(frame_count, track_count, 2).contiguous(),
            torch.zeros(frame_count, track_count),
            torch.zeros(frame_count, track_count),
        )
        coordinates: Float64Array = frame_adapter.to_frame(refined[:, :point_count].double().numpy())
        scores: Float64Array = torch.sigmoid(visibility_logits[:, :point_count]).double().numpy()
        columns: Int64Array = np.arange(point_count, dtype=np.int64)
        coordinates[queries.frame_indices, columns] = queries.coordinates
        scores[queries.frame_indices, columns] = 1.0
        return TrackEstimate(first_frame_index=0, coordinates=coordinates, visibility_scores=scores)
