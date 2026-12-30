from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import torch
from array_type import BoolArray, Float64Array
from image_container import ChannelOrder, ImageBatch, ImageInput
from image_tools import ImageSize
from license_kit import LicenseExpression

from .backends import OfflineTrackingModel, TrackEstimate
from .queries import PointSelector, QueryPoints
from .results import PointTracks


@dataclass(frozen=True, eq=False)
class OfflinePointTracker:
    """
    Tracks points through whole videos, whatever the backend.

    Points may be selected on any frame and are tracked before it too. Every frame is held in memory at once; for long
    videos and cameras, track online. Nothing is kept between videos. Load trackers with
    ``TrackerLoader.load_offline``.

    Attributes
    ----------
    model : OfflineTrackingModel
        Model tracking whole videos.
    license : LicenseExpression
        License of the weights with the terms of their training datasets; ``license_kit.UseAssessment.of`` lists what a
        use of them requires.
    visibility_threshold : float
        Visibility score from which a point counts as visible.
    """

    model: OfflineTrackingModel
    license: LicenseExpression
    visibility_threshold: float

    def track(
        self,
        frames: Sequence[ImageInput] | ImageBatch,
        selectors: Mapping[int, PointSelector],
        is_bidirectional: bool = True,
    ) -> PointTracks:
        """
        Track points through every frame of a video.

        Models that track points jointly (CoTracker3) use every point as context for the others.

        Parameters
        ----------
        frames : Sequence[ImageInput] | ImageBatch
            Frames of the video in order, all of one size; a batch must be RGB.
        selectors : Mapping[int, PointSelector]
            Points to track, by the index of the frame they are selected on.
        is_bidirectional : bool, optional
            Whether each point is tracked on every frame; False leaves the frames before the one it is selected on
            without a position.

        Returns
        -------
        PointTracks
            Tracks of the points, numbered from 0 in the order of ``selectors``.

        Raises
        ------
        ValueError
            If there is no frame, the frames differ in size, a batch is not RGB, a frame index is out of range or a
            selector does not fit the frames.
        """
        video: ImageBatch = (
            frames if isinstance(frames, ImageBatch) else ImageBatch.from_inputs(frames, device=torch.device("cpu"))
        )
        self._require_rgb_frames_of_one_size(video)
        frame_count: int = len(video)
        image_size: ImageSize = ImageSize(width=video.sizes.item(0, 0), height=video.sizes.item(0, 1))
        for frame_index in selectors:
            if not 0 <= frame_index < frame_count:
                raise ValueError(f"frame indices must be in [0, {frame_count}). got {frame_index}")
        queries: QueryPoints = QueryPoints.concatenate(
            [
                QueryPoints.on_frame(frame_index, selector.resolve(image_size))
                for frame_index, selector in selectors.items()
            ]
        )
        estimate: TrackEstimate = (
            self.model.track(video, queries, is_bidirectional)
            if len(queries)
            else TrackEstimate.untracked(0, frame_count, 0, is_motion_estimated=self.model.is_motion_estimated)
        )
        coordinates: Float64Array = estimate.coordinates.astype(np.float64, copy=True)
        scores: Float64Array = estimate.visibility_scores.astype(np.float64, copy=True)
        motion_scores: Float64Array | None = (
            None if estimate.motion_scores is None else estimate.motion_scores.astype(np.float64, copy=True)
        )
        is_visible: BoolArray = estimate.is_visible(self.visibility_threshold)
        if not is_bidirectional:
            is_before: BoolArray = np.arange(frame_count, dtype=np.int64)[:, None] < queries.frame_indices[None, :]
            coordinates[is_before] = np.nan
            scores[is_before] = 0.0
            is_visible[is_before] = False
            if motion_scores is not None:
                motion_scores[is_before] = 0.0
        return PointTracks(
            point_ids=np.arange(len(queries), dtype=np.int64),
            query_frame_indices=queries.frame_indices,
            coordinates=coordinates,
            visibility_scores=scores,
            is_visible=is_visible,
            image_size=image_size,
            motion_scores=motion_scores,
        )

    @staticmethod
    def _require_rgb_frames_of_one_size(video: ImageBatch) -> None:
        if not len(video):
            raise ValueError("a video needs at least one frame.")
        if video.is_padded:
            raise ValueError(f"every frame must have the same size. got {np.unique(video.sizes, axis=0).tolist()}")
        if video.channel_order is not ChannelOrder.RGB:
            raise ValueError(f"frames must be RGB. got {video.channel_order}")
