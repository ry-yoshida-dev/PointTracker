from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
from image_container import ImageBatch, ImageInput
from license_kit import LicenseExpression

from .backends import StreamTracker, VideoTrackingModel
from .queries import PointSelector
from .results import PointTracks
from .session import TrackingSession
from .settings import PointTrackerSettings
from .stream import TrackingStream


@dataclass(frozen=True, eq=False)
class PointTracker:
    """
    Tracks points through videos with one model, whatever its backend.

    ``start_session`` takes a whole video, on any frame of which points may be queried and tracked in both
    directions; ``start_stream`` takes frames one by one as they arrive, for backends able to stream. Build trackers
    with ``TrackerLoader``.

    Attributes
    ----------
    settings : PointTrackerSettings
        Settings the tracker was loaded with.
    video_model : VideoTrackingModel
        Model tracking whole videos.
    license : LicenseExpression
        License of the weights with the terms of their training datasets; ``license_kit.UseAssessment.of`` lists what a
        use of them requires.
    open_stream : Callable[[], StreamTracker] | None
        Opens the tracker of a new stream; None for a backend or checkpoint that cannot stream.
    """

    settings: PointTrackerSettings
    video_model: VideoTrackingModel
    license: LicenseExpression
    open_stream: Callable[[], StreamTracker] | None = None

    @property
    def is_streaming_supported(self) -> bool:
        """
        Whether ``start_stream`` is available.

        Returns
        -------
        bool
            True if the model can track frames one by one.
        """
        return self.open_stream is not None

    @property
    def visibility_threshold(self) -> float:
        """
        Visibility score from which a point counts as visible.

        Returns
        -------
        float
            The threshold of the settings, or of the backend when the settings give none.
        """
        if self.settings.visibility_threshold is not None:
            return self.settings.visibility_threshold
        return self.video_model.default_visibility_threshold

    def start_session(self, frames: Sequence[ImageInput] | ImageBatch) -> TrackingSession:
        """
        Start tracking points in a whole video.

        Parameters
        ----------
        frames : Sequence[ImageInput] | ImageBatch
            Frames of the video in order, all of one size; a batch must be RGB.

        Returns
        -------
        TrackingSession
            Session over the video, without points yet.

        Raises
        ------
        ValueError
            If there is no frame, the frames differ in size or a batch is not RGB.
        """
        video: ImageBatch = (
            frames if isinstance(frames, ImageBatch) else ImageBatch.from_inputs(frames, device=torch.device("cpu"))
        )
        return TrackingSession(self.video_model, video, self.visibility_threshold)

    def start_stream(self) -> TrackingStream:
        """
        Start tracking points in frames that arrive one by one.

        Returns
        -------
        TrackingStream
            Stream without frames and points; feed it with ``TrackingStream.push``.

        Raises
        ------
        ValueError
            If the backend or checkpoint cannot stream.
        """
        if self.open_stream is None:
            raise ValueError(f"{self.settings.weights.name} of {self.settings.backend} cannot stream.")
        return TrackingStream(self.open_stream(), self.visibility_threshold)

    def track(
        self,
        frames: Sequence[ImageInput] | ImageBatch,
        selector: PointSelector,
        frame_index: int = 0,
        is_bidirectional: bool = True,
    ) -> PointTracks:
        """
        Track the points of one selector through a whole video.

        Parameters
        ----------
        frames : Sequence[ImageInput] | ImageBatch
            Frames of the video in order, all of one size; a batch must be RGB.
        selector : PointSelector
            Points to track.
        frame_index : int, optional
            Frame the points are selected on.
        is_bidirectional : bool, optional
            Whether the points are tracked on every frame; False tracks them from ``frame_index`` on.

        Returns
        -------
        PointTracks
            Tracks of the points, identified from 0 in the order selected.
        """
        session: TrackingSession = self.start_session(frames)
        session.add_points(frame_index, selector)
        return session.track(is_bidirectional)
