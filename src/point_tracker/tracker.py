from collections.abc import Sequence

from license_kit import UseAssessment

from .backends import StreamTrackingModel, VideoTrackingModel
from .direction import TrackingDirection
from .frames import FrameInput, VideoFrames
from .queries import PointQuery
from .result import PointTracks
from .session import TrackingSession
from .settings import PointTrackerSettings
from .stream import TrackingStream


class PointTracker:
    """
    Tracks points through videos with one model, whatever its backend.

    ``start_session`` takes a whole video, on any frame of which points may be queried and tracked in both
    directions; ``start_stream`` takes frames one by one as they arrive, for backends able to stream. Build trackers
    with ``PointTrackerSettings.build``.

    Attributes
    ----------
    settings : PointTrackerSettings
        Settings the tracker was built with.
    use_assessment : UseAssessment | None
        Assessment of the intended use of the weights, holding the requirements (attribution, notices) the use brings
        into effect; None when the ``ModelDownloader`` the tracker was built with has no use policy.
    """

    def __init__(
        self,
        settings: PointTrackerSettings,
        video_model: VideoTrackingModel,
        stream_model: StreamTrackingModel | None,
    ) -> None:
        """
        Assemble a tracker from its models.

        Parameters
        ----------
        settings : PointTrackerSettings
            Settings the tracker was built with.
        video_model : VideoTrackingModel
            Model tracking whole videos.
        stream_model : StreamTrackingModel | None
            Model tracking streams; ``None`` for a backend or checkpoint that cannot stream.
        """
        self.settings: PointTrackerSettings = settings
        self.use_assessment: UseAssessment | None = None
        self._video_model: VideoTrackingModel = video_model
        self._stream_model: StreamTrackingModel | None = stream_model

    @property
    def is_streaming_supported(self) -> bool:
        """
        Whether ``start_stream`` is available.

        Returns
        -------
        bool
            True if the model can track frames one by one.
        """
        return self._stream_model is not None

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
        return self._video_model.default_visibility_threshold

    def start_session(self, frames: Sequence[FrameInput] | VideoFrames) -> TrackingSession:
        """
        Start tracking points in a whole video.

        Parameters
        ----------
        frames : Sequence[FrameInput] | VideoFrames
            Frames of the video in order, all of one size.

        Returns
        -------
        TrackingSession
            Session over the video, without points yet.

        Raises
        ------
        ValueError
            If there is no frame or the frames differ in size.
        """
        video: VideoFrames = frames if isinstance(frames, VideoFrames) else VideoFrames.from_inputs(frames)
        return TrackingSession(self._video_model, video, self.visibility_threshold)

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
        if self._stream_model is None:
            raise ValueError(f"{self.settings.weights_path} of {self.settings.backend} cannot stream.")
        return TrackingStream(self._stream_model.start(), self.visibility_threshold)

    def track(
        self,
        frames: Sequence[FrameInput] | VideoFrames,
        query: PointQuery,
        frame_index: int = 0,
        direction: TrackingDirection = TrackingDirection.BIDIRECTIONAL,
    ) -> PointTracks:
        """
        Track the points of one query through a whole video.

        Parameters
        ----------
        frames : Sequence[FrameInput] | VideoFrames
            Frames of the video in order, all of one size.
        query : PointQuery
            Points to track.
        frame_index : int, optional
            Frame the query is drawn on.
        direction : TrackingDirection, optional
            Whether the points are tracked on every frame or from ``frame_index`` on.

        Returns
        -------
        PointTracks
            Tracks of the points, identified from 0 in query order.
        """
        session: TrackingSession = self.start_session(frames)
        session.add_points(frame_index, query)
        return session.track(direction)
