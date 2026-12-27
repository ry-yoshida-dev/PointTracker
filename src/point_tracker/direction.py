from enum import StrEnum


class TrackingDirection(StrEnum):
    """
    Frames of an offline session on which each point is tracked, relative to the frame it was queried on.

    Attributes
    ----------
    FORWARD : str
        From the query frame to the last frame; earlier frames give no position.
    BIDIRECTIONAL : str
        Every frame of the video.
    """

    FORWARD = "forward"
    BIDIRECTIONAL = "bidirectional"
