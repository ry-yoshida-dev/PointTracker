from enum import StrEnum


class CoTracker3GraphRole(StrEnum):
    """
    Graphs a CoTracker3 checkpoint is split into, by the names exports record them under.

    Attributes
    ----------
    ENCODER : str
        Frames to feature maps.
    TRACK_FEATURE_SAMPLER : str
        Support features of the queries on their frames.
    WINDOW_REFINER : str
        Iterative refinement of tracks over a window of frames.
    """

    ENCODER = "encoder"
    TRACK_FEATURE_SAMPLER = "track_feature_sampler"
    WINDOW_REFINER = "window_refiner"
