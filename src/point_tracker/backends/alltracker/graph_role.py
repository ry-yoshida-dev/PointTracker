from enum import StrEnum


class AllTrackerGraphRole(StrEnum):
    """
    Graphs an AllTracker checkpoint is split into, by the names exports record them under.

    Attributes
    ----------
    ENCODER : str
        Padded frames to feature maps.
    WINDOW_REFINER : str
        Dense flows, visibility and confidence from an anchor frame over a window of frames.
    """

    ENCODER = "encoder"
    WINDOW_REFINER = "window_refiner"
