from enum import StrEnum


class TrackerBackend(StrEnum):
    """
    Model family that tracks points through a video.

    Attributes
    ----------
    COTRACKER3 : str
        CoTracker3 (``cotracker`` extra): tracks every point jointly with a transformer over sliding windows. The
        offline checkpoint attends to the whole video at once; the online checkpoint also streams, giving frames in
        steps of half its window.
    TAPIR : str
        TAPIR and BootsTAPIR (``tapnet`` extra): track each point on its own over the whole video, from a cost
        volume refined over feature levels.
    CAUSAL_TAPIR : str
        Online BootsTAPIR (``tapnet`` extra): TAPIR with causal refinement, streaming every frame as it arrives.
    TAPNEXT : str
        BootsTAPNext and TAPNext++ (``tapnet`` extra): track points jointly with a recurrent transformer, streaming
        every frame as it arrives.
    ALLTRACKER : str
        AllTracker (``alltracker`` extra): estimates dense long-range flow from a query frame to every frame over
        sliding windows, read at the queried points; streams with a delay of up to one window.
    """

    COTRACKER3 = "cotracker3"
    TAPIR = "tapir"
    CAUSAL_TAPIR = "causal_tapir"
    TAPNEXT = "tapnext"
    ALLTRACKER = "alltracker"
