from enum import StrEnum


class TrackerCheckpoint(StrEnum):
    """
    Checkpoints ``TRACKER_WEIGHTS`` declares, by their names in the catalog.

    Attributes
    ----------
    COTRACKER3_SCALED_OFFLINE : str
        CoTracker3 taking a whole video in one window.
    COTRACKER3_SCALED_ONLINE : str
        CoTracker3 sliding a window over a video or stream.
    TAPIR_PANNING : str
        TAPIR.
    BOOTSTAPIR_V2 : str
        BootsTAPIR.
    CAUSAL_BOOTSTAPIR : str
        Causal BootsTAPIR.
    BOOTSTAPNEXT : str
        BootsTAPNext.
    TAPNEXTPP : str
        TAPNext++ at 256x256.
    TAPNEXTPP_512 : str
        TAPNext++ at 512x512.
    ALLTRACKER : str
        AllTracker.
    ALLTRACKER_KUBRIC : str
        AllTracker trained on Kubric alone.
    ALLTRACKER_TINY : str
        AllTracker-Tiny.
    ALLTRACKER_TINY_KUBRIC : str
        AllTracker-Tiny trained on Kubric alone.
    """

    COTRACKER3_SCALED_OFFLINE = "cotracker3-scaled-offline"
    COTRACKER3_SCALED_ONLINE = "cotracker3-scaled-online"
    TAPIR_PANNING = "tapir-panning"
    BOOTSTAPIR_V2 = "bootstapir-v2"
    CAUSAL_BOOTSTAPIR = "causal-bootstapir"
    BOOTSTAPNEXT = "bootstapnext"
    TAPNEXTPP = "tapnextpp"
    TAPNEXTPP_512 = "tapnextpp-512"
    ALLTRACKER = "alltracker"
    ALLTRACKER_KUBRIC = "alltracker-kubric"
    ALLTRACKER_TINY = "alltracker-tiny"
    ALLTRACKER_TINY_KUBRIC = "alltracker-tiny-kubric"
