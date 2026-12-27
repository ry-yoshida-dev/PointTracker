from enum import StrEnum

from .alltracker import AllTrackerParameters
from .causal_tapir import CausalTapirParameters
from .cotracker3 import CoTracker3Parameters
from .parameters import TrackerParameters
from .tapir import TapirParameters
from .tapnext import TapNextParameters


class TrackerBackend(StrEnum):
    """
    Implementations that track points through a video, one per folder beside this file.

    Models that run through the same code and differ only by checkpoint are one backend.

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

    @property
    def parameters_type(self) -> type[TrackerParameters]:
        """
        Parameter dataclass of the backend, which the ``parameters`` section of the settings builds.

        Returns
        -------
        type[TrackerParameters]
            The dataclass.
        """
        match self:
            case TrackerBackend.COTRACKER3:
                return CoTracker3Parameters
            case TrackerBackend.TAPIR:
                return TapirParameters
            case TrackerBackend.CAUSAL_TAPIR:
                return CausalTapirParameters
            case TrackerBackend.TAPNEXT:
                return TapNextParameters
            case TrackerBackend.ALLTRACKER:
                return AllTrackerParameters
