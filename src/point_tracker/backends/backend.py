from enum import StrEnum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .alltracker.loader import AllTrackerBackendLoader
    from .causal_tapir.loader import CausalTapirBackendLoader
    from .cotracker3.loader import CoTracker3BackendLoader
    from .cowtracker2.loader import CowTracker2BackendLoader
    from .tapir.loader import TapirBackendLoader
    from .tapnext.loader import TapNextBackendLoader
    from .track_on.loader import TrackOnBackendLoader

    type AnyBackendLoader = (
        CoTracker3BackendLoader
        | TapirBackendLoader
        | CausalTapirBackendLoader
        | TapNextBackendLoader
        | AllTrackerBackendLoader
        | TrackOnBackendLoader
        | CowTracker2BackendLoader
    )


class TrackerBackend(StrEnum):
    """
    Implementations that track points through a video, one per folder beside this file.

    Models that run through the same code and differ only by checkpoint are one backend.

    Attributes
    ----------
    COTRACKER3 : str
        CoTracker3 (``cotracker`` extra): tracks every point jointly with a transformer over sliding windows. The
        offline checkpoint attends to the whole video at once; the online checkpoint also takes frames one by one,
        settling them in steps of half its window.
    TAPIR : str
        TAPIR and BootsTAPIR (``tapnet`` extra): track each point on its own over the whole video, from a cost
        volume refined over feature levels.
    CAUSAL_TAPIR : str
        Online BootsTAPIR (``tapnet`` extra): TAPIR with causal refinement, online, settling every frame as it arrives.
    TAPNEXT : str
        BootsTAPNext and TAPNext++ (``tapnet`` extra): track points jointly with a recurrent transformer, also
        online, settling every frame as it arrives.
    ALLTRACKER : str
        AllTracker (``alltracker`` extra): estimates dense long-range flow from a query frame to every frame over
        sliding windows, read at the queried points; also online, with a delay of up to one window.
    TRACK_ON : str
        Track-On-R (``track_on`` extra): tracks points jointly with a transformer that remembers past frames, on
        DINOv3 features, online, settling every frame as it arrives.
    COWTRACKER2 : str
        CoWTracker2 (``cowtracker2`` extra), for noncommercial research only: tracks points jointly over clips of up to
        125 frames that it sees at once, and tells points that move in the world from those only the camera moves.
    """

    COTRACKER3 = "cotracker3"
    TAPIR = "tapir"
    CAUSAL_TAPIR = "causal_tapir"
    TAPNEXT = "tapnext"
    ALLTRACKER = "alltracker"
    TRACK_ON = "track_on"
    COWTRACKER2 = "cowtracker2"

    @property
    def loader(self) -> "type[AnyBackendLoader]":
        """
        What loads the checkpoints and exports of the backend, importing the code of this backend only.

        Returns
        -------
        type[AnyBackendLoader]
            The ``BackendLoader`` in the folder of the backend.
        """
        match self:
            case TrackerBackend.COTRACKER3:
                from .cotracker3.loader import CoTracker3BackendLoader

                return CoTracker3BackendLoader
            case TrackerBackend.TAPIR:
                from .tapir.loader import TapirBackendLoader

                return TapirBackendLoader
            case TrackerBackend.CAUSAL_TAPIR:
                from .causal_tapir.loader import CausalTapirBackendLoader

                return CausalTapirBackendLoader
            case TrackerBackend.TAPNEXT:
                from .tapnext.loader import TapNextBackendLoader

                return TapNextBackendLoader
            case TrackerBackend.ALLTRACKER:
                from .alltracker.loader import AllTrackerBackendLoader

                return AllTrackerBackendLoader
            case TrackerBackend.TRACK_ON:
                from .track_on.loader import TrackOnBackendLoader

                return TrackOnBackendLoader
            case TrackerBackend.COWTRACKER2:
                from .cowtracker2.loader import CowTracker2BackendLoader

                return CowTracker2BackendLoader
