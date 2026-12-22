from pathlib import Path
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from ..graphs import ExportTargets
    from ..settings import PointTrackerSettings
    from ..tracker import PointTracker


class TrackerLoader(Protocol):
    """
    What settings need of the loader of a backend, whatever its configuration type.
    """

    def load(self, settings: "PointTrackerSettings") -> "PointTracker":
        """
        Build the tracker of the settings.

        Parameters
        ----------
        settings : PointTrackerSettings
            Settings of the backend.

        Returns
        -------
        PointTracker
            Loaded tracker.
        """
        ...

    def export(self, settings: "PointTrackerSettings", directory: Path, targets: "ExportTargets") -> None:
        """
        Export the graphs of the checkpoint of the settings.

        Parameters
        ----------
        settings : PointTrackerSettings
            Settings of the backend with ``runtime`` ``PYTORCH``.
        directory : Path
            Export directory.
        targets : ExportTargets
            Where the graphs go.
        """
        ...
