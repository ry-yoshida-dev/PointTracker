from pathlib import Path
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from model_downloader import ModelDownloader

    from ..graphs import ExportTargets
    from ..settings import PointTrackerSettings
    from ..tracker import PointTracker


class TrackerLoader(Protocol):
    """
    What settings need of the loader of a backend, whatever its configuration type.
    """

    def load(self, settings: "PointTrackerSettings", model_downloader: "ModelDownloader") -> "PointTracker":
        """
        Build the tracker of the settings.

        Parameters
        ----------
        settings : PointTrackerSettings
            Settings of the backend.
        model_downloader : ModelDownloader
            Downloader with its Hub settings and the use policy checked before anything is downloaded.

        Returns
        -------
        PointTracker
            Loaded tracker.
        """
        ...

    def export(
        self,
        settings: "PointTrackerSettings",
        directory: Path,
        targets: "ExportTargets",
        model_downloader: "ModelDownloader",
    ) -> None:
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
        model_downloader : ModelDownloader
            Downloader with its Hub settings and the use policy checked before anything is downloaded.
        """
        ...
