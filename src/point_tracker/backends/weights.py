"""The weights every backend offers, in one catalog."""

from model_downloader import ModelCatalog

from .alltracker.weights import ALLTRACKER_WEIGHTS
from .cotracker3.weights import COTRACKER3_WEIGHTS
from .cowtracker2.weights import COWTRACKER2_WEIGHTS
from .tapnet_weights import TAPNET_WEIGHTS
from .tapnext.weights import VIMO_WEIGHTS
from .track_on.weights import TRACK_ON_WEIGHTS

TRACKER_WEIGHTS: ModelCatalog = ModelCatalog(
    weights=(
        *COTRACKER3_WEIGHTS,
        *TAPNET_WEIGHTS,
        *VIMO_WEIGHTS,
        *ALLTRACKER_WEIGHTS,
        *TRACK_ON_WEIGHTS,
        *COWTRACKER2_WEIGHTS,
    )
)
"""
Every checkpoint the presets of this package name, with its pinned file, digest, licensing and origin.

Each backend declares its own checkpoints, those of tapnet together, citing their sources. Settings name them
as the catalog does, such as ``"cotracker3-scaled-offline"``; their Hub path, such as
``"facebook/cotracker3/scaled_offline.pth"``, finds the same declaration.
"""
