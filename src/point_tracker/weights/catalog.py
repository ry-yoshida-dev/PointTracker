"""The weights the presets of this package name."""

from model_downloader import ModelCatalog

from .tables.alltracker import ALLTRACKER_WEIGHTS
from .tables.cotracker3 import COTRACKER3_WEIGHTS
from .tables.tapnet import TAPNET_WEIGHTS

TRACKER_WEIGHTS: ModelCatalog = ModelCatalog(weights=(*COTRACKER3_WEIGHTS, *TAPNET_WEIGHTS, *ALLTRACKER_WEIGHTS))
"""
Every checkpoint the presets of this package name, with its pinned file, digest, licensing and origin.

The checkpoints are declared per repository under ``weights/tables``, each module citing its sources. Settings name them
as the catalog does, such as ``"cotracker3-scaled-offline"``; their Hub path, such as
``"facebook/cotracker3/scaled_offline.pth"``, finds the same declaration.
"""
