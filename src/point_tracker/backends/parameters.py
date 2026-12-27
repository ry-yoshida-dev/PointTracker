from .alltracker import AllTrackerParameters
from .causal_tapir import CausalTapirParameters
from .cotracker3 import CoTracker3Parameters
from .tapir import TapirParameters
from .tapnext import TapNextParameters

TrackerParameters = (
    CoTracker3Parameters | TapirParameters | CausalTapirParameters | TapNextParameters | AllTrackerParameters
)
"""The parameter dataclass of any backend, one per member of ``TrackerBackend``."""
