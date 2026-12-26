from enum import StrEnum


class TrackingParameter(StrEnum):
    """
    One override of ``TrackingParameters``; each backend accepts the overrides its model can apply.

    Attributes
    ----------
    ITERATION_COUNT : str
        ``iteration_count``: CoTracker3, TAPIR, causal TAPIR and AllTracker.
    SUPPORT_GRID_SIZE : str
        ``support_grid_size``: CoTracker3.
    MODEL_SIZE : str
        ``model_size``: TAPIR, causal TAPIR, TAPNext and AllTracker.
    CERTAINTY_WEIGHTING : str
        ``is_certainty_weighted``: TAPNext.
    """

    ITERATION_COUNT = "iteration_count"
    SUPPORT_GRID_SIZE = "support_grid_size"
    MODEL_SIZE = "model_size"
    CERTAINTY_WEIGHTING = "is_certainty_weighted"
