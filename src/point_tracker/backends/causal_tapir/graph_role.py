from enum import StrEnum


class CausalTapirGraphRole(StrEnum):
    """
    Graphs a causal TAPIR checkpoint is split into, by the names exports record them under.

    Attributes
    ----------
    QUERY_ENCODER : str
        Frames and queries to the query features of every level.
    STEP : str
        One frame of tracking with explicit causal history.
    """

    QUERY_ENCODER = "query_encoder"
    STEP = "step"
