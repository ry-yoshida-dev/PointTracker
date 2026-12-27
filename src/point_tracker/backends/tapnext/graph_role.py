from enum import StrEnum


class TapNextGraphRole(StrEnum):
    """
    Graphs a TAPNext checkpoint is split into, by the names exports record them under.

    Attributes
    ----------
    STEP : str
        One frame of tracking with explicit recurrent state.
    CERTAINTY : str
        Probability mass of the coordinate head near each track.
    """

    STEP = "step"
    CERTAINTY = "certainty"
