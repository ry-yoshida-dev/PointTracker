from enum import StrEnum


class CausalTapirTensorName(StrEnum):
    """
    Inputs and outputs of the causal TAPIR graphs, by the names the graphs give them.

    Attributes
    ----------
    FRAMES : str
        Frames the queries lie on.
    QUERY_POINTS : str
        Frame and model coordinates of each query.
    FRAME : str
        Frame to track on.
    LOW_RESOLUTION_QUERY_FEATURES : str
        Low resolution query features of every level.
    HIGH_RESOLUTION_QUERY_FEATURES : str
        High resolution query features of every level.
    INPUT_HISTORY : str
        Past inputs of the first causal convolutions.
    HIDDEN_HISTORY : str
        Past inputs of the second causal convolutions.
    TRACKS : str
        Tracks on the frame.
    OCCLUSION_LOGITS : str
        Occlusion logits.
    EXPECTED_DISTANCE_LOGITS : str
        Expected distance logits.
    NEXT_INPUT_HISTORY : str
        ``INPUT_HISTORY`` for the next frame.
    NEXT_HIDDEN_HISTORY : str
        ``HIDDEN_HISTORY`` for the next frame.
    """

    FRAMES = "frames"
    QUERY_POINTS = "query_points"
    FRAME = "frame"
    LOW_RESOLUTION_QUERY_FEATURES = "low_resolution_query_features"
    HIGH_RESOLUTION_QUERY_FEATURES = "high_resolution_query_features"
    INPUT_HISTORY = "input_history"
    HIDDEN_HISTORY = "hidden_history"
    TRACKS = "tracks"
    OCCLUSION_LOGITS = "occlusion_logits"
    EXPECTED_DISTANCE_LOGITS = "expected_distance_logits"
    NEXT_INPUT_HISTORY = "next_input_history"
    NEXT_HIDDEN_HISTORY = "next_hidden_history"
