from enum import StrEnum


class CoTracker3TensorName(StrEnum):
    """
    Inputs and outputs of the CoTracker3 graphs, by the names the graphs give them.

    Attributes
    ----------
    FRAMES : str
        Frames at the model size.
    FEATURE_MAPS : str
        Feature map of every frame.
    QUERY_FRAMES : str
        Frame of each query within the window.
    QUERY_COORDINATES : str
        Model coordinates of each query.
    TRACK_SUPPORT : str
        Support features of every track.
    COORDINATES : str
        Tracks to refine.
    VISIBILITY_LOGITS : str
        Visibility logits to refine.
    CONFIDENCE_LOGITS : str
        Confidence logits to refine.
    REFINED_COORDINATES : str
        Refined tracks.
    REFINED_VISIBILITY_LOGITS : str
        Refined visibility logits.
    REFINED_CONFIDENCE_LOGITS : str
        Refined confidence logits.
    """

    FRAMES = "frames"
    FEATURE_MAPS = "feature_maps"
    QUERY_FRAMES = "query_frames"
    QUERY_COORDINATES = "query_coordinates"
    TRACK_SUPPORT = "track_support"
    COORDINATES = "coordinates"
    VISIBILITY_LOGITS = "visibility_logits"
    CONFIDENCE_LOGITS = "confidence_logits"
    REFINED_COORDINATES = "refined_coordinates"
    REFINED_VISIBILITY_LOGITS = "refined_visibility_logits"
    REFINED_CONFIDENCE_LOGITS = "refined_confidence_logits"
