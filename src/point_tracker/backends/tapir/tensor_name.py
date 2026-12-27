from enum import StrEnum


class TapirTensorName(StrEnum):
    """
    Inputs and outputs of the TAPIR graphs, by the names the graphs give them.

    Attributes
    ----------
    FRAMES : str
        Frames at a level resolution.
    QUERY_POINTS : str
        Frame and model coordinates of each query.
    LOW_RESOLUTION_FEATURES : str
        Low resolution features of every frame.
    HIGH_RESOLUTION_FEATURES : str
        High resolution features of every frame.
    LOW_RESOLUTION_QUERY_FEATURES : str
        Low resolution features of each query.
    HIGH_RESOLUTION_QUERY_FEATURES : str
        High resolution features of each query.
    TRACKS : str
        Initial tracks, or tracks to refine.
    OCCLUSION_LOGITS : str
        Occlusion logits of the initial estimate.
    EXPECTED_DISTANCE_LOGITS : str
        Expected distance logits of the initial estimate.
    REFINED_TRACKS : str
        Refined tracks.
    REFINED_OCCLUSION_LOGITS : str
        Refined occlusion logits.
    REFINED_EXPECTED_DISTANCE_LOGITS : str
        Refined expected distance logits.
    """

    FRAMES = "frames"
    QUERY_POINTS = "query_points"
    LOW_RESOLUTION_FEATURES = "low_resolution_features"
    HIGH_RESOLUTION_FEATURES = "high_resolution_features"
    LOW_RESOLUTION_QUERY_FEATURES = "low_resolution_query_features"
    HIGH_RESOLUTION_QUERY_FEATURES = "high_resolution_query_features"
    TRACKS = "tracks"
    OCCLUSION_LOGITS = "occlusion_logits"
    EXPECTED_DISTANCE_LOGITS = "expected_distance_logits"
    REFINED_TRACKS = "refined_tracks"
    REFINED_OCCLUSION_LOGITS = "refined_occlusion_logits"
    REFINED_EXPECTED_DISTANCE_LOGITS = "refined_expected_distance_logits"
