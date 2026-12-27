from enum import StrEnum


class AllTrackerTensorName(StrEnum):
    """
    Inputs and outputs of the AllTracker graphs, by the names the graphs give them.

    Attributes
    ----------
    FRAMES : str
        Padded frames.
    FEATURE_MAPS : str
        Feature map of every frame.
    ANCHOR_FEATURE_MAP : str
        Feature map of the anchor frame.
    WINDOW_FEATURE_MAPS : str
        Feature maps of the window.
    COARSE_FLOWS : str
        Coarse flows to refine.
    COARSE_LOGITS : str
        Coarse visibility and confidence logits to refine.
    FLOWS : str
        Dense flows.
    VISIBILITIES : str
        Visibility probability of every pixel.
    CONFIDENCES : str
        Confidence probability of every pixel.
    REFINED_COARSE_FLOWS : str
        Refined coarse flows.
    REFINED_COARSE_LOGITS : str
        Refined coarse logits.
    """

    FRAMES = "frames"
    FEATURE_MAPS = "feature_maps"
    ANCHOR_FEATURE_MAP = "anchor_feature_map"
    WINDOW_FEATURE_MAPS = "window_feature_maps"
    COARSE_FLOWS = "coarse_flows"
    COARSE_LOGITS = "coarse_logits"
    FLOWS = "flows"
    VISIBILITIES = "visibilities"
    CONFIDENCES = "confidences"
    REFINED_COARSE_FLOWS = "refined_coarse_flows"
    REFINED_COARSE_LOGITS = "refined_coarse_logits"
