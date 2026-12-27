from enum import StrEnum


class TapNextTensorName(StrEnum):
    """
    Inputs and outputs of the TAPNext graphs, by the names the graphs give them.

    Attributes
    ----------
    FRAME : str
        Frame to track on.
    QUERY_POINTS : str
        Frame and model coordinates of each query.
    FRAME_INDEX : str
        Index of the frame in the run.
    VIDEO_RECURRENT_STATE : str
        Recurrent states of the video tokens.
    VIDEO_CONVOLUTION_STATE : str
        Temporal convolution inputs of the video tokens.
    QUERY_RECURRENT_STATE : str
        Recurrent states of the query tokens.
    QUERY_CONVOLUTION_STATE : str
        Temporal convolution inputs of the query tokens.
    TRACKS : str
        Tracks on the frame.
    TRACK_LOGITS : str
        Logits of the coordinate bins.
    VISIBLE_LOGITS : str
        Visibility logits.
    NEXT_VIDEO_RECURRENT_STATE : str
        ``VIDEO_RECURRENT_STATE`` for the next frame.
    NEXT_VIDEO_CONVOLUTION_STATE : str
        ``VIDEO_CONVOLUTION_STATE`` for the next frame.
    NEXT_QUERY_RECURRENT_STATE : str
        ``QUERY_RECURRENT_STATE`` for the next frame.
    NEXT_QUERY_CONVOLUTION_STATE : str
        ``QUERY_CONVOLUTION_STATE`` for the next frame.
    CERTAINTY : str
        Certainty of each track.
    """

    FRAME = "frame"
    QUERY_POINTS = "query_points"
    FRAME_INDEX = "frame_index"
    VIDEO_RECURRENT_STATE = "video_recurrent_state"
    VIDEO_CONVOLUTION_STATE = "video_convolution_state"
    QUERY_RECURRENT_STATE = "query_recurrent_state"
    QUERY_CONVOLUTION_STATE = "query_convolution_state"
    TRACKS = "tracks"
    TRACK_LOGITS = "track_logits"
    VISIBLE_LOGITS = "visible_logits"
    NEXT_VIDEO_RECURRENT_STATE = "next_video_recurrent_state"
    NEXT_VIDEO_CONVOLUTION_STATE = "next_video_convolution_state"
    NEXT_QUERY_RECURRENT_STATE = "next_query_recurrent_state"
    NEXT_QUERY_CONVOLUTION_STATE = "next_query_convolution_state"
    CERTAINTY = "certainty"
