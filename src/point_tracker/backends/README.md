# backends

## Overview

The backends behind `PointTracker`, one folder each, with everything only that backend uses. A backend has a parameter
dataclass, a `VideoTrackingModel` for whole videos and, when it can track causally, a `StreamTrackingModel`; both
return `TrackEstimate`s that the session and stream turn into results. Its `BackendLoader` subclass splits a checkpoint
into graphs or opens exported ones, so the same tracking code runs on PyTorch, ONNX Runtime and Triton. Files beside
the folders are what several backends share.

To add a backend, add its folder, its `TrackerBackend` member with `parameters_type`, its parameters to
`TrackerParameters`, its loader to `PointTrackerSettings` and its presets to [config/](../config/README.md).

## Components

| Component | Description |
| --------- | ----------- |
| [cotracker3/](./cotracker3/README.md) | CoTracker3, offline and online. |
| [tapir/](./tapir/README.md) | TAPIR and BootsTAPIR, offline. |
| [causal_tapir/](./causal_tapir/README.md) | Causal BootsTAPIR over streams. |
| [tapnext/](./tapnext/README.md) | BootsTAPNext and TAPNext++, offline and over streams. |
| [alltracker/](./alltracker/README.md) | AllTracker, dense flow read at the queried points. |
| [backend.py](./backend.py) | `TrackerBackend`: the backends, each with its parameter dataclass. |
| [video_model.py](./video_model.py) | `VideoTrackingModel`: what a backend implements to track a whole video. |
| [stream_model.py](./stream_model.py) | `StreamTrackingModel`: what a backend implements to start streams. |
| [stream_state.py](./stream_state.py) | `StreamTrackingState`: one stream of a backend; takes frames and points, returns settled frames. |
| [stream_replay.py](./stream_replay.py) | `StreamReplayVideoTrackingModel`: tracks a whole video with a streaming model (CoTracker3 online, causal TAPIR). |
| [loader.py](./loader.py) | `BackendLoader`: builds a tracker from a checkpoint or export, and exports it, the same way for every backend. |
| [parameters.py](./parameters.py) | `TrackerParameters`: the parameter dataclass of any backend. |
| [requested_model_size.py](./requested_model_size.py) | `RequestedModelSize`: the `model_size` parameter, both sides `null` for the backend's own size. |
| [frame_window.py](./frame_window.py) | `FrameWindow`: per-frame items of a window sliding over a stream (CoTracker3 and AllTracker). |
| [model_frame.py](./model_frame.py) | `ModelFrame`: resizes frames for a model and maps coordinates between frame and model. |
| [tapnet_model_frame.py](./tapnet_model_frame.py) | `TapnetModelFrame`: frames as TAPIR, causal TAPIR and TAPNext take them. |
| [tapir_logits.py](./tapir_logits.py) | `TapirLogits`: visibility scores from the logits of TAPIR and causal TAPIR. |
