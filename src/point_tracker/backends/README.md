# backends

## Overview

The model families behind `PointTracker`. Every backend provides a `VideoTrackingModel` for offline tracking and,
when it can track causally, a `StreamTrackingModel`; both return `TrackEstimate`s that the session and stream turn
into results. A `BackendLoader` subclass loads a checkpoint into exportable graph modules or opens their exported
graphs, so the same backend code runs on PyTorch, ONNX Runtime and Triton. To add a backend, add a `TrackerBackend`
member, a folder with its loader, and its case in `PointTrackerSettings`.

## Components

| Component | Description |
| --------- | ----------- |
| [cotracker3/](./cotracker3/README.md) | CoTracker3 offline and online. |
| [tapir/](./tapir/README.md) | TAPIR and BootsTAPIR offline. |
| [causal_tapir/](./causal_tapir/README.md) | Causal BootsTAPIR over streams. |
| [tapnext/](./tapnext/README.md) | BootsTAPNext and TAPNext++ offline and over streams. |
| [alltracker/](./alltracker/README.md) | AllTracker, dense flow read at the queried points. |
| [stream_replay/](./stream_replay/README.md) | Offline tracking with a streaming model. |
| [video_tracking_model.py](./video_tracking_model.py) | `VideoTrackingModel`: tracks query points through a whole video. |
| [stream_tracking_model.py](./stream_tracking_model.py) | `StreamTrackingModel`: starts the state of a stream. |
| [stream_tracking_state.py](./stream_tracking_state.py) | `StreamTrackingState`: takes frames and new points, returns the frames that settled. |
| [backend_loader.py](./backend_loader.py) | `BackendLoader`: shared loading and export of a backend's graphs. |
| [tracker_loader.py](./tracker_loader.py) | `TrackerLoader`: what settings need of a loader. |
