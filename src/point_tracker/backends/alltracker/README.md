# alltracker

## Overview

AllTracker ([aharley/alltracker](https://github.com/aharley/alltracker), MIT) through the graphs of the
[alltracker fork](https://github.com/ry-yoshida-dev/alltracker): dense flow from an anchor frame over sliding windows,
read at the queried points. Streams settle frames exactly as offline forward tracking. The refiner's memory grows
quickly with the frame size; set `parameters.model_size` to bound it.

## Components

| Component | Description |
| --------- | ----------- |
| [backend_loader.py](./backend_loader.py) | `AllTrackerBackendLoader`: loads a checkpoint or export as offline and streaming models. |
| [configuration.py](./configuration.py) | `AllTrackerConfiguration`: window length, step and refinement iterations. |
| [graph_runtimes.py](./graph_runtimes.py) | `AllTrackerGraphRuntimes`: encoder and window refiner. |
| [refined_window.py](./refined_window.py) | `RefinedWindow`: dense estimates of a window and its coarse state. |
| [anchor_run.py](./anchor_run.py) | `AnchorRun`: the points of one anchor frame tracked window by window. |
| [run_slot.py](./run_slot.py) | `RunSlot`: a run of a stream with its pending estimates. |
| [video_tracking_model.py](./video_tracking_model.py) | `AllTrackerVideoTrackingModel`: forward and backward runs per query frame. |
| [stream_tracking_model.py](./stream_tracking_model.py) | `AllTrackerStreamTrackingModel`: starts streams. |
| [stream_tracking_state.py](./stream_tracking_state.py) | `AllTrackerStreamTrackingState`: runs per query frame over pushed frames. |
