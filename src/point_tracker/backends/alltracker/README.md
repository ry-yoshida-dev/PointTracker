# alltracker

## Overview

AllTracker ([aharley/alltracker](https://github.com/aharley/alltracker), MIT) through the graphs of the
[alltracker fork](https://github.com/ry-yoshida-dev/alltracker): dense flow from an anchor frame over sliding windows,
read at the queried points. Streams settle frames exactly as offline forward tracking. The refiner's memory grows
quickly with the frame size; set `model_size` to bound it.

## Components

| Component | Description |
| --------- | ----------- |
| [parameters.py](./parameters.py) | `AllTrackerParameters`: iterations, model size and frame batch size of the settings. |
| [loader.py](./loader.py) | `AllTrackerBackendLoader`: turns a checkpoint or export into the offline and streaming models. |
| [checkpoint_configuration.py](./checkpoint_configuration.py) | `AllTrackerCheckpointConfiguration`: window length, step, iterations and frame size of a checkpoint, saved with its exports. |
| [graph_role.py](./graph_role.py) | `AllTrackerGraphRole`: names of the graphs a checkpoint is split into. |
| [tensor_name.py](./tensor_name.py) | `AllTrackerTensorName`: names of the inputs and outputs of the graphs. |
| [graph_runtimes.py](./graph_runtimes.py) | `AllTrackerGraphRuntimes`: calls the frame encoder and the window refiner. |
| [model_frame.py](./model_frame.py) | `AllTrackerModelFrame`: frames resized and padded as AllTracker takes them. |
| [window_flows.py](./window_flows.py) | `AllTrackerWindowFlows`: dense flow of one window and what the next window starts from. |
| [anchor_run.py](./anchor_run.py) | `AllTrackerAnchorRun`: the points of one query frame, tracked window by window. |
| [stream_anchor_run.py](./stream_anchor_run.py) | `AllTrackerStreamAnchorRun`: an anchor run of a stream with its estimates not yet returned. |
| [video_model.py](./video_model.py) | `AllTrackerVideoTrackingModel`: tracks a whole video, forward and backward from each query frame. |
| [stream_model.py](./stream_model.py) | `AllTrackerStreamTrackingModel`: starts streams. |
| [stream_state.py](./stream_state.py) | `AllTrackerStreamTrackingState`: one stream, with one anchor run per query frame. |
