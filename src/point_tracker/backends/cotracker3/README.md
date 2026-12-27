# cotracker3

## Overview

CoTracker3 ([facebookresearch/co-tracker](https://github.com/facebookresearch/co-tracker), CC BY-NC 4.0) through the
graphs of the [co-tracker fork](https://github.com/ry-yoshida-dev/co-tracker). The offline checkpoint refines the
whole video in one window; the online checkpoint slides windows over a stream, so each frame settles about half a
window late, and offline tracking replays the stream.

## Components

| Component | Description |
| --------- | ----------- |
| [parameters.py](./parameters.py) | `CoTracker3Parameters`: iterations, support grid and frame batch size of the settings. |
| [loader.py](./loader.py) | `CoTracker3BackendLoader`: turns an offline or online checkpoint or export into its models. |
| [checkpoint_configuration.py](./checkpoint_configuration.py) | `CoTracker3CheckpointConfiguration`: window length, model size and iterations of a checkpoint, saved with its exports. |
| [graph_role.py](./graph_role.py) | `CoTracker3GraphRole`: names of the graphs a checkpoint is split into. |
| [tensor_name.py](./tensor_name.py) | `CoTracker3TensorName`: names of the inputs and outputs of the graphs. |
| [graph_runtimes.py](./graph_runtimes.py) | `CoTracker3GraphRuntimes`: calls the frame encoder, track feature sampler and window refiner. |
| [model_frame.py](./model_frame.py) | `CoTracker3ModelFrame`: frames resized as CoTracker3 takes them. |
| [support_grid.py](./support_grid.py) | `CoTracker3SupportGrid`: context points tracked next to the queried ones. |
| [window_tracks.py](./window_tracks.py) | `CoTracker3WindowTracks`: refined tracks and logits of one sliding window. |
| [video_model.py](./video_model.py) | `CoTracker3VideoTrackingModel`: the offline checkpoint over a whole video. |
| [stream_model.py](./stream_model.py) | `CoTracker3StreamTrackingModel`: starts streams of the online checkpoint. |
| [stream_state.py](./stream_state.py) | `CoTracker3StreamTrackingState`: one stream, with windows sliding over its frames. |
