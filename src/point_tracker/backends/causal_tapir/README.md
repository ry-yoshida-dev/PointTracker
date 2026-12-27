# causal_tapir

## Overview

Causal BootsTAPIR ([google-deepmind/tapnet](https://github.com/google-deepmind/tapnet), Apache 2.0) over a stream:
every frame settles as it arrives, and a point starts on the frame it is added on, as in the authors' online model.
Offline tracking replays the stream.

## Components

| Component | Description |
| --------- | ----------- |
| [parameters.py](./parameters.py) | `CausalTapirParameters`: iterations, model size and point batch size of the settings. |
| [loader.py](./loader.py) | `CausalTapirBackendLoader`: turns a checkpoint or export into the streaming model and its replay. |
| [checkpoint_configuration.py](./checkpoint_configuration.py) | `CausalTapirCheckpointConfiguration`: model size, iterations and history shape of a checkpoint, saved with its exports. |
| [graph_role.py](./graph_role.py) | `CausalTapirGraphRole`: names of the graphs a checkpoint is split into. |
| [tensor_name.py](./tensor_name.py) | `CausalTapirTensorName`: names of the inputs and outputs of the graphs. |
| [graph_runtimes.py](./graph_runtimes.py) | `CausalTapirGraphRuntimes`: calls the query encoder and the step of one frame. |
| [history.py](./history.py) | `CausalTapirPointHistory`: features and convolution history kept of each point between frames. |
| [stream_model.py](./stream_model.py) | `CausalTapirStreamTrackingModel`: starts streams. |
| [stream_state.py](./stream_state.py) | `CausalTapirStreamTrackingState`: one stream, with one step per frame over every point. |
