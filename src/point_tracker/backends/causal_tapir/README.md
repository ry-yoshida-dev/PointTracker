# causal_tapir

## Overview

Causal BootsTAPIR ([google-deepmind/tapnet](https://github.com/google-deepmind/tapnet), Apache 2.0) over a stream:
every frame settles as it arrives, and a point starts on the frame it is added on, as in the authors' online model.
Offline tracking replays the stream.

## Components

| Component | Description |
| --------- | ----------- |
| [loader.py](./loader.py) | `CausalTapirBackendLoader`: turns a checkpoint or export into its streams and their replay over videos. |
| [checkpoint_configuration.py](./checkpoint_configuration.py) | `CausalTapirCheckpointConfiguration`: model size, iterations and history shape of a checkpoint, saved with its exports. |
| [model_runtimes.py](./model_runtimes.py) | `CausalTapirModelRuntimes`: names the models of a checkpoint and calls the query encoder and the step of one frame. |
| [history.py](./history.py) | `CausalTapirPointHistory`: features and convolution history kept of each point between frames. |
| [stream_state.py](./stream_state.py) | `CausalTapirStreamTrackingState`: one stream, with one step per frame over every point. |
