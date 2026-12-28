# causal_tapir

## Overview

Causal BootsTAPIR ([google-deepmind/tapnet](https://github.com/google-deepmind/tapnet), Apache 2.0) frame by frame:
every frame settles as it arrives, and a point starts on the frame it is added on, as in the authors' online model.
Offline tracking replays the frames.

## Components

| Component | Description |
| --------- | ----------- |
| [loader.py](./loader.py) | `CausalTapirBackendLoader`: turns a checkpoint or export into its online model and the replay of it over videos. |
| [checkpoint_configuration.py](./checkpoint_configuration.py) | `CausalTapirCheckpointConfiguration`: model size, iterations and history shape of a checkpoint, saved with its exports. |
| [model_runtimes.py](./model_runtimes.py) | `CausalTapirModelRuntimes`: names the models of a checkpoint and calls the query encoder and the step of one frame. |
| [history.py](./history.py) | `CausalTapirPointHistory`: features and convolution history kept of each point between frames. |
| [online_model.py](./online_model.py) | `CausalTapirOnlineTrackingModel`: one video frame by frame, with one step per frame over every point. |
