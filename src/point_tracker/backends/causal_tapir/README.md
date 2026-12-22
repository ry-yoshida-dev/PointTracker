# causal_tapir

## Overview

Causal BootsTAPIR ([google-deepmind/tapnet](https://github.com/google-deepmind/tapnet), Apache 2.0) over a stream:
every frame settles as it arrives, and a point starts on the frame it is added on, as in the authors' online model.
Offline tracking replays the stream.

## Components

| Component | Description |
| --------- | ----------- |
| [backend_loader.py](./backend_loader.py) | `CausalTapirBackendLoader`: loads a checkpoint or export as a streaming model and its replay. |
| [configuration.py](./configuration.py) | `CausalTapirConfiguration`: model size and the shape of the causal history. |
| [history.py](./history.py) | `CausalHistory`: query features and convolution histories of the points. |
| [graph_runtimes.py](./graph_runtimes.py) | `CausalTapirGraphRuntimes`: query encoder and step. |
| [stream_tracking_model.py](./stream_tracking_model.py) | `CausalTapirStreamTrackingModel`: starts streams. |
| [stream_tracking_state.py](./stream_tracking_state.py) | `CausalTapirStreamTrackingState`: one step per frame over every point. |
