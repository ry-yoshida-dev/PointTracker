# tapnext

## Overview

BootsTAPNext and TAPNext++ ([google-deepmind/tapnet](https://github.com/google-deepmind/tapnet), Apache 2.0) through
one step graph per frame with explicit recurrent state. Offline tracking follows the authors' evaluation; streams
also accept points added after the first frame, which the authors' model cannot do. Use a 512x512 model size for
`tapnextpp_512.ckpt`.

## Components

| Component | Description |
| --------- | ----------- |
| [backend_loader.py](./backend_loader.py) | `TapNextBackendLoader`: loads a checkpoint or export as offline and streaming models. |
| [configuration.py](./configuration.py) | `TapNextConfiguration`: model size, coordinate space and state shapes. |
| [graph_runtimes.py](./graph_runtimes.py) | `TapNextGraphRuntimes`: step and certainty. |
| [step_output.py](./step_output.py) | `StepOutput`: predictions of one frame. |
| [recurrent_state.py](./recurrent_state.py) | `RecurrentState`: the state between frames, growing with new queries. |
| [recurrence.py](./recurrence.py) | `Recurrence`: one run over consecutive frames. |
| [video_tracking_model.py](./video_tracking_model.py) | `TapNextVideoTrackingModel`: the authors' evaluation over a whole video. |
| [stream_tracking_model.py](./stream_tracking_model.py) | `TapNextStreamTrackingModel`: starts streams. |
| [stream_tracking_state.py](./stream_tracking_state.py) | `TapNextStreamTrackingState`: one step per frame. |
