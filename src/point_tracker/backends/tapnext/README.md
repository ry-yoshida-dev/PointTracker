# tapnext

## Overview

BootsTAPNext and TAPNext++ ([google-deepmind/tapnet](https://github.com/google-deepmind/tapnet), Apache 2.0) through
one step graph per frame with explicit recurrent state. Offline tracking follows the authors' evaluation; streams
also accept points added after the first frame, which the authors' model cannot do. Use a 512x512 model size for
`tapnextpp_512.ckpt`.

## Components

| Component | Description |
| --------- | ----------- |
| [parameters.py](./parameters.py) | `TapNextParameters`: model size and certainty weighting of the settings. |
| [loader.py](./loader.py) | `TapNextBackendLoader`: turns a checkpoint or export into the offline and streaming models. |
| [checkpoint_configuration.py](./checkpoint_configuration.py) | `TapNextCheckpointConfiguration`: model size, coordinate space and state shapes of a checkpoint, saved with its exports. |
| [graph_role.py](./graph_role.py) | `TapNextGraphRole`: names of the graphs a checkpoint is split into. |
| [tensor_name.py](./tensor_name.py) | `TapNextTensorName`: names of the inputs and outputs of the graphs. |
| [graph_runtimes.py](./graph_runtimes.py) | `TapNextGraphRuntimes`: calls the step of one frame and the certainty head. |
| [recurrent_state.py](./recurrent_state.py) | `TapNextRecurrentState`: the state carried between frames, growing with new queries. |
| [step_prediction.py](./step_prediction.py) | `TapNextStepPrediction`: predictions of one frame. |
| [recurrent_run.py](./recurrent_run.py) | `TapNextRecurrentRun`: one run over consecutive frames, holding queries and state. |
| [video_model.py](./video_model.py) | `TapNextVideoTrackingModel`: tracks a whole video as the authors evaluate it. |
| [stream_model.py](./stream_model.py) | `TapNextStreamTrackingModel`: starts streams. |
| [stream_state.py](./stream_state.py) | `TapNextStreamTrackingState`: one stream, with one step per frame. |
