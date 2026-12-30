# tapnext

## Overview

BootsTAPNext and TAPNext++ ([google-deepmind/tapnet](https://github.com/google-deepmind/tapnet), Apache 2.0) and
VimoTracker-Fast ([CompVis/vimo-tracker](https://github.com/CompVis/vimo-tracker), weights CC BY-NC 4.0), a TAPNext++
network distilled from a video diffusion model, through one step model per frame with explicit recurrent state. Offline tracking follows the authors' evaluation; online tracking
also accepts points added after the first frame, which the authors' model cannot do. Use a 512x512 model size for
`tapnextpp_512.ckpt`.

## Components

| Component | Description |
| --------- | ----------- |
| [parameters.py](./parameters.py) | `TapNextParameters`: model size and certainty weighting of the settings. |
| [weights.py](./weights.py) | `VIMO_WEIGHTS`: the VimoTracker-Fast checkpoint; those of `google/tapnet` are in [tapnet_weights.py](../tapnet_weights.py). |
| [loader.py](./loader.py) | `TapNextBackendLoader`: turns a checkpoint or export into the offline and online models. |
| [checkpoint_configuration.py](./checkpoint_configuration.py) | `TapNextCheckpointConfiguration`: model size, coordinate space and state shapes of a checkpoint, saved with its exports. |
| [model_runtimes.py](./model_runtimes.py) | `TapNextModelRuntimes`: names the models of a checkpoint and calls the step of one frame and the certainty head. |
| [recurrent_state.py](./recurrent_state.py) | `TapNextRecurrentState`: the state carried between frames, growing with new queries. |
| [recurrent_run.py](./recurrent_run.py) | `TapNextRecurrentRun`: one run over consecutive frames, holding queries and state. |
| [offline_model.py](./offline_model.py) | `TapNextOfflineTrackingModel`: tracks a whole video as the authors evaluate it. |
| [online_model.py](./online_model.py) | `TapNextOnlineTrackingModel`: one video frame by frame, with one step per frame. |
