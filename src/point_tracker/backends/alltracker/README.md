# alltracker

## Overview

AllTracker ([aharley/alltracker](https://github.com/aharley/alltracker), MIT) through the modules of the
[alltracker fork](https://github.com/ry-yoshida-dev/alltracker): dense flow from an anchor frame over sliding windows,
read at the queried points. Online tracking settles frames exactly as offline forward tracking. The refiner's memory grows
quickly with the frame size; set `model_size` to bound it.

## Components

| Component | Description |
| --------- | ----------- |
| [parameters.py](./parameters.py) | `AllTrackerParameters`: iterations and model size of the settings. |
| [weights.py](./weights.py) | `ALLTRACKER_WEIGHTS`: the checkpoints of `aharley/alltracker`, with their sources. |
| [loader.py](./loader.py) | `AllTrackerBackendLoader`: turns a checkpoint or export into the offline and online models. |
| [checkpoint_configuration.py](./checkpoint_configuration.py) | `AllTrackerCheckpointConfiguration`: window length, step and iterations of a checkpoint, saved with its exports. |
| [model_runtimes.py](./model_runtimes.py) | `AllTrackerModelRuntimes`: names the models of a checkpoint and calls the frame encoder and the window refiner. |
| [frame_adapter.py](./frame_adapter.py) | `AllTrackerFrameAdapter`: resizes and pads frames as AllTracker takes them. |
| [window_flows.py](./window_flows.py) | `AllTrackerWindowFlows`: dense flow of one window and what the next window starts from. |
| [anchor_run.py](./anchor_run.py) | `AllTrackerAnchorRun`: the points of one query frame, tracked window by window. |
| [online_anchor_run.py](./online_anchor_run.py) | `AllTrackerOnlineAnchorRun`: an anchor run of an online model with its estimates not yet returned. |
| [offline_model.py](./offline_model.py) | `AllTrackerOfflineTrackingModel`: tracks a whole video, forward and backward from each query frame. |
| [online_model.py](./online_model.py) | `AllTrackerOnlineTrackingModel`: one video frame by frame, with one anchor run per query frame. |
