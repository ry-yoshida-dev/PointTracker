# cotracker3

## Overview

CoTracker3 ([facebookresearch/co-tracker](https://github.com/facebookresearch/co-tracker), CC BY-NC 4.0) through the
modules of the [co-tracker fork](https://github.com/ry-yoshida-dev/co-tracker). The offline checkpoint refines the
whole video in one window; the online checkpoint slides windows over a stream, so each frame settles about half a
window late, and offline tracking replays the stream.

## Components

| Component | Description |
| --------- | ----------- |
| [parameters.py](./parameters.py) | `CoTracker3Parameters`: iterations and support grid of the settings. |
| [weights.py](./weights.py) | `COTRACKER3_WEIGHTS`: the checkpoints of `facebook/cotracker3`, with their sources. |
| [loader.py](./loader.py) | `CoTracker3BackendLoader`: turns an offline or online checkpoint or export into its models. |
| [checkpoint_configuration.py](./checkpoint_configuration.py) | `CoTracker3CheckpointConfiguration`: window length, model size and iterations of a checkpoint, saved with its exports, and the support grid laid out at that size. |
| [model_runtimes.py](./model_runtimes.py) | `CoTracker3ModelRuntimes`: names the models of a checkpoint and calls the frame encoder, track feature sampler and window refiner. |
| [frame_adapter.py](./frame_adapter.py) | `CoTracker3FrameAdapter`: resizes frames as CoTracker3 takes them. |
| [window_tracks.py](./window_tracks.py) | `CoTracker3WindowTracks`: refined tracks and logits of one sliding window. |
| [video_model.py](./video_model.py) | `CoTracker3VideoTrackingModel`: the offline checkpoint over a whole video. |
| [stream_tracker.py](./stream_tracker.py) | `CoTracker3StreamTracker`: one stream, with windows sliding over its frames. |
