# track_on

## Overview

Track-On-R ([gorkaydemir/track_on](https://github.com/gorkaydemir/track_on), code and weights MIT) through one step per
frame with an explicit memory of past frames, on features of a DINOv3 ViT-S+/16
([DINOv3 License](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md)). It is an online model; a whole
video is replayed frame by frame, which gives the same tracks. The frames before a query frame are tracked by replaying
the reversed video, which the authors' predictor does not do.

The checkpoint leaves out the backbone, which the catalog therefore downloads as a second file from
[facebook/dinov3-vits16plus-pretrain-lvd1689m](https://huggingface.co/facebook/dinov3-vits16plus-pretrain-lvd1689m).
That repository is gated: accept its license on the Hub and log in, or name a local copy of both files, the checkpoint
as `weights.name` and the backbone as `parameters.backbone_file`. A `backbone_file` also goes before the one of the
catalog, and is needed with every checkpoint outside the catalog, whose `weights.license` must then cover both files.

As in the authors' predictor, a grid of 20x20 support points is tracked from the first frame of the video on, next to
the queried points and never returned. Every frame is therefore encoded, even before the first query; with
`support_grid_size: 0` such frames cost nothing. Points are tracked jointly, so tracks depend slightly on which others
are tracked. Keep `execution.precision` at `float32`: the models return positions in pixels, which half precision
rounds to a fraction of one.

## Components

| Component | Description |
| --------- | ----------- |
| [parameters.py](./parameters.py) | `TrackOnParameters`: backbone file, support grid size and memory size of the settings. |
| [weights.py](./weights.py) | `TRACK_ON_WEIGHTS`: the Track-On-R checkpoint with its DINOv3 backbone. |
| [loader.py](./loader.py) | `TrackOnBackendLoader`: turns a checkpoint and its backbone, or an export, into the offline and online models. |
| [checkpoint_configuration.py](./checkpoint_configuration.py) | `TrackOnCheckpointConfiguration`: frame and memory size of a checkpoint, saved with its exports. |
| [model_runtimes.py](./model_runtimes.py) | `TrackOnModelRuntimes`: names the models of a checkpoint and calls the frame encoder, the query sampler and the step. |
| [frame_adapter.py](./frame_adapter.py) | `TrackOnFrameAdapter`: resizes and scales frames as the authors do, without antialiasing. |
| [support_grid.py](./support_grid.py) | `TrackOnSupportGrid`: the context points tracked from the first frame on. |
| [memory.py](./memory.py) | `TrackOnMemory`: what every point remembers of past frames, growing with new points. |
| [online_model.py](./online_model.py) | `TrackOnOnlineTrackingModel`: one video frame by frame, with one step per frame. |
