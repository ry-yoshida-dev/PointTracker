# cowtracker2

## Overview

**Noncommercial research use only.** CoWTracker2
([facebookresearch/cowtracker2](https://github.com/facebookresearch/cowtracker2)), its weights and the package this
backend runs on are under the
[FAIR Noncommercial Research License](https://github.com/facebookresearch/cowtracker2/blob/main/LICENSE), which forbids
using them, or any output or result of them such as tracks, in connection with commercial uses or for anything other than
noncommercial research. The code of this folder only calls that package and is MIT like the rest of PointTracker; the
extra installs the package. Its image encoder is under the
[DINOv3 License](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md) as well.

CoWTracker2 encodes the frames of a clip together, then refines the positions of points by comparing features at their
current estimates. Besides positions and visibility it gives a motion score: the probability that a point has moved in
the world since its query frame, rather than only in the image because the camera moved. `PointTracks.motion_scores`,
`PointFrame.motion_scores` and their `is_moving()`, with the authors' threshold of 0.5, give it.

It tracks whole videos only, both forward and backward from each query frame. As the authors do, it tracks the points
of a query frame together with support points around them, and cuts videos of more than 125 frames into windows. A point
queried on the last frame is not tracked by a forward run, nor is any point of a video of one frame; there it has its
queried position, visible and not moving.

`execution.precision` is that of matrix products and convolutions only, everything else staying in float32. The preset
takes `bfloat16`, as the authors do, which halves the 3.9 GB of weights; `float32` is much faster on a CPU. `float16`
is refused. The authors give 20 GB of GPU memory for 100 frames. `parameters.window_length` bounds the frames encoded together, and
`execution.batch_size` those turned into feature maps at once, about 0.9 GB each in float32 on a CPU; the preset takes the
authors' 8, and fewer change nothing but the time.
Exports are made in float32, and tracking with one needs the extra too, as the tracking logic is in its package.

## Components

| Component | Description |
| --------- | ----------- |
| [parameters.py](./parameters.py) | `CowTracker2Parameters`: support points, windows and largest group of points of the settings. |
| [weights.py](./weights.py) | `COWTRACKER2_WEIGHTS`: the released checkpoint with its licenses. |
| [loader.py](./loader.py) | `CowTracker2BackendLoader`: turns a checkpoint or an export into the offline model. |
| [checkpoint_configuration.py](./checkpoint_configuration.py) | `CowTracker2CheckpointConfiguration`: frame size of a checkpoint, saved with its exports. |
| [device_placement.py](./device_placement.py) | `CowTracker2DevicePlacement`: applies the precision to matrix products only. |
| [model_runtimes.py](./model_runtimes.py) | `CowTracker2ModelRuntimes`: names the models of a checkpoint and calls them for the video tracker of the package. |
| [offline_model.py](./offline_model.py) | `CowTracker2OfflineTrackingModel`: a whole video, with motion scores. |
