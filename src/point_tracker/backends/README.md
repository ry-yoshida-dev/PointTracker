# backends

## Overview

The backends behind the trackers, one folder each, with everything only that backend uses. A backend has a parameter
dataclass, an `OfflineTrackingModel` for whole videos and, when it can track online, an `OnlineTrackingModel`; both
return `TrackEstimate`s that the trackers turn into results. Its `BackendLoader` subclass splits a checkpoint
into models, which PyTorch, ONNX Runtime and Triton all run under the same tracking code. Files beside the folders are
what several backends share. Only the loader of the chosen backend is imported.

To add a backend, add its folder, its `TrackerBackend` member with its `loader`, and its presets to
[config/](../config/README.md).

Whether the terms of training data reach trained weights is legally unsettled, so what they leave open, or what is not
published, is `Permission.UNSPECIFIED` in the weights rather than guessed:

| Terms | Checkpoints | Source | Commercial use | Non-research use |
| ----- | ----------- | ------ | -------------- | ---------------- |
| CC BY-NC 4.0 | CoTracker3, VimoTracker-Fast | model cards of `facebook/cotracker3` and `CompVis/vimo-tracker` | prohibited | allowed |
| Apache-2.0 | TAPIR, BootsTAPIR, BootsTAPNext, TAPNext++, on which VimoTracker-Fast builds | model card of `google/tapnet` | allowed | allowed |
| MIT | AllTracker, Track-On-R | model cards of `aharley/alltracker` and `gorkaydemir/track_on_r` | allowed | allowed |
| FAIR Noncommercial Research License | CoWTracker2 | `LICENSE` of `facebookresearch/cowtracker2` | prohibited, that of tracks included | prohibited, likewise |
| DINOv3 License | DINOv3 backbone of Track-On-R, image encoder of CoWTracker2 | `LICENSE.md` of `facebookresearch/dinov3` | conditional: no military, weapon, nuclear or espionage use | conditional, likewise |
| ImageNet-1K, for `track-on-r` and `cowtracker2` also ImageNet-21K (backbone pre-training) | `alltracker`, `alltracker-kubric`, `track-on-r`, `cowtracker2` | `license_kit.DatasetTerms` | unspecified | unspecified |
| Unestablished training data | all but `tapir-panning`, `alltracker-kubric` and `alltracker-tiny-kubric` | unpublished real videos, or datasets `license_kit` defines no terms for | unspecified | unspecified |

Every checkpoint is also trained on Kubric renderings, which add no terms here: the generator and its datasets are
published in an Apache-2.0 repository without separate ones.

## Components

| Component | Description |
| --------- | ----------- |
| [cotracker3/](./cotracker3/README.md) | CoTracker3, offline and online. |
| [tapir/](./tapir/README.md) | TAPIR and BootsTAPIR, offline. |
| [causal_tapir/](./causal_tapir/README.md) | Causal BootsTAPIR, online. |
| [tapnext/](./tapnext/README.md) | BootsTAPNext, TAPNext++ and VimoTracker-Fast, offline and online. |
| [alltracker/](./alltracker/README.md) | AllTracker, dense flow read at the queried points. |
| [track_on/](./track_on/README.md) | Track-On-R, online, on a DINOv3 backbone. |
| [cowtracker2/](./cowtracker2/README.md) | CoWTracker2, offline, with motion scores; noncommercial research only. |
| [backend.py](./backend.py) | `TrackerBackend`: the backends, each giving its `loader`. |
| [weights.py](./weights.py) | `TRACKER_WEIGHTS`: the catalog of the checkpoints of every backend. |
| [tapnet_weights.py](./tapnet_weights.py) | `TAPNET_WEIGHTS`: the checkpoints of `google/tapnet`, which TAPIR, causal TAPIR and TAPNext share. |
| [checkpoint_format.py](./checkpoint_format.py) | `CheckpointFormat`: tells safetensors from pickled checkpoints by the file name. |
| [checkpoint_repository.py](./checkpoint_repository.py) | `CheckpointRepository`: a pinned Hub repository, declaring each of its checkpoints and other files. |
| [dinov3_license.py](./dinov3_license.py) | `DINOV3_LICENSE`: the terms of Meta's DINOv3 License, which `license_kit` does not define. |
| [fair_noncommercial_license.py](./fair_noncommercial_license.py) | `FAIR_NONCOMMERCIAL_LICENSE`: the terms of Meta's FAIR Noncommercial Research License, which `license_kit` does not define. |
| [unestablished_training_data.py](./unestablished_training_data.py) | `UNESTABLISHED_TRAINING_DATA`: the terms of training data that is unpublished or that `license_kit` does not define. |
| [offline_model.py](./offline_model.py) | `OfflineTrackingModel`: what a backend implements to track a whole video. |
| [online_model.py](./online_model.py) | `OnlineTrackingModel`: what a backend implements to track frame by frame; takes frames and points, returns settled frames. |
| [estimate.py](./estimate.py) | `TrackEstimate`: positions, visibility and optionally motion a backend estimates on consecutive frames, before point identifiers. |
| [online_replay.py](./online_replay.py) | `OnlineReplayTrackingModel`: tracks a whole video with an online model (CoTracker3 online, causal TAPIR, Track-On). |
| [loader.py](./loader.py) | `BackendLoader`: checks the parameters of a backend and loads its tracking models from a checkpoint or an export. |
| [model_runtimes.py](./model_runtimes.py) | `ModelRuntimes`: the models of a checkpoint, run by any runtime, frames in batches. |
| [requested_model_size.py](./requested_model_size.py) | `RequestedModelSize`: the `model_size` parameter, both sides `null` for the backend's own size. |
| [frame_window.py](./frame_window.py) | `FrameWindow`: per-frame items of a window sliding over a video (CoTracker3 and AllTracker). |
| [frame_adapter.py](./frame_adapter.py) | `FrameAdapter`: resizes frames for a model and maps coordinates between frame and model. |
| [half_pixel_frame_adapter.py](./half_pixel_frame_adapter.py) | `HalfPixelFrameAdapter`: maps coordinates for models placing pixel centers at +0.5 (the tapnet models and Track-On). |
| [tapnet_frame_adapter.py](./tapnet_frame_adapter.py) | `TapnetFrameAdapter`: resizes and scales frames as TAPIR, causal TAPIR and TAPNext take them. |
| [tapir_parameters.py](./tapir_parameters.py) | `TapirParameters`: iterations, model size and point batch size of TAPIR and causal TAPIR. |
| [tapir_logits.py](./tapir_logits.py) | `TapirLogits`: visibility scores from the logits of TAPIR and causal TAPIR. |
