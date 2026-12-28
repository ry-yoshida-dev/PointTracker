# backends

## Overview

The backends behind `PointTracker`, one folder each, with everything only that backend uses. A backend has a parameter
dataclass, a `VideoTrackingModel` for whole videos and, when it can track causally, a `StreamTracker`; both
return `TrackEstimate`s that the session and stream turn into results. Its `BackendLoader` subclass splits a checkpoint
into models, which PyTorch, ONNX Runtime and Triton all run under the same tracking code. Files beside the folders are
what several backends share. Only the loader of the chosen backend is imported.

To add a backend, add its folder, its `TrackerBackend` member with its `loader`, and its presets to
[config/](../config/README.md).

Whether the terms of training data reach trained weights is legally unsettled, so what they leave open, or what is not
published, is `Permission.UNSPECIFIED` in the weights rather than guessed:

| Terms | Checkpoints | Source | Commercial use | Non-research use |
| ----- | ----------- | ------ | -------------- | ---------------- |
| CC BY-NC 4.0 | CoTracker3 | model card of `facebook/cotracker3` | prohibited | allowed |
| Apache-2.0 | TAPIR, BootsTAPIR, BootsTAPNext, TAPNext++ | model card of `google/tapnet` | allowed | allowed |
| MIT | AllTracker | model card of `aharley/alltracker` | allowed | allowed |
| ImageNet-1K (backbone pre-training) | `alltracker`, `alltracker-kubric` | `license_kit.DatasetTerms` | unspecified | unspecified |
| Unestablished training data | all but `tapir-panning`, `alltracker-kubric` and `alltracker-tiny-kubric` | unpublished real videos, or datasets `license_kit` defines no terms for | unspecified | unspecified |

Every checkpoint is also trained on Kubric renderings, which add no terms here: the generator and its datasets are
published in an Apache-2.0 repository without separate ones.

## Components

| Component | Description |
| --------- | ----------- |
| [cotracker3/](./cotracker3/README.md) | CoTracker3, offline and online. |
| [tapir/](./tapir/README.md) | TAPIR and BootsTAPIR, offline. |
| [causal_tapir/](./causal_tapir/README.md) | Causal BootsTAPIR over streams. |
| [tapnext/](./tapnext/README.md) | BootsTAPNext and TAPNext++, offline and over streams. |
| [alltracker/](./alltracker/README.md) | AllTracker, dense flow read at the queried points. |
| [backend.py](./backend.py) | `TrackerBackend`: the backends, each giving its `loader`. |
| [weights.py](./weights.py) | `TRACKER_WEIGHTS`: the catalog of the checkpoints of every backend. |
| [tapnet_weights.py](./tapnet_weights.py) | `TAPNET_WEIGHTS`: the checkpoints of `google/tapnet`, which TAPIR, causal TAPIR and TAPNext share. |
| [checkpoint_repository.py](./checkpoint_repository.py) | `CheckpointRepository`: a pinned Hub repository, declaring each of its checkpoints. |
| [unestablished_training_data.py](./unestablished_training_data.py) | `UNESTABLISHED_TRAINING_DATA`: the terms of training data that is unpublished or that `license_kit` does not define. |
| [video_model.py](./video_model.py) | `VideoTrackingModel`: what a backend implements to track a whole video. |
| [stream_tracker.py](./stream_tracker.py) | `StreamTracker`: what a backend implements to stream; takes frames and points, returns settled frames. |
| [estimate.py](./estimate.py) | `TrackEstimate`: positions and visibility a backend estimates on consecutive frames, before point identifiers. |
| [stream_replay.py](./stream_replay.py) | `StreamReplayVideoTrackingModel`: tracks a whole video with a streaming model (CoTracker3 online, causal TAPIR). |
| [loader.py](./loader.py) | `BackendLoader`: checks the parameters of a backend and loads its tracking models from a checkpoint or an export. |
| [model_runtimes.py](./model_runtimes.py) | `ModelRuntimes`: the models of a checkpoint, run by any runtime, frames in batches. |
| [requested_model_size.py](./requested_model_size.py) | `RequestedModelSize`: the `model_size` parameter, both sides `null` for the backend's own size. |
| [frame_window.py](./frame_window.py) | `FrameWindow`: per-frame items of a window sliding over a stream (CoTracker3 and AllTracker). |
| [frame_adapter.py](./frame_adapter.py) | `FrameAdapter`: resizes frames for a model and maps coordinates between frame and model. |
| [tapnet_frame_adapter.py](./tapnet_frame_adapter.py) | `TapnetFrameAdapter`: resizes and scales frames as TAPIR, causal TAPIR and TAPNext take them. |
| [tapir_parameters.py](./tapir_parameters.py) | `TapirParameters`: iterations, model size and point batch size of TAPIR and causal TAPIR. |
| [tapir_logits.py](./tapir_logits.py) | `TapirLogits`: visibility scores from the logits of TAPIR and causal TAPIR. |
