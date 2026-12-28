# tapir

## Overview

TAPIR and BootsTAPIR ([google-deepmind/tapnet](https://github.com/google-deepmind/tapnet), Apache 2.0) over a whole
video: an initial estimate per point, refined on one or more feature levels, as in the authors' model. Points are
independent and run in batches. The encoder, sampler and refiner are one model per level, so their names end with its
resolution, e.g. `track_refiner_32x32`.

## Components

| Component | Description |
| --------- | ----------- |
| [loader.py](./loader.py) | `TapirBackendLoader`: turns a checkpoint or export into the offline model. |
| [checkpoint_configuration.py](./checkpoint_configuration.py) | `TapirCheckpointConfiguration`: model size and iterations of a checkpoint, saved with its exports. |
| [model_runtimes.py](./model_runtimes.py) | `TapirModelRuntimes`: names the models of a checkpoint and calls the encoder, query sampler, initial estimator and track refiner. |
| [feature_levels.py](./feature_levels.py) | `TapirFeatureLevels`: the resolutions frames are encoded at for a model size. |
| [offline_model.py](./offline_model.py) | `TapirOfflineTrackingModel`: tracks a whole video, points in batches. |
