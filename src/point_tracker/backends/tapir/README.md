# tapir

## Overview

TAPIR and BootsTAPIR ([google-deepmind/tapnet](https://github.com/google-deepmind/tapnet), Apache 2.0) over a whole
video: an initial estimate per point, refined on one or more feature levels, as in the authors' model. Points are
independent and run in batches. The encoder, sampler and refiner are one graph per level, so their names end with its
resolution, e.g. `track_refiner_32x32`.

## Components

| Component | Description |
| --------- | ----------- |
| [parameters.py](./parameters.py) | `TapirParameters`: iterations, model size and batch sizes of the settings. |
| [loader.py](./loader.py) | `TapirBackendLoader`: turns a checkpoint or export into the offline model. |
| [checkpoint_configuration.py](./checkpoint_configuration.py) | `TapirCheckpointConfiguration`: model size and iterations of a checkpoint, saved with its exports. |
| [graph_role.py](./graph_role.py) | `TapirGraphRole`: names of the graphs a checkpoint is split into. |
| [tensor_name.py](./tensor_name.py) | `TapirTensorName`: names of the inputs and outputs of the graphs. |
| [graph_runtimes.py](./graph_runtimes.py) | `TapirGraphRuntimes`: calls the encoder, query sampler, initial estimator and track refiner. |
| [feature_levels.py](./feature_levels.py) | `TapirFeatureLevels`: the resolutions frames are encoded at for a model size. |
| [video_model.py](./video_model.py) | `TapirVideoTrackingModel`: tracks a whole video, points in batches. |
