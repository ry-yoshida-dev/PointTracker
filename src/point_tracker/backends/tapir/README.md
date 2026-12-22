# tapir

## Overview

TAPIR and BootsTAPIR ([google-deepmind/tapnet](https://github.com/google-deepmind/tapnet), Apache 2.0) over a whole
video: an initial estimate per point, refined on one or more feature levels, as in the authors' model. Points are
independent and run in batches.

## Components

| Component | Description |
| --------- | ----------- |
| [backend_loader.py](./backend_loader.py) | `TapirBackendLoader`: loads a checkpoint or export as an offline model. |
| [configuration.py](./configuration.py) | `TapirConfiguration`: model size and refinement iterations kept in exports. |
| [feature_levels.py](./feature_levels.py) | `FeatureLevels`: the initial and refinement level resolutions. |
| [level_size.py](./level_size.py) | `LevelSize`: one level resolution and the suffix of its graph roles. |
| [graph_runtimes.py](./graph_runtimes.py) | `TapirGraphRuntimes`: encoder, query sampler, initial estimator and track refiner per level. |
| [logits.py](./logits.py) | `TapirLogits`: occlusion and expected distance logits turned into visibility scores. |
| [video_tracking_model.py](./video_tracking_model.py) | `TapirVideoTrackingModel`: the offline tracking recipe. |
