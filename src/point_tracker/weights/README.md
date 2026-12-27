# weights

## Overview

Where the checkpoints come from. `TRACKER_WEIGHTS` is the [ModelDownloader](https://github.com/ry-yoshida-dev/ModelDownloader)
`ModelCatalog` of every checkpoint the presets name: its Hugging Face file pinned to a commit, SHA-256 digest and size,
the weights license, the training data whose terms join it, and the origin to credit. `weights_path` names them by Hub
path; the catalog lists them by `TrackerCheckpoint`.

Whether the terms of training data reach trained weights is legally unsettled, so what they leave open, or what is not
published, is `Permission.UNSPECIFIED` rather than guessed:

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
| [catalog.py](./catalog.py) | `TRACKER_WEIGHTS`: the catalog of the preset checkpoints. |
| [checkpoint.py](./checkpoint.py) | `TrackerCheckpoint`: the names of those checkpoints. |
| [checkpoint_file.py](./checkpoint_file.py) | `CheckpointFile`: finds the file of a `weights_path`, local or on the Hub, checking its use. |
| [checkpoint_repository.py](./checkpoint_repository.py) | `CheckpointRepository`: a pinned Hub repository, declaring each of its checkpoints. |
| [unestablished_training_data.py](./unestablished_training_data.py) | `UNESTABLISHED_TRAINING_DATA`: the terms of training data that is unpublished or that `license_kit` does not define. |
| [tables/](./tables/README.md) | The checkpoints of each repository, with their sources. |

## Examples

```python
from point_tracker import TRACKER_WEIGHTS, TrackerCheckpoint

weights = TRACKER_WEIGHTS.get(TrackerCheckpoint.COTRACKER3_SCALED_OFFLINE)
print(weights.origin.authors, weights.file.sources, weights.license)
```
