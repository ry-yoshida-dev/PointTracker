# export

## Overview

Exports of checkpoints, loaded in place of them by `TrackerLoader`. An export directory holds the models a checkpoint is
split into and a record with what the tracking logic around them needs.

## Components

| Component | Description |
| --------- | ----------- |
| [models.py](./models.py) | `ExportedTrackerModels`: backend, runtime, model names, configuration and source checkpoint of an export. |
| [onnx/](./onnx/README.md) | `TrackerExporter`: writes the models as ONNX files or a Triton model repository. |
