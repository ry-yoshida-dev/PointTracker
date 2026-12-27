# export

## Overview

Exports of checkpoints, loaded in place of them by `TrackerLoader`. An export directory holds the models a checkpoint is
split into and a manifest with what the tracking logic around them needs.

## Components

| Component | Description |
| --------- | ----------- |
| [manifest.py](./manifest.py) | `TrackerExportManifest`: backend, runtime, model names, configuration and source checkpoint of an export. |
| [onnx/](./onnx/README.md) | `TrackerExporter`: writes the models as ONNX files or a Triton model repository. |
