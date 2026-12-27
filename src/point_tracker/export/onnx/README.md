# onnx

## Overview

The ONNX export of a checkpoint, the same for every backend, through the exporter of
[InferenceEngine](https://github.com/ry-yoshida-dev/InferenceEngine).

## Components

| Component | Description |
| --------- | ----------- |
| [exporter.py](./exporter.py) | `TrackerExporter`: loads the checkpoint of settings and exports it. |
| [source.py](./source.py) | `TrackerOnnxSource`: the models and manifest of a loaded checkpoint, as the exporter takes them. |
