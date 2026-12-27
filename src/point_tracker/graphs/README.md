# graphs

## Overview

The graphs a backend splits its model into: how each is specified, run on batches of frames, and recorded in the
manifest a loader reads back. The export to ONNX files and Triton models is `GraphExporter` of `inference_engine`.

## Components

| Component | Description |
| --------- | ----------- |
| [specification.py](./specification.py) | `GraphSpecification`: a module to run or export with its role, example inputs, output names and dynamic axes. |
| [loaded.py](./loaded.py) | `LoadedGraphs`: the graph specifications of a checkpoint with its configuration. |
| [batched.py](./batched.py) | `BatchedGraph`: a graph taking frames, run batch by batch. |
| [export_manifest.py](./export_manifest.py) | `TrackerExportManifest`: backend, runtime, graph names, configuration and source checkpoint of an export directory. |
