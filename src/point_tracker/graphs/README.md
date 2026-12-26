# graphs

## Overview

The graphs a backend splits its model into: the checkpoint they are read from, how each is specified, run on batches
of frames, exported and recorded in the manifest a loader reads back. The ONNX conversion and Triton repository layout
themselves come from `inference_engine`.

## Components

| Component | Description |
| --------- | ----------- |
| [checkpoint_file.py](./checkpoint_file.py) | `CheckpointFile`: resolves a local path or a file on the Hugging Face Hub with a `ModelDownloader`, checking its use. |
| [graph_specification.py](./graph_specification.py) | `GraphSpecification`: a module to run or export with its role, example inputs, output names and dynamic axes. |
| [loaded_graphs.py](./loaded_graphs.py) | `LoadedGraphs`: the graph specifications of a checkpoint with its configuration. |
| [batched_graph.py](./batched_graph.py) | `BatchedGraph`: a graph taking frames, run batch by batch. |
| [export_targets.py](./export_targets.py) | `ExportTargets`: the ONNX file or Triton repository targets of graphs taking a batch of frames and of the others. |
| [manifest.py](./manifest.py) | `TrackerExportManifest`: backend, runtime, graph names, backend configuration and source checkpoint of an export directory. |
