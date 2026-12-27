# drift_backend

## Overview

A toy backend with one exportable graph, to test loading and exporting without a real checkpoint.

## Components

| Component | Description |
| --------- | ----------- |
| [loader.py](./loader.py) | `DriftLoader`: gives the graph and assembles the model. |
| [module.py](./module.py) | `DriftModule`: the graph, moving points at a constant velocity. |
| [configuration.py](./configuration.py) | `DriftConfiguration`: the visibility score, saved with exports. |
| [video_model.py](./video_model.py) | `GraphDriftModel`: tracks a whole video with the graph. |
