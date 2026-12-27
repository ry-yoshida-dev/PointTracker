# drift_backend

## Overview

A toy backend with one exportable model, to test loading and exporting without a real checkpoint.

## Components

| Component | Description |
| --------- | ----------- |
| [loader.py](./loader.py) | `DriftLoader`: gives the exportable model and assembles the tracking model. |
| [module.py](./module.py) | `DriftModule`: moves points at a constant velocity. |
| [configuration.py](./configuration.py) | `DriftConfiguration`: the visibility score, saved with exports. |
| [video_model.py](./video_model.py) | `DriftVideoTrackingModel`: tracks a whole video with it. |
