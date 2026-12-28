# drifting

## Overview

Tracking models for tests: every point drifts one pixel right per frame after its query frame.

## Components

| Component | Description |
| --------- | ----------- |
| [motion.py](./motion.py) | `DRIFT` and `SCORE`: how the points move and score. |
| [offline_model.py](./offline_model.py) | `DriftingOfflineTrackingModel`: tracks whole videos. |
| [online_model.py](./online_model.py) | `DelayedDriftingOnlineTrackingModel`: one video frame by frame, settling each frame some frames late. |
