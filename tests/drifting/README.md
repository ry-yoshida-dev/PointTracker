# drifting

## Overview

Tracking models for tests: every point drifts one pixel right per frame after its query frame.

## Components

| Component | Description |
| --------- | ----------- |
| [motion.py](./motion.py) | `DRIFT` and `SCORE`: how the points move and score. |
| [video_model.py](./video_model.py) | `DriftingVideoTrackingModel`: tracks whole videos. |
| [stream_model.py](./stream_model.py) | `DelayedDriftingModel`: starts streams. |
| [stream_state.py](./stream_state.py) | `DelayedDriftingState`: one stream, settling each frame some frames late. |
