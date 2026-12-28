# drifting

## Overview

Tracking models for tests: every point drifts one pixel right per frame after its query frame.

## Components

| Component | Description |
| --------- | ----------- |
| [motion.py](./motion.py) | `DRIFT` and `SCORE`: how the points move and score. |
| [video_model.py](./video_model.py) | `DriftingVideoTrackingModel`: tracks whole videos. |
| [stream_tracker.py](./stream_tracker.py) | `DelayedDriftingStreamTracker`: one stream, settling each frame some frames late. |
