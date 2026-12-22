# stream_replay

## Overview

Offline tracking with a streaming model, for backends that only track causally.

## Components

| Component | Description |
| --------- | ----------- |
| [video_tracking_model.py](./video_tracking_model.py) | `StreamReplayVideoTrackingModel`: replays the video forward, and reversed for frames before each query frame. |
