# point_tracker

## Overview

Tracks pixels through a video with any supported model. From `PointTrackerSettings`, `TrackerLoader` loads an
`OfflinePointTracker`, which tracks points through a whole video, or an `OnlinePointTracker`, which takes one frame at a
time. They return `PointTracks` and `PointFrame`s that are the same for every backend.

## Components

| Component | Description |
| --------- | ----------- |
| [offline_tracker.py](./offline_tracker.py) | `OfflinePointTracker`: tracks points of any frame through a whole video, forward or in both directions. |
| [online_tracker.py](./online_tracker.py) | `OnlinePointTracker`: tracks points on the next frame of one video, returning the frames that settled. |
| [settings.py](./settings.py) | `PointTrackerSettings`: backend, parameters, checkpoint and execution of a tracker. |
| [loader.py](./loader.py) | `TrackerLoader`: loads the offline or online tracker of its settings, from a checkpoint or an export. |
| [queries/](./queries/README.md) | What to track: coordinates, grids, masks and dense selectors. |
| [results/](./results/README.md) | `PointFrame`, `PointTrajectory` and `PointTracks`, as trackers return them. |
| [backends/](./backends/README.md) | `TrackerBackend` and how each backend tracks: parameters, models, loader and the `TrackEstimate` they give; `TRACKER_WEIGHTS`, the catalog of the preset checkpoints. |
| [export/](./export/README.md) | `TrackerExporter`: exports a checkpoint for ONNX Runtime or Triton. |
| [loading/](./loading/README.md) | `CheckpointResolver`: finds the checkpoint the `weights` of settings name. |
| [visualization/](./visualization/README.md) | `TrackRenderer`: draws points and trails on a frame. |
| [config/](./config/README.md) | YAML presets of every checkpoint. |
| [py.typed](./py.typed) | Marks the package as typed. |
