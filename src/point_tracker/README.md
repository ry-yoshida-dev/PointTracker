# point_tracker

## Overview

Tracks pixels through a video with any supported model. `TrackerLoader` loads the `PointTracker` of its
`PointTrackerSettings`, which tracks query points offline through a `TrackingSession` over a whole video, or causally
through a `TrackingStream` that takes one frame at a time. Both return `PointFrame`s and `PointTracks` that are the same
for every backend.

## Components

| Component | Description |
| --------- | ----------- |
| [settings.py](./settings.py) | `PointTrackerSettings`: backend, parameters, checkpoint and execution of a tracker. |
| [loader.py](./loader.py) | `TrackerLoader`: loads the tracker of its settings, from a checkpoint or an export. |
| [tracker.py](./tracker.py) | `PointTracker`: starts sessions and streams, and tracks the points of a selector in one call. |
| [session.py](./session.py) | `TrackingSession`: points added on any frame of a video, tracked forward or in both directions. |
| [stream.py](./stream.py) | `TrackingStream`: frames pushed one by one, returning the frames that settled. |
| [frames/](./frames/README.md) | Frame inputs and `VideoFrames`. |
| [queries/](./queries/README.md) | What to track: coordinates, grids, masks and dense selectors. |
| [results/](./results/README.md) | `PointFrame`, `PointTrajectory` and `PointTracks`, as sessions and streams return them. |
| [backends/](./backends/README.md) | `TrackerBackend` and how each backend tracks: parameters, models, loader and the `TrackEstimate` they give. |
| [export/](./export/README.md) | `TrackerExporter`: exports a checkpoint for ONNX Runtime or Triton. |
| [weights/](./weights/README.md) | `TRACKER_WEIGHTS`, the catalog of the preset checkpoints, and how the `weights` of settings are found. |
| [visualization/](./visualization/README.md) | `TrackRenderer`: draws points and trails on a frame. |
| [config/](./config/README.md) | YAML presets of every checkpoint. |
| [py.typed](./py.typed) | Marks the package as typed. |
