# point_tracker

## Overview

Tracks pixels through a video with any supported model. `PointTrackerSettings` loads a `PointTracker`, which tracks
query points offline through a `TrackingSession` over a whole video, or causally through a `TrackingStream` that takes
one frame at a time. Both return `PointFrame`s and `PointTracks` that are the same for every backend.

## Components

| Component | Description |
| --------- | ----------- |
| [settings.py](./settings.py) | `PointTrackerSettings`: backend, parameters, checkpoint and runtime of a tracker; builds and exports it. |
| [tracker.py](./tracker.py) | `PointTracker`: starts sessions and streams, and tracks a query in one call. |
| [session.py](./session.py) | `TrackingSession`: points added on any frame of a video, tracked forward or in both directions. |
| [direction.py](./direction.py) | `TrackingDirection`: whether a session tracks forward from the query frame or both ways. |
| [stream.py](./stream.py) | `TrackingStream`: frames pushed one by one, returning the frames that settled. |
| [frames/](./frames/README.md) | Frame inputs and `VideoFrames`. |
| [queries/](./queries/README.md) | What to track: coordinates, grids, masks and dense queries. |
| [result/](./result/README.md) | `PointFrame`, `PointTrajectory`, `PointTracks` and the backends' `TrackEstimate`. |
| [backends/](./backends/README.md) | `TrackerBackend` and how each backend tracks: parameters, models and loader. |
| [graphs/](./graphs/README.md) | The graphs a checkpoint is split into, their exports and the export manifest. |
| [weights/](./weights/README.md) | `TRACKER_WEIGHTS`, the catalog of the preset checkpoints, and how `weights_path` is resolved. |
| [visualization/](./visualization/README.md) | `TrackRenderer`: draws points and trails on a frame. |
| [config/](./config/README.md) | YAML presets of every checkpoint. |
| [py.typed](./py.typed) | Marks the package as typed. |
