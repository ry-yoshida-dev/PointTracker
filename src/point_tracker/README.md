# point_tracker

## Overview

Tracks pixels through a video with any supported model. `PointTrackerSettings` loads a `PointTracker`, which tracks
query points offline through a `TrackingSession` over a whole video, or causally through a `TrackingStream` that takes
one frame at a time. Both return `PointFrame`s and `PointTracks` that are the same for every backend.

## Components

| Component | Description |
| --------- | ----------- |
| [settings.py](./settings.py) | `PointTrackerSettings`: backend, checkpoint and runtime of a tracker; builds and exports it. |
| [tracker.py](./tracker.py) | `PointTracker`: starts sessions and streams, and tracks a query in one call. |
| [session.py](./session.py) | `TrackingSession`: points added on any frame of a video, tracked forward or in both directions. |
| [stream.py](./stream.py) | `TrackingStream`: frames pushed one by one, returning the frames that settled. |
| [parameters.py](./parameters.py) | `TrackingParameters`: overrides of how the model refines its tracks. |
| [image_size.py](./image_size.py) | `ImageSize`: width and height of the frames. |
| [array_types.py](./array_types.py) | NumPy array aliases. |
| [frames/](./frames/README.md) | Frame inputs, `VideoFrames` and `FrameWindow`. |
| [queries/](./queries/README.md) | What to track: coordinates, grids, masks and dense queries. |
| [result/](./result/README.md) | `PointFrame`, `PointTrajectory`, `PointTracks` and the backends' `TrackEstimate`. |
| [options/](./options/README.md) | `TrackerBackend`, `TrackingDirection` and `TrackingParameter`. |
| [backends/](./backends/README.md) | The model families and their loaders. |
| [graphs/](./graphs/README.md) | Checkpoint files, graph specifications, export targets and the export manifest. |
| [resizing/](./resizing/README.md) | `ModelFrame`: frames resized for a model and coordinates mapped between frame and model. |
| [weights/](./weights/README.md) | `TRACKER_WEIGHTS`, the `ModelCatalog` of every preset checkpoint: pinned files, licensing and origin. |
| [visualization/](./visualization/README.md) | `TrackRenderer`: draws points and trails on a frame. |
| [config/](./config/README.md) | YAML presets of every checkpoint. |
