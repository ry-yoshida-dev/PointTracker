# result

## Overview

Results of tracking: positions, visibility scores and visibility of points, by video, frame or point. Untracked
positions (before the query frame when tracking forward only, or before a point joined a stream) are NaN.

## Components

| Component | Description |
| --------- | ----------- |
| [tracks.py](./tracks.py) | `PointTracks`: every point on every frame of a video. |
| [frame.py](./frame.py) | `PointFrame`: every point on one frame. |
| [trajectory.py](./trajectory.py) | `PointTrajectory`: one point on every frame. |
| [positions.py](./positions.py) | `PointPositions`: what `PointFrame` and `PointTrajectory` share: visibility and conversion to `Points2D`. |
| [estimate.py](./estimate.py) | `TrackEstimate`: what a model estimates on consecutive frames, before point identifiers. |
