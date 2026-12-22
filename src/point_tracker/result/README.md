# result

## Overview

Results of tracking: positions, visibility scores and visibility of points, by video, frame or point. Untracked
positions (before the query frame when tracking forward only, or before a point joined a stream) are NaN.

## Components

| Component | Description |
| --------- | ----------- |
| [point_tracks.py](./point_tracks.py) | `PointTracks`: every point on every frame of a video. |
| [point_frame.py](./point_frame.py) | `PointFrame`: every point on one frame. |
| [point_trajectory.py](./point_trajectory.py) | `PointTrajectory`: one point on every frame. |
| [track_estimate.py](./track_estimate.py) | `TrackEstimate`: what a model estimates on consecutive frames, before point identifiers. |
