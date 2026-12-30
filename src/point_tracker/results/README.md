# results

## Overview

Results of tracking: positions, visibility scores and visibility of points, by video, frame or point. Untracked
positions (before the query frame when tracking forward only, or before a point joined online) are NaN.

`motion_scores` is the probability that a point has moved in the world since its query frame, rather than only in the
image because the camera moved. `is_moving()` compares it with a threshold, by default the 0.5 of CoWTracker2's authors.
Only CoWTracker2 estimates it; for the other models `motion_scores` is `None` and `is_moving()` raises `ValueError`.

## Components

| Component | Description |
| --------- | ----------- |
| [tracks.py](./tracks.py) | `PointTracks`: every point on every frame of a video. |
| [frame.py](./frame.py) | `PointFrame`: every point on one frame. |
| [trajectory.py](./trajectory.py) | `PointTrajectory`: one point on every frame. |
| [positions.py](./positions.py) | `PointPositions`: what `PointFrame` and `PointTrajectory` share: visibility and conversion to `Points2D`. |
| [motion_scored.py](./motion_scored.py) | `MotionScored`: the optional motion scores all of them have, with `is_moving`. |
