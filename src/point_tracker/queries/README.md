# queries

## Overview

What to track. A `PointSelector` selects points on one frame; offline sessions take it with a frame index and streams
with the frame itself, and both resolve it to pixel coordinates. `QueryPoints` holds resolved points with their
query frames, as backends receive them. Subclass `PointSelector` to select points another way.

## Components

| Component | Description |
| --------- | ----------- |
| [point_selector.py](./point_selector.py) | `PointSelector`: base of every selector. |
| [point_selectors/](./point_selectors/README.md) | Coordinates, grid, mask and dense selectors. |
| [grid_layout.py](./grid_layout.py) | `GridLayout`: spacing and margin of the grid, mask and dense selectors. |
| [points.py](./points.py) | `QueryPoints`: resolved points with their query frames. |

## Examples

```python
session.add_points(0, GridPointSelector.with_spacing(16.0))
session.add_points(10, MaskPointSelector.with_spacing(BinaryImage(value=object_mask), 8.0))
```
