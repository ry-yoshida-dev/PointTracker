# point_queries

## Overview

The query types of the package.

## Components

| Component | Description |
| --------- | ----------- |
| [coordinates.py](./coordinates.py) | `CoordinatesPointQuery`: points given as `geometry.Points2D`. |
| [grid.py](./grid.py) | `GridPointQuery`: a regular grid over the frame, optionally kept inside a `geometry.Box2D`. |
| [mask.py](./mask.py) | `MaskPointQuery`: the grid points inside an `image_container.BinaryImage`. |
| [dense.py](./dense.py) | `DensePointQuery`: every pixel, or every `stride`-th pixel. |
