# point_selectors

## Overview

The point selectors of the package.

## Components

| Component | Description |
| --------- | ----------- |
| [coordinates.py](./coordinates.py) | `CoordinatesPointSelector`: points given as `geometry.Points2D`. |
| [grid.py](./grid.py) | `GridPointSelector`: a regular grid over the frame, optionally kept inside a `geometry.Box2D`. |
| [mask.py](./mask.py) | `MaskPointSelector`: the grid points inside an `image_container.BinaryImage`. |
| [dense.py](./dense.py) | `DensePointSelector`: every pixel, or every `stride`-th pixel. |
