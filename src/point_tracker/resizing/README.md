# resizing

## Overview

How video frames enter a model: resized to the size the model takes, with pixel coordinates mapped between the frame
and the model, following the convention of each model family.

## Components

| Component | Description |
| --------- | ----------- |
| [model_frame.py](./model_frame.py) | `ModelFrame`: frames of one size prepared for a model, and coordinates mapped both ways. |
| [model_frames/](./model_frames/README.md) | The conventions of each model family. |
