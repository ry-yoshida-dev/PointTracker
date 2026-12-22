# model_frames

## Overview

The `ModelFrame` of each model family.

## Components

| Component | Description |
| --------- | ----------- |
| [cotracker.py](./cotracker.py) | `CoTrackerModelFrame`: resized with aligned corners. |
| [tapnet.py](./tapnet.py) | `TapnetModelFrame`: resized for TAPIR, causal TAPIR and TAPNext, values in `[-1, 1]`. |
| [alltracker.py](./alltracker.py) | `AllTrackerModelFrame`: resized, then padded to multiples of 64. |
