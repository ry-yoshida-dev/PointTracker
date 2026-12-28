# loading

## Overview

Finding the checkpoint a tracker is loaded or exported from, whatever its backend. What each backend makes of the file is
in the `loader.py` of its folder under [backends/](../backends/README.md).

## Components

| Component | Description |
| --------- | ----------- |
| [checkpoint_resolver.py](./checkpoint_resolver.py) | `CheckpointResolver`: finds the file `WeightsSettings` name, local, of the catalog or on the Hub, checking its use. |
