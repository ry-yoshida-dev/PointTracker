# cotracker3

## Overview

CoTracker3 ([facebookresearch/co-tracker](https://github.com/facebookresearch/co-tracker), CC BY-NC 4.0) through the
graphs of the [co-tracker fork](https://github.com/ry-yoshida-dev/co-tracker). The offline checkpoint refines the
whole video in one window; the online checkpoint slides windows over a stream, so each frame settles about half a
window late, and offline tracking replays the stream.

## Components

| Component | Description |
| --------- | ----------- |
| [backend_loader.py](./backend_loader.py) | `CoTracker3BackendLoader`: loads a checkpoint or export and picks the offline or online model. |
| [configuration.py](./configuration.py) | `CoTracker3Configuration`: window length, model size and refinement iterations kept in exports. |
| [graph_runtimes.py](./graph_runtimes.py) | `CoTracker3GraphRuntimes`: frame encoder, track feature sampler and window refiner. |
| [support_grid.py](./support_grid.py) | `SupportGrid`: context points tracked with the queries, offline and online. |
| [video_tracking_model.py](./video_tracking_model.py) | `CoTracker3VideoTrackingModel`: the offline checkpoint over a whole video. |
| [stream_tracking_model.py](./stream_tracking_model.py) | `CoTracker3StreamTrackingModel`: starts streams of the online checkpoint. |
| [stream_tracking_state.py](./stream_tracking_state.py) | `CoTracker3StreamTrackingState`: sliding windows over pushed frames. |
| [window_output.py](./window_output.py) | `WindowOutput`: refined tracks and logits of one window. |
