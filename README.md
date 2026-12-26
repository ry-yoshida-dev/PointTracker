# PointTracker

## Overview

`point_tracker` puts pixel-level point trackers behind one model-independent interface. Query points (given
coordinates, a grid, the pixels of a mask, or every pixel) are tracked through a video offline, with points added on
any frame and tracked forward or in both directions, or causally as a stream that takes one frame at a time and
returns each frame once it has settled. Every backend returns the same `PointTracks` of coordinates and visibility,
convertible to `geometry.Points2D`. Models are swapped by configuration only, through `PointTrackerSettings` or a YAML
preset under [config/](src/point_tracker/config/README.md), and run on PyTorch, or on ONNX Runtime or a Triton
Inference Server after `export_onnx` or `export_triton`, with the same code and results.

| Backend | Models | Presets | Offline | Stream |
| ------- | ------ | ------- | ------- | ------ |
| `cotracker3` | CoTracker3 | `offline`, `online` | both | `online` (delay of half a window) |
| `tapir` | TAPIR, BootsTAPIR | `tapir`, `bootstapir`, `bootstapir_512` | yes | no |
| `causal_tapir` | Causal BootsTAPIR | `bootstapir` | by replaying the stream | yes |
| `tapnext` | BootsTAPNext, TAPNext++ | `bootstapnext`, `tapnextpp`, `tapnextpp_512` | yes | yes |
| `alltracker` | AllTracker | `alltracker`, `alltracker_kubric`, `tiny`, `tiny_kubric` | yes | yes (delay of up to one window) |

Module details are in [src/point_tracker/](src/point_tracker/README.md).

## Installation

Add the package with the extra of each backend you use (`cotracker`, `tapnet`, `alltracker`), plus `onnx` or
`triton` for those runtimes:

```bash
pip install "point-tracker[cotracker]" --extra-index-url https://ry-yoshida-dev.github.io/python-index/simple/
pip install "point-tracker[tapnet,onnx]" --extra-index-url https://ry-yoshida-dev.github.io/python-index/simple/
```

Releases are published to the [ry-yoshida-dev package index](https://ry-yoshida-dev.github.io/python-index/simple/),
which also serves the ry-yoshida-dev packages it depends on. The backend forks are installed from GitHub. uv, unlike
pip, rejects URL dependencies of index packages, so with uv also require the fork of each backend extra directly:

```bash
uv pip install "point-tracker[cotracker]" "cotracker @ git+https://github.com/ry-yoshida-dev/co-tracker.git" \
  --extra-index-url https://ry-yoshida-dev.github.io/python-index/simple/
```

Each backend extra installs a fork of the authors' code that splits the model into exportable graphs. The CoTracker3
weights are licensed CC BY-NC 4.0 by their authors; tapnet is Apache 2.0 and AllTracker MIT.

## Usage

Track a grid through a video, offline:

```python
from point_tracker import GridPointQuery, PointTrackerSettings, TrackerBackend

tracker = PointTrackerSettings(
    backend=TrackerBackend.COTRACKER3, weights_path="facebook/cotracker3/scaled_offline.pth"
).build()
tracks = tracker.track(frames, GridPointQuery.with_spacing(16.0))
for frame in tracks:
    points = frame.to_points(is_visible_only=True)
```

Add points on several frames of one video:

```python
from image_container import BinaryImage

from point_tracker import CoordinatesPointQuery, MaskPointQuery, TrackingDirection

session = tracker.start_session(frames)
session.add_points(0, CoordinatesPointQuery.from_coordinates([(120.0, 80.0), (300.5, 210.0)]))
object_ids = session.add_points(40, MaskPointQuery.with_spacing(BinaryImage(value=object_mask), 8.0))
tracks = session.track(TrackingDirection.BIDIRECTIONAL)
object_tracks = tracks.select(object_ids)
```

Stream a camera with the online checkpoint:

```python
tracker = PointTrackerSettings(
    backend=TrackerBackend.COTRACKER3, weights_path="facebook/cotracker3/scaled_online.pth"
).build()
stream = tracker.start_stream()
stream.push(first_frame, GridPointQuery.with_spacing(24.0))
for frame in camera:
    for settled in stream.push(frame):
        print(settled.frame_index, settled.visible().coordinates)
stream.finish()
```

Points added later appear in the frames settled after they join. To gather a whole stream into tracks, keep every
frame `push` and `finish` return:

```python
from point_tracker import PointTracks

settled = [*stream.push(first_frame, GridPointQuery.with_spacing(24.0))]
for frame in camera:
    settled.extend(stream.push(frame))
settled.extend(stream.finish())
tracks = PointTracks.from_frames(settled, stream.query_frame_indices)
```

Export once, then track with ONNX Runtime or Triton:

```python
import dataclasses
from pathlib import Path

from point_tracker import Device, OnnxAccelerator, OnnxRuntimeOptions, RuntimeKind, TensorRTOptions

settings = PointTrackerSettings(backend=TrackerBackend.COTRACKER3, weights_path="facebook/cotracker3/scaled_online.pth")
settings.export_onnx(Path("exports/cotracker3_online"))
tracker = dataclasses.replace(settings, weights_path="exports/cotracker3_online", runtime=RuntimeKind.ONNX).build()

# TensorRT with float16 kernels, its engines cached across runs
tracker = dataclasses.replace(
    settings,
    weights_path="exports/cotracker3_online",
    device=Device.CUDA,
    runtime=RuntimeKind.ONNX,
    onnx_runtime=OnnxRuntimeOptions(
        accelerator=OnnxAccelerator.TENSORRT,
        tensorrt=TensorRTOptions(is_fp16_enabled=True, engine_cache_directory="exports/cotracker3_online/trt"),
    ),
).build()

settings.export_triton(Path("exports/cotracker3_triton"))
# tritonserver --model-repository=exports/cotracker3_triton/model_repository
tracker = dataclasses.replace(settings, weights_path="exports/cotracker3_triton", runtime=RuntimeKind.TRITON).build()
```

Backends with a model size (TAPIR, causal TAPIR, TAPNext, AllTracker) take it from `TrackingParameters`; a
backend refuses to build with an override its model cannot apply:

```python
from point_tracker import ImageSize, TrackingParameters

tracker = PointTrackerSettings(
    backend=TrackerBackend.ALLTRACKER,
    weights_path="aharley/alltracker/alltracker.pth",
    parameters=TrackingParameters(model_size=ImageSize(width=512, height=288)),
).build()
```

A command-line example that tracks and draws a video is in [examples/](examples/README.md).

## Development

Unit tests run offline; `--run-slow` adds comparisons with the authors' predictors on the real checkpoints:

```bash
uv sync --all-extras
uv run pytest --run-slow
```
