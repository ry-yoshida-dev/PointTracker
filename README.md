# PointTracker

## Overview

`point_tracker` puts pixel-level point trackers behind one model-independent interface. Query points (given
coordinates, a grid, the pixels of a mask, or every pixel) are tracked through a whole video offline, with points
selected on any frame and tracked forward or in both directions, or online, taking one frame at a time and returning
each frame once it has settled. Every backend returns the same `PointTracks` of coordinates and visibility,
convertible to `geometry.Points2D`, and CoWTracker2 also tells which points move in the world. Models are swapped by
configuration only, through `PointTrackerSettings` or a YAML preset under
[config/](src/point_tracker/config/README.md), and run on PyTorch, or on ONNX Runtime or a Triton Inference Server after
an export, with the same code and results.

| Backend | Models | Presets | Offline | Online |
| ------- | ------ | ------- | ------- | ------ |
| `cotracker3` | CoTracker3 | `offline`, `online` | both | `online` (delay of half a window) |
| `tapir` | TAPIR, BootsTAPIR | `tapir`, `bootstapir`, `bootstapir_512` | yes | no |
| `causal_tapir` | Causal BootsTAPIR | `bootstapir` | by replaying the frames | yes |
| `tapnext` | BootsTAPNext, TAPNext++, VimoTracker-Fast | `bootstapnext`, `tapnextpp`, `tapnextpp_512`, `vimo_fast` | yes | yes |
| `alltracker` | AllTracker | `alltracker`, `alltracker_kubric`, `tiny`, `tiny_kubric` | yes | yes (delay of up to one window) |
| `track_on` | Track-On-R | `track_on_r` | by replaying the frames | yes |
| `cowtracker2` (noncommercial research only) | CoWTracker2 | `cowtracker2` | yes | no |

Module details are in [src/point_tracker/](src/point_tracker/README.md).

## Installation

Add the package with the extra of each backend you use (`cotracker`, `tapnet`, `alltracker`, `track_on`, `cowtracker2`),
plus `onnx` or `triton` for those runtimes:

```bash
uv pip install "point-tracker[cotracker]" --extra-index-url https://ry-yoshida-dev.github.io/python-index/simple/
uv pip install "point-tracker[tapnet,onnx]" --extra-index-url https://ry-yoshida-dev.github.io/python-index/simple/
```

Releases are published to the [ry-yoshida-dev package index](https://ry-yoshida-dev.github.io/python-index/simple/),
which also serves the ry-yoshida-dev packages and the backend forks it depends on.

Each backend extra installs a fork of the authors' code that splits the model into exportable modules. The CoTracker3
and VimoTracker-Fast weights are licensed CC BY-NC 4.0 by their authors, the TAPIR and TAPNext weights Apache 2.0 and
the AllTracker weights MIT. The Track-On-R weights are MIT too, but run on a DINOv3 backbone under Meta's DINOv3 License,
which the catalog downloads from a gated Hub repository: accept its license there and log in first. Most were also
trained on data whose terms are not established, as
[backends](src/point_tracker/backends/README.md) tells.

**The `cowtracker2` extra and its weights are for noncommercial research only.** PointTracker itself is MIT, but the
CoWTracker2 package and weights are under Meta's
[FAIR Noncommercial Research License](https://github.com/facebookresearch/cowtracker2/blob/main/LICENSE), which forbids
using them "or any outputs or results" of them, such as tracks, "in connection with any commercial uses or for any uses
other than Noncommercial Research Uses". No other extra installs them.

## Usage

Track a grid through a video, offline:

```python
from model_downloader import WeightsSettings

from point_tracker import GridPointSelector, PointTrackerSettings, TrackerBackend, TrackerLoader

settings = PointTrackerSettings(
    backend=TrackerBackend.COTRACKER3, weights=WeightsSettings(name="cotracker3-scaled-offline")
)
tracker = TrackerLoader.load_offline(settings)
tracks = tracker.track(frames, {0: GridPointSelector.with_spacing(16.0)})
for frame in tracks:
    points = frame.to_points(is_visible_only=True)
```

Track points selected on several frames, keyed by frame index:

```python
from image_container import BinaryImage

from point_tracker import CoordinatesPointSelector, MaskPointSelector

selectors = {
    0: CoordinatesPointSelector.from_coordinates([(120.0, 80.0), (300.5, 210.0)]),
    40: MaskPointSelector.with_spacing(BinaryImage(value=object_mask), 8.0),
}
tracks = tracker.track(frames, selectors)  # is_bidirectional=False leaves the frames before each selection out
object_tracks = tracks.select(tracks.point_ids[tracks.query_frame_indices == 40])
```

Tell points that move in the world from those only the camera moves, which CoWTracker2 estimates and other backends leave
`None`:

```python
settings = PointTrackerSettings(backend=TrackerBackend.COWTRACKER2, weights=WeightsSettings(name="cowtracker2"))
tracks = TrackerLoader.load_offline(settings).track(frames, {0: GridPointSelector.with_spacing(16.0)})
tracks.motion_scores  # probability that each point has moved since its query frame, (frames, points)
is_moving = tracks.is_moving()  # from 0.5, the authors' threshold; is_moving(0.8) is stricter
static_tracks = tracks.select(tracks.point_ids[~is_moving.any(axis=0)])
```

Track a camera with the online checkpoint:

```python
settings = PointTrackerSettings(
    backend=TrackerBackend.COTRACKER3, weights=WeightsSettings(name="cotracker3-scaled-online")
)
tracker = TrackerLoader.load_online(settings)
tracker.track(first_frame, GridPointSelector.with_spacing(24.0))
for frame in camera:
    for settled in tracker.track(frame):
        print(settled.frame_index, settled.visible().coordinates)
tracker.finish()
```

An online tracker follows one video; `tracker.for_new_video()` gives one for another camera on the same loaded model.
Points added later appear in the frames settled after they join. To gather a whole video into tracks, keep every
frame `track` and `finish` return:

```python
from point_tracker import PointTracks

settled = [*tracker.track(first_frame, GridPointSelector.with_spacing(24.0))]
for frame in camera:
    settled.extend(tracker.track(frame))
settled.extend(tracker.finish())
tracks = PointTracks.from_frames(settled, tracker.query_frame_indices)
```

Export once, then track with ONNX Runtime or Triton:

```python
import dataclasses
from pathlib import Path

from inference_engine import (
    Device,
    OnnxAccelerator,
    OnnxExportSettings,
    OnnxRuntimeOptions,
    RuntimeKind,
    RuntimeSettings,
    TensorRTOptions,
)

from point_tracker import TrackerExporter

directory = Path("exports/cotracker3_online")
TrackerExporter.export(settings, directory)
exported = dataclasses.replace(
    settings, weights=WeightsSettings(name=str(directory)), execution=RuntimeSettings(runtime=RuntimeKind.ONNX)
)
tracker = TrackerLoader.load_offline(exported)

# TensorRT with float16 kernels, its engines cached across runs
tensorrt = OnnxRuntimeOptions(
    accelerator=OnnxAccelerator.TENSORRT,
    tensorrt=TensorRTOptions(is_fp16_enabled=True, engine_cache_directory="exports/cotracker3_online/trt"),
)
execution = RuntimeSettings(device=Device.CUDA, runtime=RuntimeKind.ONNX, onnx_runtime=tensorrt)
tracker = TrackerLoader.load_offline(dataclasses.replace(exported, execution=execution))

directory = Path("exports/cotracker3_triton")
TrackerExporter.export(settings, directory, OnnxExportSettings(runtime=RuntimeKind.TRITON))
# tritonserver --model-repository=exports/cotracker3_triton/model_repository
execution = RuntimeSettings(runtime=RuntimeKind.TRITON)
tracker = TrackerLoader.load_offline(
    dataclasses.replace(settings, weights=WeightsSettings(name=str(directory)), execution=execution)
)
```

`execution` holds how any tracker runs: device, precision, frames per forward pass and runtime. `parameters` holds what
only the chosen backend has: the fields of its [parameter dataclass](src/point_tracker/backends/README.md), such as
iterations, support grid or model size. `TrackerLoader`
refuses a parameter the backend does not have, before it downloads anything:

```python
settings = PointTrackerSettings(
    backend=TrackerBackend.ALLTRACKER,
    weights=WeightsSettings(name="alltracker"),
    parameters={"model_size": {"width": 512, "height": 288}},
)
tracker = TrackerLoader.load_offline(settings)
```

Every preset names a checkpoint of `TRACKER_WEIGHTS`, a
[ModelDownloader](https://github.com/ry-yoshida-dev/ModelDownloader) catalog pinning each Hub file to a commit and a
SHA-256 digest, with its licensing and origin. `weights.name` also takes a local file or any other
`<owner>/<repository>/<file>` of the Hub, taken from `weights.revision` (`main` by default) and not refreshed once
cached. Every downloaded pickle is scanned before it is loaded; safetensors files hold no code. Give `TrackerLoader` a
`ModelDownloader` to check an intended use before anything is downloaded, and to choose the token source, cache and
offline mode:

```python
from license_kit import IntendedUse, License, UseAssessment, UsePolicy
from model_downloader import ModelDownloader

use = IntendedUse(
    is_commercial=True,
    is_research_only=False,
    is_used_for_ai_training=False,
    is_modified=False,
    is_combined=True,
    is_redistributed=False,
    is_offered_over_network=False,
)
downloader = ModelDownloader(use_policy=UsePolicy(intended_use=use))
# Raises UseRestrictionError: CC BY-NC 4.0 prohibits commercial use.
settings = PointTrackerSettings(
    backend=TrackerBackend.COTRACKER3, weights=WeightsSettings(name="cotracker3-scaled-offline")
)
TrackerLoader.load_offline(settings, downloader)

# A checkpoint the catalog does not declare is checked against weights.license, or as undeclared, every use
# unspecified, which only a policy with is_unspecified_accepted=True accepts.
settings = PointTrackerSettings(
    backend=TrackerBackend.COTRACKER3, weights=WeightsSettings(name="checkpoints/own.pth", license=License.MIT)
)
tracker = TrackerLoader.load_offline(settings, downloader)
print(UseAssessment.of(tracker.license, use))  # the requirements, such as attribution, the use brings into effect
```

A command-line example that tracks and draws a video is in [examples/](examples/README.md).

## Development

Unit tests run offline; `--run-slow` adds comparisons with the authors' predictors on the real checkpoints:

```bash
uv sync --all-extras
uv run pytest --run-slow
```
