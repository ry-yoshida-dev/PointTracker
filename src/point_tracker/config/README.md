# config

## Overview

Ready-made YAML presets of every supported checkpoint, one folder per `TrackerBackend`. The `point_tracker` section of a
preset holds every field of `PointTrackerSettings`, enums by value: `backend` and its own `parameters` first, then what
means the same for every backend, with how the tracker runs under `execution`.
`DataclassInitializer.build(PointTrackerSettings, section)` or `DictConfigHandler.build_dataclass(PointTrackerSettings,
key="point_tracker")` builds it. A preset is a starting point to copy into an application config.

- `parameters`: the fields of the backend's parameter dataclass; `null` keeps the authors' value. `TrackerLoader`
  refuses an unknown one.
- `execution.batch_size`: frames encoded per forward pass over a whole video (`cotracker3` offline, `tapir`,
  `alltracker`, the feature decoder of `cowtracker2`); the others, and online tracking, take one frame at a time.
- `execution.runtime`: presets load the checkpoint with PyTorch. For ONNX Runtime or Triton, export it, then set
  `runtime` and point `weights.name` at the export directory.
- `execution.onnx_runtime`: the accelerator (`auto` follows `device`) and the options of each provider, e.g.
  `execution.onnx_runtime.tensorrt.is_fp16_enabled`.
- `weights`: `name` is a checkpoint of `TRACKER_WEIGHTS`, which declares its own `license` and `revision`; set those for
  other checkpoints only. `is_pickle_allowed` is for `transformers` checkpoints and refused here.

AllTracker resizes to the size of the authors' demo, which needs several GB per window on a CPU; set
`parameters.model_size`, e.g. `{width: 512, height: 288}`, to trade accuracy for memory.

## Components

| Component | Description |
| --------- | ----------- |
| [cotracker3/](./cotracker3) | CoTracker3 `offline` (whole video at once) and `online` (sliding windows). |
| [tapir/](./tapir) | `tapir`, `bootstapir` (256x256) and `bootstapir_512` (two refinement levels). |
| [causal_tapir/](./causal_tapir) | Causal `bootstapir`. |
| [tapnext/](./tapnext) | `bootstapnext`, `tapnextpp`, `vimo_fast` (256x256) and `tapnextpp_512` (512x512). |
| [alltracker/](./alltracker) | `alltracker`, `alltracker_kubric`, `tiny`, `tiny_kubric`, at the demo size (longer side 1024). |
| [track_on/](./track_on) | `track_on_r` (512x384), with a support grid of 20x20 points. |
| [cowtracker2/](./cowtracker2) | `cowtracker2` (640x384), in `bfloat16` and 8 frames at a time as the authors run it; noncommercial research only. |

## Examples

```yaml
point_tracker:
  backend: cotracker3
  parameters:
    iteration_count: null
    support_grid_size: null
  weights:
    name: cotracker3-scaled-online
    license: null
    revision: null
    is_pickle_allowed: false
  visibility_threshold: null
  execution:
    device: auto
    precision: float32
    batch_size: 16
    runtime: pytorch
    onnx_runtime:
      accelerator: auto
      tensorrt:
        is_fp16_enabled: false
        is_bf16_enabled: false
        engine_cache_directory: null
        timing_cache_directory: null
        max_workspace_bytes: null
        builder_optimization_level: 3
      cuda:
        memory_limit_bytes: null
        arena_extend_strategy: next_power_of_two
        convolution_algorithm_search: exhaustive
        is_tf32_enabled: true
      coreml:
        compute_units: all
        model_format: ml_program
        specialization_strategy: default
        is_low_precision_gpu_accumulation_allowed: false
        model_cache_directory: null
        fixed_batch_size: null
    triton_url: localhost:8000
    triton_protocol: http
```
