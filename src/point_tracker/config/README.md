# config

## Overview

Ready-made YAML presets of every supported checkpoint, one folder per backend. Each preset's `point_tracker` section
maps one-to-one onto the fields of `PointTrackerSettings` (enums written by value, `TrackingParameters` and its
`model_size` as nested sections, `null` for absent values), so it can be built with any dataclass builder such as
`DictConfigHandler.build_dataclass(PointTrackerSettings, key="point_tracker")`. Presets load the checkpoint with
PyTorch; to run with ONNX Runtime or Triton, export it, then set `runtime` and point `weights_path` at the export
directory. `weights_license` is the SPDX identifier of the license of a checkpoint of your own, `null` for those of the
presets, which declare theirs. `onnx_runtime` chooses the ONNX Runtime accelerator (`auto` follows `device`) and the options of each
provider, e.g. `onnx_runtime.tensorrt.is_fp16_enabled`. AllTracker presets resize to the size of the authors' demo, which needs several GB per window on a CPU; set
`model_size` (e.g. `{width: 512, height: 288}`) to trade accuracy for memory. A preset is a starting point to copy
into an application config.

## Components

| Component | Description |
| --------- | ----------- |
| [cotracker3/](./cotracker3) | CoTracker3 `offline` (whole video at once) and `online` (sliding windows, streaming). |
| [tapir/](./tapir) | `tapir`, `bootstapir` (256x256) and `bootstapir_512` (two refinement levels). |
| [causal_tapir/](./causal_tapir) | Causal `bootstapir` (streaming). |
| [tapnext/](./tapnext) | `bootstapnext`, `tapnextpp` (256x256) and `tapnextpp_512` (512x512). |
| [alltracker/](./alltracker) | `alltracker`, `alltracker_kubric`, `tiny`, `tiny_kubric`, at the demo size (longer side 1024). |

## Examples

```yaml
point_tracker:
  backend: cotracker3
  weights_path: facebook/cotracker3/scaled_online.pth
  weights_license: null
  visibility_threshold: null
  frame_batch_size: 16
  point_batch_size: 256
  device: auto
  precision: float32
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
  triton_url: localhost:8000
  triton_protocol: http
  parameters:
    iteration_count: null
    support_grid_size: null
    model_size: null
    is_certainty_weighted: false
```
