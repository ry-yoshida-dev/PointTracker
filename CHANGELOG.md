# Changelog

All notable changes are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/); before 1.0.0, a minor version may break
the API.

## [Unreleased]

## [0.6.0] - 2026-12-31

### Changed

- ModelDownloader 0.8.0 is needed, whose declaration of weights is not compatible with earlier versions.

## [0.5.0] - 2026-12-30

### Added

- VimoTracker-Fast, `vimo-fast` in the catalog with the preset `tapnext/vimo_fast`: a TAPNext++ network distilled from a
  video diffusion model, which the `tapnext` backend tracks with offline and online. Its weights are licensed
  CC BY-NC 4.0.
- The `tapnext` backend reads `.safetensors` checkpoints.
- The `track_on` backend (`track_on` extra) with Track-On-R, `track-on-r` in the catalog with the preset
  `track_on/track_on_r`: tracks online and whole videos, as the authors' predictor does with its support grid. The
  weights are MIT; the DINOv3 backbone they run on is downloaded from Meta's gated repository, under the DINOv3 License,
  or read from `parameters.backbone_file`.
- The `cowtracker2` backend (`cowtracker2` extra) with CoWTracker2, `cowtracker2` in the catalog with the preset
  `cowtracker2/cowtracker2`: tracks whole videos in both directions. **Its package and weights are for noncommercial
  research only**, under the FAIR Noncommercial Research License, which also covers the tracks they give.
- `motion_scores` of `PointTracks`, `PointFrame`, `PointTrajectory` and `TrackEstimate`: the probability that a point has
  moved in the world since its query frame, `None` for models that do not estimate it. `is_moving()` of the first three
  applies a threshold, by default 0.5. Only CoWTracker2 estimates it.
- `OfflineTrackingModel.is_motion_estimated`, false unless a backend sets it.

### Changed

- **Breaking:** `BackendLoader.read_checkpoint` and `BackendLoader.load_checkpoint` take the whole `DownloadedModel` of
  ModelDownloader in place of the path of its weight file, so that a backend can read companion files too.

## [0.4.1] - 2026-12-29

### Changed

- Needs ImageContainer 0.5.1, ImageTools 0.3.0, InferenceEngine 0.8.0 and ModelDownloader 0.6.0.
- The presets list `fixed_batch_size` of the Core ML settings.

## [0.4.0] - 2026-12-28

Tracking results are bit-identical for 8-bit RGB frames, except those of the online CoTracker3 checkpoint over a whole
video, which differ in the last bits (2e-5 pixels in a test): its frames now have the memory layout online tracking
already had.

### Changed

- **Breaking:** there is one tracker per way of tracking, each loaded directly: `OfflinePointTracker` tracks whole videos
  and `OnlinePointTracker` frames that arrive one by one. A backend that cannot track online is rejected by
  `TrackerLoader.load_online` before anything is downloaded.

  | Before | After |
  | ------ | ----- |
  | `TrackerLoader.load` | `TrackerLoader.load_offline`, `TrackerLoader.load_online` |
  | `PointTracker.track(frames, selector, frame_index)` | `OfflinePointTracker.track(frames, {frame_index: selector})` |
  | `start_session`, `TrackingSession.add_points` and `track` | `OfflinePointTracker.track(frames, {0: ..., 40: ...})` |
  | `start_stream`, `TrackingStream.push` | `OnlinePointTracker.track` |
  | another `start_stream` | `OnlinePointTracker.for_new_video` |
  | `PointTracker.is_streaming_supported` | `IS_ONLINE_SUPPORTED` of the backend loader |
  | `VideoTrackingModel`, `backends.video_model`, also of each backend | `OfflineTrackingModel`, `backends.offline_model` |
  | `StreamTracker` and its `push`, `backends.stream_tracker`, also of each backend | `OnlineTrackingModel` and `track`, `backends.online_model` |
  | `backends.stream_replay.StreamReplayVideoTrackingModel` | `backends.online_replay.OnlineReplayTrackingModel` |

- **Breaking:** the frames of a video are an `ImageBatch` of `image-container`, in place of `VideoFrames`.
  `OfflinePointTracker.track` takes one, or a sequence of images; `OfflineTrackingModel.track` and
  `OnlineTrackingModel.track` take one, a single frame being a batch of one.
- Transparent PIL frames are composited over white and 16-bit ones scaled down to 8 bits, instead of dropping the alpha
  channel and clipping.
- **Breaking:** each backend declares its checkpoints in its folder. `TRACKER_WEIGHTS` is still in `point_tracker`.

  | Before | After |
  | ------ | ----- |
  | `weights.CheckpointResolver`, `weights.checkpoint_resolver` | `loading.CheckpointResolver`, `loading.checkpoint_resolver` |
  | `weights.catalog` | `backends.weights` |
  | `weights.tables.cotracker3`, `weights.tables.alltracker` | `backends.cotracker3.weights`, `backends.alltracker.weights` |
  | `weights.tables.tapnet` | `backends.tapnet_weights` |
  | `weights.checkpoint_repository`, `weights.unestablished_training_data` | `backends.checkpoint_repository`, `backends.unestablished_training_data` |

### Removed

- **Breaking:** `TrackingSession`, `TrackingStream` and `PointTracker`, whose `settings` the caller already has.
- **Breaking:** `VideoFrames` and `FrameInput`.

  | Before | After |
  | ------ | ----- |
  | `FrameInput` | `image_container.ImageInput` |
  | `VideoFrames.from_inputs(frames)` | `ImageBatch.from_inputs(frames)` |
  | `VideoFrames(pixels=pixels)`, shape (T, H, W, 3) | `ImageBatch.from_tensor(torch.from_numpy(pixels).permute(0, 3, 1, 2))` |

## [0.3.0] - 2026-12-28

Needs InferenceEngine 0.6.0.

### Changed

- **Breaking:** what was called an export manifest is named after what it holds, as in InferenceEngine. The JSON files
  are unchanged, so existing exports load.

  | Before | After |
  | ------ | ----- |
  | `TrackerExportManifest` | `ExportedTrackerModels` |
  | `export.manifest` | `export.models` |

## [0.2.0] - 2026-12-28

Tracking results are bit-identical, and existing export directories load. Preset paths are unchanged.

### Changed

- **Breaking:** `TrackerLoader.load` loads a tracker and `TrackerExporter.export` exports one; `PointTrackerSettings`
  holds values only.
- **Breaking:** how a tracker runs is one field, `execution`, the `RuntimeSettings` of `inference-engine`, instead of
  fields inherited from it. Its `batch_size` is the frames encoded at once over a whole video, in place of the
  `frame_batch_size` each backend had.
- **Breaking:** `parameters` are checked by `TrackerLoader` and `TrackerExporter`, still before any download, instead of
  when the settings are made. The errors are the same.
- **Breaking:** exports go through the checkpoint exporter of `inference-engine`, which needs its version 0.4.0 or
  later.
- **Breaking:** `is_bidirectional`, a flag, says whether frames before the query frame are tracked.
- **Breaking:** a backend opens streams with a function returning a new `StreamTracker`, which `PointTracker`
  takes; `default_visibility_threshold` of `VideoTrackingModel` is an attribute.
- **Breaking:** `TrackEstimate.with_backward` takes the queries and the function tracking the reversed video, so
  backends no longer select the points and reverse them themselves.
- **Breaking:** `weights`, the `WeightsSettings` of `model-downloader`, replaces `weights_path` and `weights_license`, and
  its `revision` chooses the commit of a Hub file the catalog does not declare. Checkpoints of `TRACKER_WEIGHTS` can be
  named as in the catalog, as the presets now do; Triton models exported from them are named after that name.
- **Breaking:** `PointTracker.license`, always set, replaces `use_assessment`; `license_kit.UseAssessment.of(license, use)`
  gives the requirements of a use. `PointTracker` is a dataclass whose `license` comes before `open_stream`.
- **Breaking:** needs `WeightsSettings` of `model-downloader`, which its version 0.4.0 does not have.
- An export made before its checkpoint was recorded is checked as undeclared even if its folder has the name of catalog
  weights.
- Loading a tracker imports the code of its backend only.
- **Breaking:** classes are named after what they do; what they compute is unchanged. Arguments follow their types, so
  `query` of `PointTracker.track`, `TrackingSession.add_points` and `TrackingStream.push` is `selector`.

  | Before | After |
  | ------ | ----- |
  | `PointQuery`, `queries.point_query`, `queries.point_queries` | `PointSelector`, `queries.point_selector`, `queries.point_selectors` |
  | `CoordinatesPointQuery`, `DensePointQuery`, `GridPointQuery`, `MaskPointQuery` | `CoordinatesPointSelector`, `DensePointSelector`, `GridPointSelector`, `MaskPointSelector` |
  | `StreamTrackingState`, `backends.stream_state`, also of each backend | `StreamTracker`, `backends.stream_tracker` |
  | `AllTrackerStreamTrackingState`, `CausalTapirStreamTrackingState`, `CoTracker3StreamTrackingState`, `TapNextStreamTrackingState` | `AllTrackerStreamTracker`, `CausalTapirStreamTracker`, `CoTracker3StreamTracker`, `TapNextStreamTracker` |
  | `backends.model_frame.ModelFrame` | `backends.frame_adapter.FrameAdapter` |
  | `AllTrackerModelFrame`, `CoTracker3ModelFrame`, in `model_frame` of their backend | `AllTrackerFrameAdapter`, `CoTracker3FrameAdapter`, in `frame_adapter` |
  | `backends.tapnet_model_frame.TapnetModelFrame` | `backends.tapnet_frame_adapter.TapnetFrameAdapter` |
  | `weights.CheckpointFile`, `weights.checkpoint_file` | `weights.CheckpointResolver`, `weights.checkpoint_resolver` |
  | `query=` of `track`, `add_points` and `push` | `selector=` |
  | `state=` of `TrackingStream` | `tracker=` |

- **Breaking:** `ImageSize` comes from `image-tools`, into which `image-size` was merged. Import it from `image_tools`.

### Removed

- **Breaking:** `TrackingDirection`, `TrackerCheckpoint`, `StreamTrackingModel` and the `graphs` folder.
- **Breaking:** the types of `array-type`, `image-tools` and `inference-engine` in the package root; import them from
  there.
- **Breaking:** the parameter dataclasses and `RequestedModelSize` in the package root, as settings take a
  mapping; they are in `backends.<backend>.parameters` and `backends.requested_model_size`. `TapirParameters`, in
  `backends.tapir_parameters`, also replaces `CausalTapirParameters`, which had the same fields.
- **Breaking:** the `result` folder is `results`.

### Migration

Settings and presets (the `point_tracker` section):

| Before | After |
| ------ | ----- |
| `device`, `precision`, `runtime`, `onnx_runtime`, `triton_url`, `triton_protocol` | the same keys under `execution` |
| `parameters.frame_batch_size: 16` | `execution.batch_size: 16` |
| `weights_path: facebook/cotracker3/scaled_offline.pth` | `weights: {name: cotracker3-scaled-offline}`; the Hub path works too |
| `weights_license: MIT` | `weights: {license: MIT}` |

Python:

| Before | After |
| ------ | ----- |
| `settings.build(downloader)` | `TrackerLoader.load(settings, downloader)` |
| `settings.export(directory, GraphExportSettings(...), downloader)` | `TrackerExporter.export(settings, directory, OnnxExportSettings(...), model_downloader=downloader)` |
| `PointTrackerSettings(..., device=Device.CUDA)`, `settings.device` | `PointTrackerSettings(..., execution=RuntimeSettings(device=Device.CUDA))`, `settings.execution.device` |
| `settings.backend_parameters`, `TrackerBackend.parameters_type` | `settings.parameters`, `TrackerBackend.loader.PARAMETERS` |
| `track(TrackingDirection.FORWARD)`, `track(TrackingDirection.BIDIRECTIONAL)` | `track(is_bidirectional=False)`, `track()` |
| `TRACKER_WEIGHTS.get(TrackerCheckpoint.COTRACKER3_SCALED_OFFLINE)` | `TRACKER_WEIGHTS.get("cotracker3-scaled-offline")` |
| `from point_tracker import Device, Precision, RuntimeKind, OnnxRuntimeOptions, ...` | `from inference_engine import ...` |
| `from point_tracker import ImageSize` | `from image_tools import ImageSize` |
| `from point_tracker import BoolArray, Float64Array, Int64Array, UInt8Array` | `from array_type import ...` |
| `PointTracker(settings, video_model, StreamTrackingModel(open_stream, threshold))` | `PointTracker(settings, video_model, license, open_stream)` |
| `PointTrackerSettings(weights_path=path, weights_license=License.MIT)` | `PointTrackerSettings(weights=WeightsSettings(name=path, license=License.MIT))` |
| `tracker.use_assessment` | `UseAssessment.of(tracker.license, use)` |

Internal modules, under `point_tracker`:

| Before | After |
| ------ | ----- |
| `result.TrackEstimate`, `result.estimate` | `TrackEstimate` of the package root, `backends.estimate` |
| `backends.<backend>.graph_runtimes.<Backend>GraphRuntimes(encoder=..., ...)` | `backends.<backend>.model_runtimes.<Backend>ModelRuntimes(runtimes)`, a mapping by role |
| `graph_role` and `tensor_name` of a backend | the role constants of `<Backend>ModelRuntimes`; tensors have the names the modules of the fork declare |
| `CoTracker3SupportGrid(size).points(height, width)` | `CoTracker3CheckpointConfiguration.support_points(size)` |
| `graphs.TrackerExportManifest` | `export.TrackerExportManifest` |
| `graphs.GraphSpecification`, `graphs.BatchedGraph` | `inference_engine.OnnxModelSource`, `ModelRuntimes.run_in_batches` |

## [0.1.0] - 2026-12-27

### Added

- One parameter dataclass per backend: `CoTracker3Parameters`, `TapirParameters`, `CausalTapirParameters`,
  `TapNextParameters` and `AllTrackerParameters`; `settings.backend_parameters` is the one built from `parameters`.
- `TrackerCheckpoint`: the checkpoint names of `TRACKER_WEIGHTS`.
- `PointTrackerSettings.export` takes the `GraphExportSettings` of `inference-engine`, which every package exporting
  graphs shares; it adds the choice of the ONNX operator set.

### Fixed

- The `tapir/bootstapir_512` and `tapnext/tapnextpp_512` presets could not be built with `DataclassInitializer`, which
  takes no section for a field that may also be `null`. `model_size` is now a section with `width` and `height`, both
  `null` for the backend's own size.
- An export of a local checkpoint whose manifest holds `source_weights: null` loads; it was refused.
- States of TAPNext queries added to a stream are made on the device instead of on the host and copied.

### Changed

- **Breaking:** `parameters` of settings and presets holds what only the chosen `backend` has. A parameter the backend
  does not have is an error when the settings are made, not when they build.
- **Breaking:** requires `inference-engine` 0.2.0, `image-container` 0.4.0 and `image-size` 0.1.0 or later.
- `point_tracker.ImageSize` is `image_size.ImageSize`, with the same fields and checks, so sizes pass between the
  packages without conversion.
- `PointFrame` and `PointTrajectory` share `to_points` through their base class `PointPositions`.
- **Breaking:** file names no longer repeat their folder, and what only one backend uses is in its folder, in classes
  that carry its name; the tables below list the moves. Root imports of queries, results, sessions, streams, frames,
  settings and `TrackerBackend` are unchanged, as are preset paths, tracking results and export directories: existing
  exports load.

### Removed

- **Breaking:** `PointTrackerSettings.export_onnx` and `export_triton`, which wrote the ONNX files or the Triton model
  repository, and `graphs.ExportTargets`, which chose where each graph went; `export` does both. File and model names
  and the manifest are the same.
- **Breaking:** `TrackingParameters`, `TrackingParameter`, `TrackerLoader`, and `SUPPORTED_PARAMETERS`, `BACKEND` and
  `read_configuration` of loaders.

### Migration

Settings and presets (the `point_tracker` section); `backend` and the other keys are unchanged:

| Before | After |
| ------ | ----- |
| `frame_batch_size: 16` | `parameters.frame_batch_size`, of `cotracker3`, `tapir` and `alltracker`; the others never used it |
| `point_batch_size: 256` | `parameters.point_batch_size`, of `tapir` and `causal_tapir`; the others never used it |
| `parameters.iteration_count` | the same, not of `tapnext` |
| `parameters.support_grid_size` | the same, of `cotracker3` only |
| `parameters.model_size: null` | `parameters.model_size: {width: null, height: null}`, not of `cotracker3` |
| `parameters.is_certainty_weighted` | the same, of `tapnext` only |
| `parameters=TrackingParameters(iteration_count=2)` | `parameters={"iteration_count": 2}` |
| `TrackingParameters(model_size=ImageSize(width=512, height=288))` | `{"model_size": {"width": 512, "height": 288}}` |
| `settings.parameters.iteration_count` | `settings.backend_parameters.iteration_count` |

Presets keep their paths, `config/<backend>/<name>.yaml`; their `parameters` are now:

| Folder | Presets | `parameters` |
| ------ | ------- | ------------ |
| `cotracker3/` | `offline`, `online` | `iteration_count`, `support_grid_size`, `frame_batch_size` |
| `tapir/` | `tapir`, `bootstapir`, `bootstapir_512` | `iteration_count`, `model_size`, `frame_batch_size`, `point_batch_size` |
| `causal_tapir/` | `bootstapir` | `iteration_count`, `model_size`, `point_batch_size` |
| `tapnext/` | `bootstapnext`, `tapnextpp`, `tapnextpp_512` | `model_size`, `is_certainty_weighted` |
| `alltracker/` | `alltracker`, `alltracker_kubric`, `tiny`, `tiny_kubric` | `iteration_count`, `model_size`, `frame_batch_size` |

Exports, on `PointTrackerSettings`:

| Before | After |
| ------ | ----- |
| `export_onnx(directory)` | `export(directory)` |
| `export_triton(directory)` | `export(directory, GraphExportSettings(runtime=RuntimeKind.TRITON))` |
| `export_triton(directory, model_name_prefix=prefix)` | `GraphExportSettings(runtime=RuntimeKind.TRITON, triton_model_name_prefix=prefix)` |
| `export_triton(directory, config=config)` | `GraphExportSettings(runtime=RuntimeKind.TRITON, triton_model=config)` |
| `BackendLoader.export(..., ExportTargets.onnx(directory), ...)` | `BackendLoader.export(..., GraphExportSettings(), ...)` |

Modules, under `point_tracker`:

| Before | After |
| ------ | ----- |
| `parameters` | removed with `TrackingParameters` |
| `options` | `backends.backend`, `direction` |
| `queries.query_points` | `queries.points` |
| `result.point_frame`, `point_tracks`, `point_trajectory`, `track_estimate` | `result.frame`, `tracks`, `trajectory`, `estimate` |
| `frames.frame_input`, `video_frames` | `frames.input`, `video` |
| `frames.FrameWindow` | `backends.frame_window.FrameWindow` |
| `image_size.ImageSize` | `ImageSize` of the `image-size` package, also `point_tracker.ImageSize` |
| `visualization.track_renderer` | `visualization.renderer` |
| `graphs.batched_graph`, `graph_specification`, `loaded_graphs` | `graphs.batched`, `specification`, `loaded` |
| `graphs.export_targets` | removed with `ExportTargets` |
| `graphs.manifest` | `graphs.export_manifest` |
| `graphs.checkpoint_file` | `weights.checkpoint_file` |
| `weights.tracker_weights` | `weights.catalog` |
| `resizing.model_frame`, `resizing.model_frames.tapnet` | `backends.model_frame`, `backends.tapnet_model_frame` |
| `resizing.model_frames.alltracker`, `resizing.model_frames.cotracker` | `backends.alltracker.model_frame`, `backends.cotracker3.model_frame` |
| `backends.backend_loader`, `backends.<backend>.backend_loader` | `backends.loader`, `backends.<backend>.loader` |
| `backends.video_tracking_model`, also of each backend | `video_model` in the same folder |
| `backends.stream_tracking_model`, `stream_tracking_state`, also of each backend | `stream_model`, `stream_state` in the same folder |
| `backends.stream_replay` | `backends.stream_replay` (one module) |
| `backends.<backend>.configuration` | `backends.<backend>.checkpoint_configuration` |
| `backends.tapir.logits` | `backends.tapir_logits` |
| `backends.cotracker3.window_output` | `backends.cotracker3.window_tracks` |
| `backends.tapnext.recurrence`, `step_output` | `backends.tapnext.recurrent_run`, `step_prediction` |
| `backends.alltracker.run_slot`, `refined_window` | `backends.alltracker.stream_anchor_run`, `window_flows` |

Classes:

| Before | After |
| ------ | ----- |
| `BackendLoader.read_configuration` | `BackendLoader.CONFIGURATION`, the configuration dataclass |
| `BackendLoader()` | made with the parameters of the backend |
| `BackendLoader.assemble` returning a `PointTracker` | returns the video and stream models |
| `CoTracker3Configuration`, and likewise of every backend | `CoTracker3CheckpointConfiguration`, and likewise |
| `CoTrackerModelFrame` | `CoTracker3ModelFrame` |
| `SupportGrid`, `WindowOutput` | `CoTracker3SupportGrid`, `CoTracker3WindowTracks` |
| `FeatureLevels` | `TapirFeatureLevels` |
| `LevelSize` | `image_size.ImageSize`, which holds the same width and height |
| `LevelSize.suffix`, roles of `TapirGraphRuntimes` | `TapirGraphRole.at(size)` |
| `CausalHistory` | `CausalTapirPointHistory` |
| `RecurrentState`, `Recurrence`, `StepOutput` | `TapNextRecurrentState`, `TapNextRecurrentRun`, `TapNextStepPrediction` |
| `AnchorRun`, `RunSlot`, `RefinedWindow` | `AllTrackerAnchorRun`, `AllTrackerStreamAnchorRun`, `AllTrackerWindowFlows` |
| `TrackerExportManifest.FILE_NAME` | `TrackerExportManifest.MANIFEST_FILE`; the dataclass takes keyword arguments only |
