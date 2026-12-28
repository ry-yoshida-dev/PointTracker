# tests

## Overview

Unit tests that run without downloading weights, on drifting fake models and stub models, plus comparisons with the
authors' predictors on real checkpoints (marked `slow`, skipped unless `pytest --run-slow` is given).

## Components

| Component | Description |
| --------- | ----------- |
| [conftest.py](./conftest.py) | Shared fixtures (a small random video, settings, a tracker on drifting models) and the `--run-slow` option. |
| [function_model.py](./function_model.py) | `FunctionModel`: a model runtime computing its outputs with a Python function, for stub models. |
| [sample_video.py](./sample_video.py) | Frames of a real video for the tests on released checkpoints. |
| [drifting/](./drifting/README.md) | Offline and streaming fake models whose points drift one pixel right per frame after their query frame. |
| [drift_backend/](./drift_backend/README.md) | Toy backend with an exportable model, for loading and exporting. |
| [stub_backends/](./stub_backends/README.md) | Stub models of TAPIR, causal TAPIR and TAPNext. |
| [stub_hub.py](./stub_hub.py) | `StubHub`: stands in for the Hugging Face Hub. |
| [code_on_load.py](./code_on_load.py) | `CodeOnLoad`: an object that runs code when unpickled. |
| [test_point_selectors.py](./test_point_selectors.py) | Grid layouts, the coordinates, grid, mask and dense selectors, and reversed query points. |
| [test_frame_window.py](./test_frame_window.py) | `FrameWindow` sliding, padding and size checks. |
| [test_frame_adapters.py](./test_frame_adapters.py) | CoTracker frame resizing and coordinate round trips, one-pixel frames included. |
| [test_results.py](./test_results.py) | `PointTracks` selection, frames and gathering, conversion to `Points2D`, visibility checks, `TrackEstimate` joining and `TrackRenderer`. |
| [test_track_renderer.py](./test_track_renderer.py) | `TrackRenderer` markers, trails, occluded and untracked points, stable colors, frame inputs and rejected arguments. |
| [test_session.py](./test_session.py) | Point ids, both tracking directions, removal, empty sessions, threshold override, and gathering and checks of frames. |
| [test_stream.py](./test_stream.py) | Settling after the model's delay, gathering into tracks, finishing and frame size checks. |
| [test_stream_replay.py](./test_stream_replay.py) | Offline tracking with a streaming model, forward and in both directions. |
| [test_settings.py](./test_settings.py) | The loader of each backend and the parameters it rejects, settings out of range, imports of the chosen backend only, and the TAPNext state of new queries. |
| [test_backend_loader.py](./test_backend_loader.py) | ONNX export of a toy backend tracking like PyTorch, model names of its Triton export, reading of the record of an earlier export, rejection of an export made for another runtime or backend, of exporting an export and of unknown parameters, and use checks of checkpoints and exports. |
| [test_checkpoint_resolver.py](./test_checkpoint_resolver.py) | Catalog, other Hub and local checkpoints on a stub Hub: pinning, digests, licensing, revisions, the pickle scan, and the declarations of the catalog. |
| [test_cotracker3.py](./test_cotracker3.py) | CoTracker3 on stub models: query positions, support grid, frame batching, window settling and carrying, late points and replay. |
| [test_cotracker3_pretrained.py](./test_cotracker3_pretrained.py) | CoTracker3 offline and online checkpoints matching the authors' predictors on a real video, short streams included (slow). |
| [test_tapnet.py](./test_tapnet.py) | TAPIR, causal TAPIR and TAPNext on stub models: coordinate mapping, level averaging and point batches, points joining mid-stream, backward runs and streams. |
| [test_tapnet_pretrained.py](./test_tapnet_pretrained.py) | BootsTAPIR, causal BootsTAPIR and BootsTAPNext matching the authors' models on a real video (slow). |
| [test_alltracker.py](./test_alltracker.py) | AllTracker on stub models: padding and sizes, window schedule in both directions, streams with late runs. |
| [test_alltracker_pretrained.py](./test_alltracker_pretrained.py) | AllTracker offline and streaming matching the authors' demo on a real video (slow). |
| [test_presets.py](./test_presets.py) | Every YAML preset setting every field and every parameter of its backend and building settings, presets for every backend, and a catalog declaring exactly the preset checkpoints. |
