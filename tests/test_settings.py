import subprocess
import sys

import pytest
import torch
from dataclass_initializer import DataclassInitializer
from image_tools import ImageSize
from inference_engine import RuntimeSettings
from model_downloader import WeightsSettings

from point_tracker import PointTrackerSettings, TrackerBackend
from point_tracker.backends.tapir_parameters import TapirParameters
from point_tracker.backends.tapnext.checkpoint_configuration import TapNextCheckpointConfiguration
from point_tracker.backends.tapnext.recurrent_state import TapNextRecurrentState


@pytest.mark.parametrize("backend", TrackerBackend)
def test_every_backend_has_a_loader_taking_its_default_parameters(backend: TrackerBackend) -> None:
    backend.loader({}, RuntimeSettings())


@pytest.mark.parametrize(
    ("backend", "parameters"),
    [
        (TrackerBackend.TAPNEXT, {"iteration_count": 2}),
        (TrackerBackend.COTRACKER3, {"model_size": {"width": 512, "height": 512}}),
        (TrackerBackend.ALLTRACKER, {"point_batch_size": 8}),
        (TrackerBackend.TAPIR, {"model_size": {"width": 512}}),
        (TrackerBackend.TAPIR, {"model_size": {"width": 512, "height": 0}}),
        (TrackerBackend.TAPIR, {"point_batch_size": 0}),
        (TrackerBackend.COTRACKER3, {"support_grid_size": -1}),
        (TrackerBackend.TRACK_ON, {"model_size": {"width": 512, "height": 512}}),
        (TrackerBackend.TRACK_ON, {"support_grid_size": -1}),
        (TrackerBackend.TRACK_ON, {"memory_size": 0}),
        (TrackerBackend.TRACK_ON, {"backbone_file": " "}),
        (TrackerBackend.COWTRACKER2, {"support_radius": -1.0}),
        (TrackerBackend.COWTRACKER2, {"support_spacing": 0.0}),
        (TrackerBackend.COWTRACKER2, {"window_length": 1, "window_stride": 1}),
        (TrackerBackend.COWTRACKER2, {"window_stride": 126}),
        (TrackerBackend.COWTRACKER2, {"max_memory_frames": 0}),
        (TrackerBackend.COWTRACKER2, {"max_point_frames": 0}),
    ],
)
def test_parameters_the_backend_cannot_apply_are_rejected(
    backend: TrackerBackend, parameters: dict[str, object | None]
) -> None:
    with pytest.raises(ValueError):
        backend.loader(parameters, RuntimeSettings())


def test_a_requested_model_size_is_built_from_its_section() -> None:
    section: dict[str, object | None] = {"model_size": {"width": 512, "height": 256}, "point_batch_size": 8}

    parameters: TapirParameters = DataclassInitializer.build(TapirParameters, section)

    assert parameters.model_size.size == ImageSize(width=512, height=256) and TapirParameters().model_size.size is None
    TrackerBackend.TAPIR.loader(section, RuntimeSettings())


def test_parameters_of_another_type_are_rejected() -> None:
    with pytest.raises(TypeError):
        TrackerBackend.TAPIR.loader({"point_batch_size": "8"}, RuntimeSettings())


def test_visibility_threshold_out_of_range_is_rejected() -> None:
    with pytest.raises(ValueError, match="visibility_threshold"):
        PointTrackerSettings(
            backend=TrackerBackend.TAPIR, weights=WeightsSettings(name="unused.pth"), visibility_threshold=1.5
        )


def test_choosing_a_backend_imports_no_other() -> None:
    script: str = """
import sys
from point_tracker import TrackerBackend

TrackerBackend.TAPNEXT.loader
loaded = {backend for backend in TrackerBackend if f"point_tracker.backends.{backend.value}.loader" in sys.modules}
assert loaded == {TrackerBackend.TAPNEXT}, loaded
assert not {"cotracker", "tapnet", "alltracker", "track_on", "cowtracker2"} & set(sys.modules)
"""
    subprocess.run([sys.executable, "-c", script], check=True)


def test_new_tapnext_queries_start_from_zero_states_of_the_running_type() -> None:
    configuration: TapNextCheckpointConfiguration = TapNextCheckpointConfiguration(
        model_height=8,
        model_width=8,
        coordinate_height=8,
        coordinate_width=8,
        patch_count=1,
        depth=2,
        convolution_history=3,
        lru_width=4,
    )
    zeros: TapNextRecurrentState = TapNextRecurrentState.zeros(configuration, 1)
    running: TapNextRecurrentState = TapNextRecurrentState(
        zeros.video_recurrent_state,
        zeros.video_convolution_state,
        zeros.query_recurrent_state.half() + 1.0,
        zeros.query_convolution_state.half() + 1.0,
    )

    joined: TapNextRecurrentState = running.with_new_queries(2)

    assert joined.query_recurrent_state.shape == (3, 2, 4) and joined.query_convolution_state.shape == (3, 2, 3, 4)
    assert joined.query_recurrent_state.dtype is torch.float16
    assert bool((joined.query_recurrent_state[0] == 1.0).all()) and not bool(joined.query_recurrent_state[1:].any())


def test_only_tapir_and_cowtracker2_cannot_track_online() -> None:
    offline: list[TrackerBackend] = [
        backend for backend in TrackerBackend if not backend.loader({}, RuntimeSettings()).IS_ONLINE_SUPPORTED
    ]
    assert offline == [TrackerBackend.TAPIR, TrackerBackend.COWTRACKER2]
