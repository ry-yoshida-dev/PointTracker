import dataclasses

import pytest
import torch

from point_tracker import (
    AllTrackerParameters,
    CausalTapirParameters,
    CoTracker3Parameters,
    ImageSize,
    PointTrackerSettings,
    RequestedModelSize,
    RuntimeKind,
    TapirParameters,
    TapNextParameters,
    TrackerBackend,
)
from point_tracker.backends import TrackerParameters
from point_tracker.backends.tapnext.checkpoint_configuration import TapNextCheckpointConfiguration
from point_tracker.backends.tapnext.recurrent_state import TapNextRecurrentState


def settings_of(backend: TrackerBackend, parameters: dict[str, object | None]) -> PointTrackerSettings:
    return PointTrackerSettings(backend=backend, parameters=parameters, weights_path="unused.pth")


@pytest.mark.parametrize(
    ("backend", "expected"),
    [
        (TrackerBackend.COTRACKER3, CoTracker3Parameters()),
        (TrackerBackend.TAPIR, TapirParameters()),
        (TrackerBackend.CAUSAL_TAPIR, CausalTapirParameters()),
        (TrackerBackend.TAPNEXT, TapNextParameters()),
        (TrackerBackend.ALLTRACKER, AllTrackerParameters()),
    ],
)
def test_parameters_default_to_those_of_the_backend(backend: TrackerBackend, expected: object) -> None:
    assert settings_of(backend, {}).backend_parameters == expected


def test_parameters_are_built_from_the_section() -> None:
    settings: PointTrackerSettings = settings_of(
        TrackerBackend.TAPIR, {"model_size": {"width": 512, "height": 256}, "point_batch_size": 8}
    )

    parameters: TrackerParameters = settings.backend_parameters
    assert parameters == TapirParameters(model_size=RequestedModelSize(width=512, height=256), point_batch_size=8)
    assert isinstance(parameters, TapirParameters) and parameters.model_size.size == ImageSize(width=512, height=256)


def test_settings_are_equal_when_their_built_parameters_are() -> None:
    settings: PointTrackerSettings = settings_of(TrackerBackend.COTRACKER3, {})

    assert settings == settings_of(TrackerBackend.COTRACKER3, {"iteration_count": None})
    assert settings != settings_of(TrackerBackend.COTRACKER3, {"iteration_count": 2})
    assert dataclasses.replace(settings, runtime=RuntimeKind.ONNX).backend_parameters == settings.backend_parameters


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
    ],
)
def test_parameters_the_backend_cannot_apply_are_rejected(
    backend: TrackerBackend, parameters: dict[str, object | None]
) -> None:
    with pytest.raises(ValueError):
        settings_of(backend, parameters)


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
