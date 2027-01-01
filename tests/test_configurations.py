import dataclasses
from typing import TYPE_CHECKING

import pytest
from image_tools import ImageSize

from point_tracker.backends.alltracker.checkpoint_configuration import AllTrackerCheckpointConfiguration
from point_tracker.backends.alltracker.parameters import AllTrackerParameters
from point_tracker.backends.causal_tapir.checkpoint_configuration import CausalTapirCheckpointConfiguration
from point_tracker.backends.cotracker3.checkpoint_configuration import CoTracker3CheckpointConfiguration
from point_tracker.backends.cotracker3.parameters import CoTracker3Parameters
from point_tracker.backends.cowtracker2.checkpoint_configuration import CowTracker2CheckpointConfiguration
from point_tracker.backends.cowtracker2.parameters import CowTracker2Parameters
from point_tracker.backends.tapir.checkpoint_configuration import TapirCheckpointConfiguration
from point_tracker.backends.tapir.feature_levels import TapirFeatureLevels
from point_tracker.backends.tapir_parameters import TapirParameters
from point_tracker.backends.tapnext.checkpoint_configuration import TapNextCheckpointConfiguration
from point_tracker.backends.track_on.checkpoint_configuration import TrackOnCheckpointConfiguration
from point_tracker.backends.track_on.parameters import TrackOnParameters

if TYPE_CHECKING:
    from _typeshed import DataclassInstance

ALLTRACKER: AllTrackerCheckpointConfiguration = AllTrackerCheckpointConfiguration(
    window_frame_count=16, window_step=8, iteration_count=4
)
CAUSAL_TAPIR: CausalTapirCheckpointConfiguration = CausalTapirCheckpointConfiguration(
    model_height=8, model_width=8, iteration_count=4, refinement_step_count=2, block_count=3, hidden_dimension=4
)
COTRACKER3: CoTracker3CheckpointConfiguration = CoTracker3CheckpointConfiguration(
    window_frame_count=16, model_height=8, model_width=8, iteration_count=4
)
COWTRACKER2: CowTracker2CheckpointConfiguration = CowTracker2CheckpointConfiguration(model_height=8, model_width=8)
TAPIR: TapirCheckpointConfiguration = TapirCheckpointConfiguration(model_height=8, model_width=8, iteration_count=4)
TAPNEXT: TapNextCheckpointConfiguration = TapNextCheckpointConfiguration(
    model_height=8,
    model_width=8,
    coordinate_height=8,
    coordinate_width=8,
    patch_count=1,
    depth=2,
    convolution_history=3,
    lru_width=4,
)
TRACK_ON: TrackOnCheckpointConfiguration = TrackOnCheckpointConfiguration(model_height=8, model_width=8, memory_size=4)

# A value of the field that is just accepted, and the nearest one that is not.
LIMITS: list[tuple["DataclassInstance", str, int, int]] = [
    (ALLTRACKER, "window_step", 1, 0),
    (ALLTRACKER, "window_step", 8, 9),
    (ALLTRACKER, "window_frame_count", 16, 15),
    (ALLTRACKER, "iteration_count", 1, 0),
    (AllTrackerParameters(), "iteration_count", 1, 0),
    *((CAUSAL_TAPIR, field.name, 1, 0) for field in dataclasses.fields(CAUSAL_TAPIR)),
    (COTRACKER3, "window_frame_count", 2, 1),
    (COTRACKER3, "model_height", 2, 1),
    (COTRACKER3, "model_width", 2, 1),
    (COTRACKER3, "iteration_count", 1, 0),
    (CoTracker3Parameters(), "iteration_count", 1, 0),
    (CoTracker3Parameters(), "support_grid_size", 0, -1),
    (COWTRACKER2, "model_height", 1, 0),
    (COWTRACKER2, "model_width", 1, 0),
    (CowTracker2Parameters(window_stride=2), "window_length", 2, 1),
    (CowTracker2Parameters(), "window_stride", 1, 0),
    (CowTracker2Parameters(), "window_stride", 125, 126),
    (CowTracker2Parameters(), "max_memory_frames", 1, 0),
    (CowTracker2Parameters(), "max_point_frames", 1, 0),
    (TAPIR, "model_height", 1, 0),
    (TAPIR, "model_width", 1, 0),
    (TAPIR, "iteration_count", 1, 0),
    (TapirParameters(), "iteration_count", 1, 0),
    (TapirParameters(), "point_batch_size", 1, 0),
    *((TAPNEXT, field.name, 1, 0) for field in dataclasses.fields(TAPNEXT)),
    *((TRACK_ON, field.name, 1, 0) for field in dataclasses.fields(TRACK_ON)),
    (TrackOnParameters(), "support_grid_size", 0, -1),
    (TrackOnParameters(), "memory_size", 1, 0),
]


@pytest.mark.parametrize(
    ("valid", "name", "accepted", "rejected"),
    LIMITS,
    ids=[f"{type(valid).__name__}-{name}-{rejected}" for valid, name, _, rejected in LIMITS],
)
def test_a_field_is_accepted_up_to_its_limit(
    valid: "DataclassInstance", name: str, accepted: int, rejected: int
) -> None:
    dataclasses.replace(valid, **{name: accepted})
    with pytest.raises(ValueError):
        dataclasses.replace(valid, **{name: rejected})


def test_a_cowtracker2_without_support_points_is_allowed() -> None:
    assert CowTracker2Parameters(support_radius=0.0).support_radius == 0.0
    assert CowTracker2Parameters(support_radius=None, max_point_frames=None).support_radius is None


def test_the_window_of_a_cotracker3_checkpoint_tells_whether_it_tracks_online() -> None:
    assert COTRACKER3.is_online and COTRACKER3.window_step == 8
    assert not dataclasses.replace(COTRACKER3, window_frame_count=60).is_online


def test_configurations_give_the_model_size_as_width_and_height() -> None:
    expected: ImageSize = ImageSize(width=16, height=8)
    for configuration in (CAUSAL_TAPIR, COTRACKER3, TAPIR, TAPNEXT, TRACK_ON):
        assert dataclasses.replace(configuration, model_width=16).model_size == expected


def test_tapir_needs_a_refinement_level() -> None:
    size: ImageSize = ImageSize(width=8, height=8)
    with pytest.raises(ValueError, match="at least one refinement level"):
        TapirFeatureLevels(initial=size, refinements=())
    assert TapirFeatureLevels(initial=size, refinements=(size, size)).distinct == (size,)
