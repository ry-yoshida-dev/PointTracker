from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

import torch
from inference_engine import GraphRuntime

from ...graphs import GraphSpecification, LoadedGraphs
from ..loader import BackendLoader
from ..stream_model import StreamTrackingModel
from ..stream_replay import StreamReplayVideoTrackingModel
from ..video_model import VideoTrackingModel
from .checkpoint_configuration import CoTracker3CheckpointConfiguration
from .graph_role import CoTracker3GraphRole
from .graph_runtimes import CoTracker3GraphRuntimes
from .parameters import CoTracker3Parameters
from .stream_model import CoTracker3StreamTrackingModel
from .tensor_name import CoTracker3TensorName
from .video_model import CoTracker3VideoTrackingModel

if TYPE_CHECKING:
    from cotracker.graphs import CoTrackerThreeGraphs


class CoTracker3BackendLoader(BackendLoader[CoTracker3Parameters, CoTracker3CheckpointConfiguration]):
    """
    Loads CoTracker3 checkpoints with the graphs of the ``cotracker`` package.

    The offline checkpoint becomes an offline model; the online checkpoint a streaming model that also tracks whole
    videos by replaying them.
    """

    CONFIGURATION: type[CoTracker3CheckpointConfiguration] = CoTracker3CheckpointConfiguration
    DEFAULT_ITERATION_COUNT: ClassVar[int] = 6
    OFFLINE_SUPPORT_GRID_SIZE: ClassVar[int] = 6
    ONLINE_SUPPORT_GRID_SIZE: ClassVar[int] = 0
    EXAMPLE_FRAME_COUNT: ClassVar[int] = 3
    EXAMPLE_TRACK_COUNT: ClassVar[int] = 2

    def read_checkpoint(self, checkpoint: Path) -> LoadedGraphs[CoTracker3CheckpointConfiguration]:
        """
        Load a CoTracker3 checkpoint as its encoder, track feature sampler and window refiner.

        Parameters
        ----------
        checkpoint : Path
            ``scaled_offline.pth`` or ``scaled_online.pth`` of ``facebook/cotracker3``, or a checkpoint like them.

        Returns
        -------
        LoadedGraphs[CoTracker3CheckpointConfiguration]
            Graphs and configuration of the checkpoint.

        Raises
        ------
        ModuleNotFoundError
            If the ``cotracker`` extra is not installed.
        """
        from cotracker.graphs import CoTrackerThreeGraphs

        iteration_count: int = self._parameters.iteration_count or self.DEFAULT_ITERATION_COUNT
        graphs: CoTrackerThreeGraphs = CoTrackerThreeGraphs.from_checkpoint(checkpoint, iteration_count=iteration_count)
        model_height, model_width = graphs.model_resolution
        configuration: CoTracker3CheckpointConfiguration = CoTracker3CheckpointConfiguration(
            window_frame_count=graphs.window_len,
            model_height=model_height,
            model_width=model_width,
            iteration_count=iteration_count,
        )
        return LoadedGraphs(configuration=configuration, graphs=self._specifications(graphs, configuration))

    def assemble(
        self,
        configuration: CoTracker3CheckpointConfiguration,
        graphs: Mapping[str, GraphRuntime],
    ) -> tuple[VideoTrackingModel, StreamTrackingModel | None]:
        """
        Build the offline model, or the streaming model and its replay, on the graphs.

        Parameters
        ----------
        configuration : CoTracker3CheckpointConfiguration
            Configuration of the checkpoint.
        graphs : Mapping[str, GraphRuntime]
            The three graphs by role.

        Returns
        -------
        tuple[VideoTrackingModel, StreamTrackingModel | None]
            The offline model alone, or the replay of the streaming model and the streaming model.

        Raises
        ------
        ValueError
            If ``parameters.iteration_count`` differs from the iteration count fixed in exported graphs.
        """
        self._require_exported_iteration_count(self._parameters.iteration_count, configuration.iteration_count)
        runtimes: CoTracker3GraphRuntimes = CoTracker3GraphRuntimes(
            encoder=graphs[CoTracker3GraphRole.ENCODER],
            sampler=graphs[CoTracker3GraphRole.TRACK_FEATURE_SAMPLER],
            refiner=graphs[CoTracker3GraphRole.WINDOW_REFINER],
        )
        if not configuration.is_online:
            support_grid_size: int = self._support_grid_size(self.OFFLINE_SUPPORT_GRID_SIZE)
            video_model: CoTracker3VideoTrackingModel = CoTracker3VideoTrackingModel(
                runtimes, configuration, support_grid_size, self._parameters.frame_batch_size
            )
            return video_model, None
        stream_model: CoTracker3StreamTrackingModel = CoTracker3StreamTrackingModel(
            runtimes, configuration, self._support_grid_size(self.ONLINE_SUPPORT_GRID_SIZE)
        )
        return StreamReplayVideoTrackingModel(stream_model), stream_model

    def _support_grid_size(self, default: int) -> int:
        return default if self._parameters.support_grid_size is None else self._parameters.support_grid_size

    def _specifications(
        self, graphs: "CoTrackerThreeGraphs", configuration: CoTracker3CheckpointConfiguration
    ) -> tuple[GraphSpecification, ...]:
        frames, tracks = self.EXAMPLE_FRAME_COUNT, self.EXAMPLE_TRACK_COUNT
        height, width = configuration.model_height, configuration.model_width
        feature_maps: torch.Tensor = torch.randn(
            frames, graphs.feature_dimension, height // graphs.stride, width // graphs.stride
        )
        coordinates: torch.Tensor = torch.tensor([[10.0, 20.0], [300.0, 200.0]])
        support_shape: tuple[int, ...] = (
            graphs.level_count,
            tracks,
            graphs.support_window.point_count,
            graphs.feature_dimension,
        )
        return (
            GraphSpecification(
                role=CoTracker3GraphRole.ENCODER,
                module=graphs.encoder,
                example_inputs={CoTracker3TensorName.FRAMES: torch.rand(frames, 3, height, width) * 255.0},
                output_names=graphs.encoder.output_names,
                dynamic_axes=graphs.encoder.dynamic_axes,
                is_batched=True,
            ),
            GraphSpecification(
                role=CoTracker3GraphRole.TRACK_FEATURE_SAMPLER,
                module=graphs.track_feature_sampler,
                example_inputs={
                    CoTracker3TensorName.FEATURE_MAPS: feature_maps,
                    CoTracker3TensorName.QUERY_FRAMES: torch.tensor([0, frames - 1], dtype=torch.int64),
                    CoTracker3TensorName.QUERY_COORDINATES: coordinates,
                },
                output_names=graphs.track_feature_sampler.output_names,
                dynamic_axes=graphs.track_feature_sampler.dynamic_axes,
                is_batched=False,
            ),
            GraphSpecification(
                role=CoTracker3GraphRole.WINDOW_REFINER,
                module=graphs.window_refiner,
                example_inputs={
                    CoTracker3TensorName.FEATURE_MAPS: feature_maps,
                    CoTracker3TensorName.TRACK_SUPPORT: torch.randn(*support_shape),
                    CoTracker3TensorName.COORDINATES: coordinates[None].expand(frames, tracks, 2).contiguous(),
                    CoTracker3TensorName.VISIBILITY_LOGITS: torch.zeros(frames, tracks),
                    CoTracker3TensorName.CONFIDENCE_LOGITS: torch.zeros(frames, tracks),
                },
                output_names=graphs.window_refiner.output_names,
                dynamic_axes=graphs.window_refiner.dynamic_axes,
                is_batched=False,
            ),
        )
