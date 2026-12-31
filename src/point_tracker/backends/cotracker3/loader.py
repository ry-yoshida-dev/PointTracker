from collections.abc import Callable, Mapping
from functools import partial
from typing import TYPE_CHECKING, ClassVar

import torch
from inference_engine import ModelRuntime, OnnxModelSource
from model_downloader import DownloadedModel

from ..loader import BackendLoader
from ..offline_model import OfflineTrackingModel
from ..online_model import OnlineTrackingModel
from ..online_replay import OnlineReplayTrackingModel
from .checkpoint_configuration import CoTracker3CheckpointConfiguration
from .model_runtimes import CoTracker3ModelRuntimes
from .offline_model import CoTracker3OfflineTrackingModel
from .online_model import CoTracker3OnlineTrackingModel
from .parameters import CoTracker3Parameters

if TYPE_CHECKING:
    from cotracker.graphs import CoTrackerThreeGraphs


class CoTracker3BackendLoader(BackendLoader[CoTracker3Parameters, CoTracker3CheckpointConfiguration]):
    """
    Loads CoTracker3 checkpoints with ``cotracker.graphs`` of the ``cotracker`` package.

    The offline checkpoint becomes an offline model; the online checkpoint tracks online, and whole videos by
    replaying them.
    """

    PARAMETERS: type[CoTracker3Parameters] = CoTracker3Parameters
    CONFIGURATION: type[CoTracker3CheckpointConfiguration] = CoTracker3CheckpointConfiguration
    DEFAULT_ITERATION_COUNT: ClassVar[int] = 6
    OFFLINE_SUPPORT_GRID_SIZE: ClassVar[int] = 6
    ONLINE_SUPPORT_GRID_SIZE: ClassVar[int] = 0
    EXAMPLE_FRAME_COUNT: ClassVar[int] = 3
    EXAMPLE_TRACK_COUNT: ClassVar[int] = 2

    def read_checkpoint(
        self, checkpoint: DownloadedModel
    ) -> tuple[CoTracker3CheckpointConfiguration, dict[str, OnnxModelSource]]:
        """
        Load a CoTracker3 checkpoint as its encoder, track feature sampler and window refiner.

        Parameters
        ----------
        checkpoint : DownloadedModel
            ``scaled_offline.pth`` or ``scaled_online.pth`` of ``facebook/cotracker3``, or a checkpoint like them.

        Returns
        -------
        tuple[CoTracker3CheckpointConfiguration, dict[str, OnnxModelSource]]
            Configuration and models of the checkpoint.

        Raises
        ------
        ModuleNotFoundError
            If the ``cotracker`` extra is not installed.
        """
        from cotracker.graphs import CoTrackerThreeGraphs

        iteration_count: int = self._parameters.iteration_count or self.DEFAULT_ITERATION_COUNT
        graphs: CoTrackerThreeGraphs = CoTrackerThreeGraphs.from_checkpoint(
            checkpoint.weights_path, iteration_count=iteration_count
        )
        model_height, model_width = graphs.model_resolution
        configuration: CoTracker3CheckpointConfiguration = CoTracker3CheckpointConfiguration(
            window_frame_count=graphs.window_len,
            model_height=model_height,
            model_width=model_width,
            iteration_count=iteration_count,
        )
        return configuration, self._sources(graphs, configuration)

    def assemble(
        self,
        configuration: CoTracker3CheckpointConfiguration,
        runtimes: Mapping[str, ModelRuntime],
    ) -> tuple[OfflineTrackingModel, Callable[[], OnlineTrackingModel] | None]:
        """
        Build the offline model, or the online one and the replay of it over videos.

        Parameters
        ----------
        configuration : CoTracker3CheckpointConfiguration
            Configuration of the checkpoint.
        runtimes : Mapping[str, ModelRuntime]
            Runtime of every model, by role.

        Returns
        -------
        tuple[OfflineTrackingModel, Callable[[], OnlineTrackingModel] | None]
            The offline model alone, or the replay of the online one and what opens one.

        Raises
        ------
        ValueError
            If ``parameters.iteration_count`` differs from the iteration count fixed in exported models.
        """
        self._require_exported_iteration_count(self._parameters.iteration_count, configuration.iteration_count)
        models: CoTracker3ModelRuntimes = CoTracker3ModelRuntimes(runtimes)
        if not configuration.is_online:
            support_grid_size: int = self._support_grid_size(self.OFFLINE_SUPPORT_GRID_SIZE)
            offline_model: CoTracker3OfflineTrackingModel = CoTracker3OfflineTrackingModel(
                models, configuration, support_grid_size, self._execution.batch_size
            )
            return offline_model, None
        open_online_model: Callable[[], OnlineTrackingModel] = partial(
            CoTracker3OnlineTrackingModel,
            models,
            configuration,
            self._support_grid_size(self.ONLINE_SUPPORT_GRID_SIZE),
        )
        return (
            OnlineReplayTrackingModel(open_online_model, CoTracker3OnlineTrackingModel.VISIBILITY_THRESHOLD),
            open_online_model,
        )

    def _support_grid_size(self, default: int) -> int:
        return default if self._parameters.support_grid_size is None else self._parameters.support_grid_size

    def _sources(
        self, graphs: "CoTrackerThreeGraphs", configuration: CoTracker3CheckpointConfiguration
    ) -> dict[str, OnnxModelSource]:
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
        return {
            CoTracker3ModelRuntimes.ENCODER: OnnxModelSource(
                module=graphs.encoder,
                example_inputs={"frames": torch.rand(frames, 3, height, width) * 255.0},
                output_names=graphs.encoder.output_names,
                dynamic_axes=graphs.encoder.dynamic_axes,
                is_batched=True,
            ),
            CoTracker3ModelRuntimes.TRACK_FEATURE_SAMPLER: OnnxModelSource(
                module=graphs.track_feature_sampler,
                example_inputs={
                    "feature_maps": feature_maps,
                    "query_frames": torch.tensor([0, frames - 1], dtype=torch.int64),
                    "query_coordinates": coordinates,
                },
                output_names=graphs.track_feature_sampler.output_names,
                dynamic_axes=graphs.track_feature_sampler.dynamic_axes,
                is_batched=False,
            ),
            CoTracker3ModelRuntimes.WINDOW_REFINER: OnnxModelSource(
                module=graphs.window_refiner,
                example_inputs={
                    "feature_maps": feature_maps,
                    "track_support": torch.randn(*support_shape),
                    "coordinates": coordinates[None].expand(frames, tracks, 2).contiguous(),
                    "visibility_logits": torch.zeros(frames, tracks),
                    "confidence_logits": torch.zeros(frames, tracks),
                },
                output_names=graphs.window_refiner.output_names,
                dynamic_axes=graphs.window_refiner.dynamic_axes,
                is_batched=False,
            ),
        }
