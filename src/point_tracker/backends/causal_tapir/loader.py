from collections.abc import Callable, Mapping
from functools import partial
from typing import TYPE_CHECKING, ClassVar

import torch
from image_tools import ImageSize
from inference_engine import ModelRuntime, OnnxModelSource
from model_downloader import DownloadedModel

from ..loader import BackendLoader
from ..offline_model import OfflineTrackingModel
from ..online_model import OnlineTrackingModel
from ..online_replay import OnlineReplayTrackingModel
from ..tapir_parameters import TapirParameters
from .checkpoint_configuration import CausalTapirCheckpointConfiguration
from .model_runtimes import CausalTapirModelRuntimes
from .online_model import CausalTapirOnlineTrackingModel

if TYPE_CHECKING:
    from tapnet.graphs.tapir import CausalTapirGraphs


class CausalTapirBackendLoader(BackendLoader[TapirParameters, CausalTapirCheckpointConfiguration]):
    """
    Loads the causal BootsTAPIR checkpoint with ``tapnet.graphs`` of the ``tapnet`` package.

    It tracks online, and whole videos by replaying them.
    """

    PARAMETERS: type[TapirParameters] = TapirParameters
    CONFIGURATION: type[CausalTapirCheckpointConfiguration] = CausalTapirCheckpointConfiguration
    EXAMPLE_FRAME_COUNT: ClassVar[int] = 2
    EXAMPLE_POINT_COUNT: ClassVar[int] = 2

    def read_checkpoint(
        self, checkpoint: DownloadedModel
    ) -> tuple[CausalTapirCheckpointConfiguration, dict[str, OnnxModelSource]]:
        """
        Load the causal checkpoint as its query encoder and step.

        Parameters
        ----------
        checkpoint : DownloadedModel
            ``causal_bootstapir_checkpoint.pt`` of ``google/tapnet``, or a checkpoint like it.

        Returns
        -------
        tuple[CausalTapirCheckpointConfiguration, dict[str, OnnxModelSource]]
            Configuration and models of the checkpoint.

        Raises
        ------
        ModuleNotFoundError
            If the ``tapnet`` extra is not installed.
        """
        from tapnet.graphs.tapir import CausalTapirGraphs, TapirConfig

        size: ImageSize = self._parameters.model_size.size or CausalTapirCheckpointConfiguration.DEFAULT_MODEL_SIZE
        iteration_count: int = (
            self._parameters.iteration_count or CausalTapirCheckpointConfiguration.DEFAULT_ITERATION_COUNT
        )
        graphs: CausalTapirGraphs = CausalTapirGraphs.from_checkpoint(
            checkpoint.weights_path,
            TapirConfig.for_video_size((size.height, size.width), iteration_count=iteration_count),
        )
        history_shape: torch.Size = graphs.initial_state(1).input_history.shape
        configuration: CausalTapirCheckpointConfiguration = CausalTapirCheckpointConfiguration(
            model_height=size.height,
            model_width=size.width,
            iteration_count=iteration_count,
            refinement_step_count=int(history_shape[1]),
            block_count=int(history_shape[2]),
            hidden_dimension=int(history_shape[4]),
        )
        return configuration, self._sources(graphs, size)

    def assemble(
        self,
        configuration: CausalTapirCheckpointConfiguration,
        runtimes: Mapping[str, ModelRuntime],
    ) -> tuple[OfflineTrackingModel, Callable[[], OnlineTrackingModel] | None]:
        """
        Build the online model and the replay of it over videos.

        Parameters
        ----------
        configuration : CausalTapirCheckpointConfiguration
            Configuration of the checkpoint.
        runtimes : Mapping[str, ModelRuntime]
            Runtime of every model, by role.

        Returns
        -------
        tuple[OfflineTrackingModel, Callable[[], OnlineTrackingModel] | None]
            The replay of the online model and what opens one.

        Raises
        ------
        ValueError
            If ``parameters`` ask for another model size or iteration count than the exported models have.
        """
        self._require_exported_model_size(self._parameters.model_size.size, configuration.model_size)
        self._require_exported_iteration_count(self._parameters.iteration_count, configuration.iteration_count)
        open_online_model: Callable[[], OnlineTrackingModel] = partial(
            CausalTapirOnlineTrackingModel,
            CausalTapirModelRuntimes(runtimes),
            configuration,
            self._parameters.point_batch_size,
        )
        return (
            OnlineReplayTrackingModel(open_online_model, CausalTapirOnlineTrackingModel.VISIBILITY_THRESHOLD),
            open_online_model,
        )

    def _sources(self, graphs: "CausalTapirGraphs", size: ImageSize) -> dict[str, OnnxModelSource]:
        frames: torch.Tensor = torch.rand(self.EXAMPLE_FRAME_COUNT, 3, size.height, size.width) * 2.0 - 1.0
        query_points: torch.Tensor = torch.tensor([[0.0, 10.0, 20.0], [1.0, 100.0, 60.0]])
        with torch.no_grad():
            low_resolution_query_features, high_resolution_query_features = graphs.query_encoder(frames, query_points)
        return {
            CausalTapirModelRuntimes.QUERY_ENCODER: OnnxModelSource(
                module=graphs.query_encoder,
                example_inputs={"frames": frames, "query_points": query_points},
                output_names=graphs.query_encoder.output_names,
                dynamic_axes=graphs.query_encoder.dynamic_axes,
                is_batched=False,
            ),
            CausalTapirModelRuntimes.STEP: OnnxModelSource(
                module=graphs.step,
                example_inputs={
                    "frame": frames[0],
                    "low_resolution_query_features": low_resolution_query_features,
                    "high_resolution_query_features": high_resolution_query_features,
                    **graphs.initial_state(self.EXAMPLE_POINT_COUNT).as_inputs(),
                },
                output_names=graphs.step.output_names,
                dynamic_axes=graphs.step.dynamic_axes,
                is_batched=False,
            ),
        }
