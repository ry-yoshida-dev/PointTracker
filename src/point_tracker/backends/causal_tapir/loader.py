from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

import torch
from image_size import ImageSize
from inference_engine import GraphRuntime

from ...graphs import GraphSpecification, LoadedGraphs
from ..loader import BackendLoader
from ..stream_model import StreamTrackingModel
from ..stream_replay import StreamReplayVideoTrackingModel
from ..video_model import VideoTrackingModel
from .checkpoint_configuration import CausalTapirCheckpointConfiguration
from .graph_role import CausalTapirGraphRole
from .graph_runtimes import CausalTapirGraphRuntimes
from .parameters import CausalTapirParameters
from .stream_model import CausalTapirStreamTrackingModel
from .tensor_name import CausalTapirTensorName

if TYPE_CHECKING:
    from tapnet.graphs.tapir import CausalTapirGraphs


class CausalTapirBackendLoader(BackendLoader[CausalTapirParameters, CausalTapirCheckpointConfiguration]):
    """
    Loads the causal BootsTAPIR checkpoint with the graphs of the ``tapnet`` package.

    It becomes a streaming model that also tracks whole videos by replaying them.
    """

    CONFIGURATION: type[CausalTapirCheckpointConfiguration] = CausalTapirCheckpointConfiguration
    EXAMPLE_FRAME_COUNT: ClassVar[int] = 2
    EXAMPLE_POINT_COUNT: ClassVar[int] = 2

    def read_checkpoint(self, checkpoint: Path) -> LoadedGraphs[CausalTapirCheckpointConfiguration]:
        """
        Load the causal checkpoint as its query encoder and step.

        Parameters
        ----------
        checkpoint : Path
            ``causal_bootstapir_checkpoint.pt`` of ``google/tapnet``, or a checkpoint like it.

        Returns
        -------
        LoadedGraphs[CausalTapirCheckpointConfiguration]
            Graphs and configuration of the checkpoint.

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
            checkpoint, TapirConfig.for_video_size((size.height, size.width), iteration_count=iteration_count)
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
        return LoadedGraphs(configuration=configuration, graphs=self._specifications(graphs, size))

    def assemble(
        self,
        configuration: CausalTapirCheckpointConfiguration,
        graphs: Mapping[str, GraphRuntime],
    ) -> tuple[VideoTrackingModel, StreamTrackingModel | None]:
        """
        Build the streaming model and its replay on the graphs.

        Parameters
        ----------
        configuration : CausalTapirCheckpointConfiguration
            Configuration of the checkpoint.
        graphs : Mapping[str, GraphRuntime]
            The two graphs by role.

        Returns
        -------
        tuple[VideoTrackingModel, StreamTrackingModel | None]
            The replay of the streaming model and the streaming model.

        Raises
        ------
        ValueError
            If ``parameters`` ask for another model size or iteration count than the exported graphs have.
        """
        self._require_exported_model_size(self._parameters.model_size.size, configuration.model_size)
        self._require_exported_iteration_count(self._parameters.iteration_count, configuration.iteration_count)
        stream_model: CausalTapirStreamTrackingModel = CausalTapirStreamTrackingModel(
            CausalTapirGraphRuntimes(
                query_encoder=graphs[CausalTapirGraphRole.QUERY_ENCODER],
                step=graphs[CausalTapirGraphRole.STEP],
            ),
            configuration,
            self._parameters.point_batch_size,
        )
        return StreamReplayVideoTrackingModel(stream_model), stream_model

    def _specifications(self, graphs: "CausalTapirGraphs", size: ImageSize) -> tuple[GraphSpecification, ...]:
        frames: torch.Tensor = torch.rand(self.EXAMPLE_FRAME_COUNT, 3, size.height, size.width) * 2.0 - 1.0
        query_points: torch.Tensor = torch.tensor([[0.0, 10.0, 20.0], [1.0, 100.0, 60.0]])
        with torch.no_grad():
            low_resolution_query_features, high_resolution_query_features = graphs.query_encoder(frames, query_points)
        return (
            GraphSpecification(
                role=CausalTapirGraphRole.QUERY_ENCODER,
                module=graphs.query_encoder,
                example_inputs={CausalTapirTensorName.FRAMES: frames, CausalTapirTensorName.QUERY_POINTS: query_points},
                output_names=graphs.query_encoder.output_names,
                dynamic_axes=graphs.query_encoder.dynamic_axes,
                is_batched=False,
            ),
            GraphSpecification(
                role=CausalTapirGraphRole.STEP,
                module=graphs.step,
                example_inputs={
                    CausalTapirTensorName.FRAME: frames[0],
                    CausalTapirTensorName.LOW_RESOLUTION_QUERY_FEATURES: low_resolution_query_features,
                    CausalTapirTensorName.HIGH_RESOLUTION_QUERY_FEATURES: high_resolution_query_features,
                    **graphs.initial_state(self.EXAMPLE_POINT_COUNT).as_inputs(),
                },
                output_names=graphs.step.output_names,
                dynamic_axes=graphs.step.dynamic_axes,
                is_batched=False,
            ),
        )
