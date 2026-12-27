from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

import torch
from image_size import ImageSize
from inference_engine import GraphRuntime

from ...graphs import GraphSpecification, LoadedGraphs
from ..loader import BackendLoader
from ..stream_model import StreamTrackingModel
from ..video_model import VideoTrackingModel
from .checkpoint_configuration import TapirCheckpointConfiguration
from .feature_levels import TapirFeatureLevels
from .graph_role import TapirGraphRole
from .graph_runtimes import TapirGraphRuntimes
from .parameters import TapirParameters
from .tensor_name import TapirTensorName
from .video_model import TapirVideoTrackingModel

if TYPE_CHECKING:
    from tapnet.graphs.tapir import TapirGraphs


class TapirBackendLoader(BackendLoader[TapirParameters, TapirCheckpointConfiguration]):
    """
    Loads TAPIR and BootsTAPIR checkpoints with the graphs of the ``tapnet`` package, as offline models.
    """

    CONFIGURATION: type[TapirCheckpointConfiguration] = TapirCheckpointConfiguration
    EXAMPLE_FRAME_COUNT: ClassVar[int] = 3

    def read_checkpoint(self, checkpoint: Path) -> LoadedGraphs[TapirCheckpointConfiguration]:
        """
        Load a TAPIR checkpoint as its encoder, query sampler, initial estimator and track refiner.

        Parameters
        ----------
        checkpoint : Path
            ``bootstapir_checkpoint_v2.pt`` or ``tapir_checkpoint_panning.pt`` of ``google/tapnet``, or a checkpoint
            like them.

        Returns
        -------
        LoadedGraphs[TapirCheckpointConfiguration]
            Graphs and configuration of the checkpoint.

        Raises
        ------
        ModuleNotFoundError
            If the ``tapnet`` extra is not installed.
        """
        from tapnet.graphs.tapir import TapirConfig, TapirGraphs

        size: ImageSize = self._parameters.model_size.size or TapirCheckpointConfiguration.DEFAULT_MODEL_SIZE
        configuration: TapirCheckpointConfiguration = TapirCheckpointConfiguration(
            model_height=size.height,
            model_width=size.width,
            iteration_count=self._parameters.iteration_count or TapirCheckpointConfiguration.DEFAULT_ITERATION_COUNT,
        )
        graphs: TapirGraphs = TapirGraphs.from_checkpoint(
            checkpoint,
            TapirConfig.for_video_size((size.height, size.width), iteration_count=configuration.iteration_count),
        )
        return LoadedGraphs(configuration=configuration, graphs=self._specifications(graphs, configuration))

    def assemble(
        self, configuration: TapirCheckpointConfiguration, graphs: Mapping[str, GraphRuntime]
    ) -> tuple[VideoTrackingModel, StreamTrackingModel | None]:
        """
        Build the offline model on the graphs.

        Parameters
        ----------
        configuration : TapirCheckpointConfiguration
            Configuration of the checkpoint.
        graphs : Mapping[str, GraphRuntime]
            Every graph by role.

        Returns
        -------
        tuple[VideoTrackingModel, StreamTrackingModel | None]
            The offline model alone.

        Raises
        ------
        ValueError
            If ``parameters`` ask for another model size or iteration count than the exported graphs have.
        """
        self._require_exported_model_size(self._parameters.model_size.size, configuration.model_size)
        self._require_exported_iteration_count(self._parameters.iteration_count, configuration.iteration_count)
        video_model: TapirVideoTrackingModel = TapirVideoTrackingModel(
            TapirGraphRuntimes(graphs),
            configuration.model_size,
            self.levels(configuration),
            self._parameters.frame_batch_size,
            self._parameters.point_batch_size,
        )
        return video_model, None

    @staticmethod
    def levels(configuration: TapirCheckpointConfiguration) -> TapirFeatureLevels:
        """
        Find the feature levels of a model size as the authors define them.

        Parameters
        ----------
        configuration : TapirCheckpointConfiguration
            Configuration of the checkpoint.

        Returns
        -------
        TapirFeatureLevels
            The initial level and the refinement levels.

        Raises
        ------
        ModuleNotFoundError
            If the ``tapnet`` extra is not installed.
        """
        from tapnet.graphs.tapir import TapirConfig

        tapir_configuration: TapirConfig = TapirConfig.for_video_size(
            (configuration.model_height, configuration.model_width), iteration_count=configuration.iteration_count
        )
        initial_height, initial_width = tapir_configuration.initial_resolution
        return TapirFeatureLevels(
            initial=ImageSize(width=initial_width, height=initial_height),
            refinements=tuple(
                ImageSize(width=width, height=height) for height, width in tapir_configuration.refinement_resolutions
            ),
        )

    def _specifications(
        self, graphs: "TapirGraphs", configuration: TapirCheckpointConfiguration
    ) -> tuple[GraphSpecification, ...]:
        levels: TapirFeatureLevels = self.levels(configuration)
        query_points: torch.Tensor = torch.tensor(
            [[0.0, 10.0, 20.0], [float(self.EXAMPLE_FRAME_COUNT - 1), 100.0, 60.0]]
        )
        specifications: list[GraphSpecification] = []
        features: dict[ImageSize, tuple[torch.Tensor, torch.Tensor]] = {}
        query_features: dict[ImageSize, tuple[torch.Tensor, torch.Tensor]] = {}
        with torch.no_grad():
            for size in levels.distinct:
                frames: torch.Tensor = torch.rand(self.EXAMPLE_FRAME_COUNT, 3, size.height, size.width) * 2.0 - 1.0
                features[size] = graphs.encoder(frames)
                query_features[size] = graphs.query_sampler(*features[size], query_points)
                specifications.extend(
                    (
                        GraphSpecification(
                            role=TapirGraphRole.ENCODER.at(size),
                            module=graphs.encoder,
                            example_inputs={TapirTensorName.FRAMES: frames},
                            output_names=graphs.encoder.output_names,
                            dynamic_axes=graphs.encoder.dynamic_axes,
                            is_batched=True,
                        ),
                        GraphSpecification(
                            role=TapirGraphRole.QUERY_SAMPLER.at(size),
                            module=graphs.query_sampler,
                            example_inputs={
                                TapirTensorName.LOW_RESOLUTION_FEATURES: features[size][0],
                                TapirTensorName.HIGH_RESOLUTION_FEATURES: features[size][1],
                                TapirTensorName.QUERY_POINTS: query_points,
                            },
                            output_names=graphs.query_sampler.output_names,
                            dynamic_axes=graphs.query_sampler.dynamic_axes,
                            is_batched=False,
                        ),
                    )
                )
            initial_inputs: dict[str, torch.Tensor] = {
                TapirTensorName.LOW_RESOLUTION_FEATURES: features[levels.initial][0],
                TapirTensorName.LOW_RESOLUTION_QUERY_FEATURES: query_features[levels.initial][0],
                TapirTensorName.QUERY_POINTS: query_points,
            }
            tracks, occlusion_logits, expected_distance_logits = graphs.initial_estimator(*initial_inputs.values())
        specifications.append(
            GraphSpecification(
                role=TapirGraphRole.INITIAL_ESTIMATOR,
                module=graphs.initial_estimator,
                example_inputs=initial_inputs,
                output_names=graphs.initial_estimator.output_names,
                dynamic_axes=graphs.initial_estimator.dynamic_axes,
                is_batched=False,
            )
        )
        for size in dict.fromkeys(levels.refinements):
            specifications.append(
                GraphSpecification(
                    role=TapirGraphRole.TRACK_REFINER.at(size),
                    module=graphs.track_refiner,
                    example_inputs={
                        TapirTensorName.LOW_RESOLUTION_FEATURES: features[size][0],
                        TapirTensorName.HIGH_RESOLUTION_FEATURES: features[size][1],
                        TapirTensorName.LOW_RESOLUTION_QUERY_FEATURES: query_features[size][0],
                        TapirTensorName.HIGH_RESOLUTION_QUERY_FEATURES: query_features[size][1],
                        TapirTensorName.TRACKS: tracks,
                        TapirTensorName.OCCLUSION_LOGITS: occlusion_logits,
                        TapirTensorName.EXPECTED_DISTANCE_LOGITS: expected_distance_logits,
                    },
                    output_names=graphs.track_refiner.output_names,
                    dynamic_axes=graphs.track_refiner.dynamic_axes,
                    is_batched=False,
                )
            )
        return tuple(specifications)
