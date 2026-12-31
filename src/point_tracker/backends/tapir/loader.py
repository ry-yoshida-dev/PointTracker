from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, ClassVar

import torch
from image_tools import ImageSize
from inference_engine import ModelRuntime, OnnxModelSource
from model_downloader import DownloadedModel

from ..loader import BackendLoader
from ..offline_model import OfflineTrackingModel
from ..online_model import OnlineTrackingModel
from ..tapir_parameters import TapirParameters
from .checkpoint_configuration import TapirCheckpointConfiguration
from .feature_levels import TapirFeatureLevels
from .model_runtimes import TapirModelRuntimes
from .offline_model import TapirOfflineTrackingModel

if TYPE_CHECKING:
    from tapnet.graphs.tapir import TapirGraphs


class TapirBackendLoader(BackendLoader[TapirParameters, TapirCheckpointConfiguration]):
    """
    Loads TAPIR and BootsTAPIR checkpoints with ``tapnet.graphs`` of the ``tapnet`` package, as offline models.
    """

    PARAMETERS: type[TapirParameters] = TapirParameters
    CONFIGURATION: type[TapirCheckpointConfiguration] = TapirCheckpointConfiguration
    IS_ONLINE_SUPPORTED: ClassVar[bool] = False
    EXAMPLE_FRAME_COUNT: ClassVar[int] = 3

    def read_checkpoint(
        self, checkpoint: DownloadedModel
    ) -> tuple[TapirCheckpointConfiguration, dict[str, OnnxModelSource]]:
        """
        Load a TAPIR checkpoint as its encoder, query sampler, initial estimator and track refiner.

        Parameters
        ----------
        checkpoint : DownloadedModel
            ``bootstapir_checkpoint_v2.pt`` or ``tapir_checkpoint_panning.pt`` of ``google/tapnet``, or a checkpoint
            like them.

        Returns
        -------
        tuple[TapirCheckpointConfiguration, dict[str, OnnxModelSource]]
            Configuration and models of the checkpoint.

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
            checkpoint.weights_path,
            TapirConfig.for_video_size((size.height, size.width), iteration_count=configuration.iteration_count),
        )
        return configuration, self._sources(graphs, configuration)

    def assemble(
        self, configuration: TapirCheckpointConfiguration, runtimes: Mapping[str, ModelRuntime]
    ) -> tuple[OfflineTrackingModel, Callable[[], OnlineTrackingModel] | None]:
        """
        Build the offline model.

        Parameters
        ----------
        configuration : TapirCheckpointConfiguration
            Configuration of the checkpoint.
        runtimes : Mapping[str, ModelRuntime]
            Runtime of every model, by role.

        Returns
        -------
        tuple[OfflineTrackingModel, Callable[[], OnlineTrackingModel] | None]
            The offline model alone.

        Raises
        ------
        ValueError
            If ``parameters`` ask for another model size or iteration count than the exported models have.
        """
        self._require_exported_model_size(self._parameters.model_size.size, configuration.model_size)
        self._require_exported_iteration_count(self._parameters.iteration_count, configuration.iteration_count)
        offline_model: TapirOfflineTrackingModel = TapirOfflineTrackingModel(
            TapirModelRuntimes(runtimes),
            configuration.model_size,
            self.levels(configuration),
            self._execution.batch_size,
            self._parameters.point_batch_size,
        )
        return offline_model, None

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

    def _sources(
        self, graphs: "TapirGraphs", configuration: TapirCheckpointConfiguration
    ) -> dict[str, OnnxModelSource]:
        levels: TapirFeatureLevels = self.levels(configuration)
        query_points: torch.Tensor = torch.tensor(
            [[0.0, 10.0, 20.0], [float(self.EXAMPLE_FRAME_COUNT - 1), 100.0, 60.0]]
        )
        sources: dict[str, OnnxModelSource] = {}
        features: dict[ImageSize, tuple[torch.Tensor, torch.Tensor]] = {}
        query_features: dict[ImageSize, tuple[torch.Tensor, torch.Tensor]] = {}
        with torch.no_grad():
            for size in levels.distinct:
                frames: torch.Tensor = torch.rand(self.EXAMPLE_FRAME_COUNT, 3, size.height, size.width) * 2.0 - 1.0
                features[size] = graphs.encoder(frames)
                query_features[size] = graphs.query_sampler(*features[size], query_points)
                sources |= {
                    TapirModelRuntimes.get_role(TapirModelRuntimes.ENCODER, size): OnnxModelSource(
                        module=graphs.encoder,
                        example_inputs={"frames": frames},
                        output_names=graphs.encoder.output_names,
                        dynamic_axes=graphs.encoder.dynamic_axes,
                        is_batched=True,
                    ),
                    TapirModelRuntimes.get_role(TapirModelRuntimes.QUERY_SAMPLER, size): OnnxModelSource(
                        module=graphs.query_sampler,
                        example_inputs={
                            "low_resolution_features": features[size][0],
                            "high_resolution_features": features[size][1],
                            "query_points": query_points,
                        },
                        output_names=graphs.query_sampler.output_names,
                        dynamic_axes=graphs.query_sampler.dynamic_axes,
                        is_batched=False,
                    ),
                }
            initial_inputs: dict[str, torch.Tensor] = {
                "low_resolution_features": features[levels.initial][0],
                "low_resolution_query_features": query_features[levels.initial][0],
                "query_points": query_points,
            }
            tracks, occlusion_logits, expected_distance_logits = graphs.initial_estimator(*initial_inputs.values())
        sources[TapirModelRuntimes.INITIAL_ESTIMATOR] = OnnxModelSource(
            module=graphs.initial_estimator,
            example_inputs=initial_inputs,
            output_names=graphs.initial_estimator.output_names,
            dynamic_axes=graphs.initial_estimator.dynamic_axes,
            is_batched=False,
        )
        for size in dict.fromkeys(levels.refinements):
            sources[TapirModelRuntimes.get_role(TapirModelRuntimes.TRACK_REFINER, size)] = OnnxModelSource(
                module=graphs.track_refiner,
                example_inputs={
                    "low_resolution_features": features[size][0],
                    "high_resolution_features": features[size][1],
                    "low_resolution_query_features": query_features[size][0],
                    "high_resolution_query_features": query_features[size][1],
                    "tracks": tracks,
                    "occlusion_logits": occlusion_logits,
                    "expected_distance_logits": expected_distance_logits,
                },
                output_names=graphs.track_refiner.output_names,
                dynamic_axes=graphs.track_refiner.dynamic_axes,
                is_batched=False,
            )
        return sources
