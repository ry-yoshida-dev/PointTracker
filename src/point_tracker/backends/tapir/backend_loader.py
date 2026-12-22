from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

import torch
from inference_engine import ExportManifestFile, GraphRuntime

from ...graphs import GraphSpecification, LoadedGraphs
from ...image_size import ImageSize
from ...options import TrackerBackend, TrackingParameter
from ...settings import PointTrackerSettings
from ..backend_loader import BackendLoader
from .configuration import TapirConfiguration
from .feature_levels import FeatureLevels
from .graph_runtimes import TapirGraphRuntimes
from .level_size import LevelSize
from .video_tracking_model import TapirVideoTrackingModel

if TYPE_CHECKING:
    from tapnet.graphs.tapir import TapirGraphs

    from ...tracker import PointTracker


class TapirBackendLoader(BackendLoader[TapirConfiguration]):
    """
    Loads TAPIR and BootsTAPIR checkpoints with the graphs of the ``tapnet`` package, as offline models.
    """

    BACKEND: ClassVar[TrackerBackend] = TrackerBackend.TAPIR
    SUPPORTED_PARAMETERS: ClassVar[frozenset[TrackingParameter]] = frozenset(
        {TrackingParameter.ITERATION_COUNT, TrackingParameter.MODEL_SIZE}
    )
    EXAMPLE_FRAME_COUNT: ClassVar[int] = 3

    def read_checkpoint(self, settings: PointTrackerSettings, checkpoint: Path) -> LoadedGraphs[TapirConfiguration]:
        """
        Load a TAPIR checkpoint as its encoder, query sampler, initial estimator and track refiner.

        Parameters
        ----------
        settings : PointTrackerSettings
            TAPIR settings; ``parameters.model_size`` sets the feature levels and ``parameters.iteration_count``
            the refinement iterations per level.
        checkpoint : Path
            ``bootstapir_checkpoint_v2.pt`` or ``tapir_checkpoint_panning.pt`` of ``google/tapnet``, or a checkpoint
            like them.

        Returns
        -------
        LoadedGraphs[TapirConfiguration]
            Graphs and configuration of the checkpoint.

        Raises
        ------
        ModuleNotFoundError
            If the ``tapnet`` extra is not installed.
        """
        from tapnet.graphs.tapir import TapirConfig, TapirGraphs

        size: ImageSize = settings.parameters.model_size or TapirConfiguration.DEFAULT_MODEL_SIZE
        configuration: TapirConfiguration = TapirConfiguration(
            model_height=size.height,
            model_width=size.width,
            iteration_count=settings.parameters.iteration_count or TapirConfiguration.DEFAULT_ITERATION_COUNT,
        )
        graphs: TapirGraphs = TapirGraphs.from_checkpoint(
            checkpoint,
            TapirConfig.for_video_size((size.height, size.width), iteration_count=configuration.iteration_count),
        )
        return LoadedGraphs(configuration=configuration, graphs=self._specifications(graphs, configuration))

    def read_configuration(self, file: ExportManifestFile) -> TapirConfiguration:
        """
        Read the configuration saved with an export.

        Parameters
        ----------
        file : ExportManifestFile
            The recorded configuration object.

        Returns
        -------
        TapirConfiguration
            Configuration of the exported checkpoint.
        """
        return TapirConfiguration(
            model_height=file.integer("model_height"),
            model_width=file.integer("model_width"),
            iteration_count=file.integer("iteration_count"),
        )

    def assemble(
        self, settings: PointTrackerSettings, configuration: TapirConfiguration, graphs: Mapping[str, GraphRuntime]
    ) -> "PointTracker":
        """
        Build the offline model on the graphs.

        Parameters
        ----------
        settings : PointTrackerSettings
            TAPIR settings.
        configuration : TapirConfiguration
            Configuration of the checkpoint.
        graphs : Mapping[str, GraphRuntime]
            Every graph by role.

        Returns
        -------
        PointTracker
            Tracker of the checkpoint.

        Raises
        ------
        ValueError
            If ``parameters`` ask for another model size or iteration count than the exported graphs have.
        """
        from ...tracker import PointTracker

        self._require_exported_model_size(settings, configuration.model_size)
        self._require_exported_iteration_count(settings, configuration.iteration_count)
        video_model: TapirVideoTrackingModel = TapirVideoTrackingModel(
            TapirGraphRuntimes(graphs),
            configuration.model_size,
            self.levels(configuration),
            settings.frame_batch_size,
            settings.point_batch_size,
        )
        return PointTracker(settings, video_model, None)

    @staticmethod
    def levels(configuration: TapirConfiguration) -> FeatureLevels:
        """
        Find the feature levels of a model size as the authors define them.

        Parameters
        ----------
        configuration : TapirConfiguration
            Configuration of the checkpoint.

        Returns
        -------
        FeatureLevels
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
        return FeatureLevels(
            initial=LevelSize(*tapir_configuration.initial_resolution),
            refinements=tuple(LevelSize(*resolution) for resolution in tapir_configuration.refinement_resolutions),
        )

    def _specifications(
        self, graphs: "TapirGraphs", configuration: TapirConfiguration
    ) -> tuple[GraphSpecification, ...]:
        levels: FeatureLevels = self.levels(configuration)
        query_points: torch.Tensor = torch.tensor(
            [[0.0, 10.0, 20.0], [float(self.EXAMPLE_FRAME_COUNT - 1), 100.0, 60.0]]
        )
        specifications: list[GraphSpecification] = []
        features: dict[LevelSize, tuple[torch.Tensor, torch.Tensor]] = {}
        query_features: dict[LevelSize, tuple[torch.Tensor, torch.Tensor]] = {}
        with torch.no_grad():
            for size in levels.distinct:
                frames: torch.Tensor = torch.rand(self.EXAMPLE_FRAME_COUNT, 3, size.height, size.width) * 2.0 - 1.0
                features[size] = graphs.encoder(frames)
                query_features[size] = graphs.query_sampler(*features[size], query_points)
                specifications.extend(
                    (
                        GraphSpecification(
                            role=TapirGraphRuntimes.encoder_role(size),
                            module=graphs.encoder,
                            example_inputs={"frames": frames},
                            output_names=graphs.encoder.output_names,
                            dynamic_axes=graphs.encoder.dynamic_axes,
                            is_batched=True,
                        ),
                        GraphSpecification(
                            role=TapirGraphRuntimes.sampler_role(size),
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
                    )
                )
            initial_inputs: dict[str, torch.Tensor] = {
                "low_resolution_features": features[levels.initial][0],
                "low_resolution_query_features": query_features[levels.initial][0],
                "query_points": query_points,
            }
            tracks, occlusion_logits, expected_distance_logits = graphs.initial_estimator(*initial_inputs.values())
        specifications.append(
            GraphSpecification(
                role=TapirGraphRuntimes.INITIAL_ESTIMATOR_ROLE,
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
                    role=TapirGraphRuntimes.refiner_role(size),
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
            )
        return tuple(specifications)
