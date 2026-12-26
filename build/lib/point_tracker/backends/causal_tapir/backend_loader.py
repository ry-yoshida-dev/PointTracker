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
from ..stream_replay import StreamReplayVideoTrackingModel
from ..tapir.configuration import TapirConfiguration
from .configuration import CausalTapirConfiguration
from .graph_runtimes import CausalTapirGraphRuntimes
from .stream_tracking_model import CausalTapirStreamTrackingModel

if TYPE_CHECKING:
    from tapnet.graphs.tapir import CausalTapirGraphs

    from ...tracker import PointTracker


class CausalTapirBackendLoader(BackendLoader[CausalTapirConfiguration]):
    """
    Loads the causal BootsTAPIR checkpoint with the graphs of the ``tapnet`` package.

    It becomes a streaming model that also tracks whole videos by replaying them.
    """

    BACKEND: ClassVar[TrackerBackend] = TrackerBackend.CAUSAL_TAPIR
    SUPPORTED_PARAMETERS: ClassVar[frozenset[TrackingParameter]] = frozenset(
        {TrackingParameter.ITERATION_COUNT, TrackingParameter.MODEL_SIZE}
    )
    EXAMPLE_FRAME_COUNT: ClassVar[int] = 2
    EXAMPLE_POINT_COUNT: ClassVar[int] = 2

    def read_checkpoint(
        self, settings: PointTrackerSettings, checkpoint: Path
    ) -> LoadedGraphs[CausalTapirConfiguration]:
        """
        Load the causal checkpoint as its query encoder and step.

        Parameters
        ----------
        settings : PointTrackerSettings
            Causal TAPIR settings; ``parameters.model_size`` sets the feature levels and
            ``parameters.iteration_count`` the refinement iterations per level.
        checkpoint : Path
            ``causal_bootstapir_checkpoint.pt`` of ``google/tapnet``, or a checkpoint like it.

        Returns
        -------
        LoadedGraphs[CausalTapirConfiguration]
            Graphs and configuration of the checkpoint.

        Raises
        ------
        ModuleNotFoundError
            If the ``tapnet`` extra is not installed.
        """
        from tapnet.graphs.tapir import CausalTapirGraphs, TapirConfig

        size: ImageSize = settings.parameters.model_size or TapirConfiguration.DEFAULT_MODEL_SIZE
        iteration_count: int = settings.parameters.iteration_count or TapirConfiguration.DEFAULT_ITERATION_COUNT
        graphs: CausalTapirGraphs = CausalTapirGraphs.from_checkpoint(
            checkpoint, TapirConfig.for_video_size((size.height, size.width), iteration_count=iteration_count)
        )
        history_shape: torch.Size = graphs.initial_state(1).input_history.shape
        configuration: CausalTapirConfiguration = CausalTapirConfiguration(
            model_height=size.height,
            model_width=size.width,
            iteration_count=iteration_count,
            refinement_step_count=int(history_shape[1]),
            block_count=int(history_shape[2]),
            hidden_dimension=int(history_shape[4]),
        )
        return LoadedGraphs(configuration=configuration, graphs=self._specifications(graphs, size))

    def read_configuration(self, file: ExportManifestFile) -> CausalTapirConfiguration:
        """
        Read the configuration saved with an export.

        Parameters
        ----------
        file : ExportManifestFile
            The recorded configuration object.

        Returns
        -------
        CausalTapirConfiguration
            Configuration of the exported checkpoint.
        """
        return CausalTapirConfiguration(
            model_height=file.integer("model_height"),
            model_width=file.integer("model_width"),
            iteration_count=file.integer("iteration_count"),
            refinement_step_count=file.integer("refinement_step_count"),
            block_count=file.integer("block_count"),
            hidden_dimension=file.integer("hidden_dimension"),
        )

    def assemble(
        self,
        settings: PointTrackerSettings,
        configuration: CausalTapirConfiguration,
        graphs: Mapping[str, GraphRuntime],
    ) -> "PointTracker":
        """
        Build the streaming model and its replay on the graphs.

        Parameters
        ----------
        settings : PointTrackerSettings
            Causal TAPIR settings.
        configuration : CausalTapirConfiguration
            Configuration of the checkpoint.
        graphs : Mapping[str, GraphRuntime]
            The two graphs by role.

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
        stream_model: CausalTapirStreamTrackingModel = CausalTapirStreamTrackingModel(
            CausalTapirGraphRuntimes(
                query_encoder=graphs[CausalTapirGraphRuntimes.QUERY_ENCODER_ROLE],
                step=graphs[CausalTapirGraphRuntimes.STEP_ROLE],
            ),
            configuration,
            settings.point_batch_size,
        )
        return PointTracker(settings, StreamReplayVideoTrackingModel(stream_model), stream_model)

    def _specifications(self, graphs: "CausalTapirGraphs", size: ImageSize) -> tuple[GraphSpecification, ...]:
        frames: torch.Tensor = torch.rand(self.EXAMPLE_FRAME_COUNT, 3, size.height, size.width) * 2.0 - 1.0
        query_points: torch.Tensor = torch.tensor([[0.0, 10.0, 20.0], [1.0, 100.0, 60.0]])
        with torch.no_grad():
            low_resolution_query_features, high_resolution_query_features = graphs.query_encoder(frames, query_points)
        return (
            GraphSpecification(
                role=CausalTapirGraphRuntimes.QUERY_ENCODER_ROLE,
                module=graphs.query_encoder,
                example_inputs={"frames": frames, "query_points": query_points},
                output_names=graphs.query_encoder.output_names,
                dynamic_axes=graphs.query_encoder.dynamic_axes,
                is_batched=False,
            ),
            GraphSpecification(
                role=CausalTapirGraphRuntimes.STEP_ROLE,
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
        )
