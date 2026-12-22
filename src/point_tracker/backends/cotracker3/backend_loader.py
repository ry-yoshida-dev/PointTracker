from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

import torch
from inference_engine import ExportManifestFile, GraphRuntime

from ...graphs import GraphSpecification, LoadedGraphs
from ...options import TrackerBackend, TrackingParameter
from ...settings import PointTrackerSettings
from ..backend_loader import BackendLoader
from ..stream_replay import StreamReplayVideoTrackingModel
from .configuration import CoTracker3Configuration
from .graph_runtimes import CoTracker3GraphRuntimes
from .stream_tracking_model import CoTracker3StreamTrackingModel
from .video_tracking_model import CoTracker3VideoTrackingModel

if TYPE_CHECKING:
    from cotracker.graphs import CoTrackerThreeGraphs

    from ...tracker import PointTracker


class CoTracker3BackendLoader(BackendLoader[CoTracker3Configuration]):
    """
    Loads CoTracker3 checkpoints with the graphs of the ``cotracker`` package.

    The offline checkpoint becomes an offline model; the online checkpoint a streaming model that also tracks whole
    videos by replaying them.
    """

    BACKEND: ClassVar[TrackerBackend] = TrackerBackend.COTRACKER3
    SUPPORTED_PARAMETERS: ClassVar[frozenset[TrackingParameter]] = frozenset(
        {TrackingParameter.ITERATION_COUNT, TrackingParameter.SUPPORT_GRID_SIZE}
    )
    DEFAULT_ITERATION_COUNT: ClassVar[int] = 6
    OFFLINE_SUPPORT_GRID_SIZE: ClassVar[int] = 6
    ONLINE_SUPPORT_GRID_SIZE: ClassVar[int] = 0
    EXAMPLE_FRAME_COUNT: ClassVar[int] = 3
    EXAMPLE_TRACK_COUNT: ClassVar[int] = 2

    def read_checkpoint(
        self, settings: PointTrackerSettings, checkpoint: Path
    ) -> LoadedGraphs[CoTracker3Configuration]:
        """
        Load a CoTracker3 checkpoint as its encoder, track feature sampler and window refiner.

        Parameters
        ----------
        settings : PointTrackerSettings
            CoTracker3 settings; ``parameters.iteration_count`` sets the refinement iterations.
        checkpoint : Path
            ``scaled_offline.pth`` or ``scaled_online.pth`` of ``facebook/cotracker3``, or a checkpoint like them.

        Returns
        -------
        LoadedGraphs[CoTracker3Configuration]
            Graphs and configuration of the checkpoint.

        Raises
        ------
        ModuleNotFoundError
            If the ``cotracker`` extra is not installed.
        """
        from cotracker.graphs import CoTrackerThreeGraphs

        iteration_count: int = settings.parameters.iteration_count or self.DEFAULT_ITERATION_COUNT
        graphs: CoTrackerThreeGraphs = CoTrackerThreeGraphs.from_checkpoint(checkpoint, iteration_count=iteration_count)
        model_height, model_width = graphs.model_resolution
        configuration: CoTracker3Configuration = CoTracker3Configuration(
            window_frame_count=graphs.window_len,
            model_height=model_height,
            model_width=model_width,
            iteration_count=iteration_count,
        )
        return LoadedGraphs(configuration=configuration, graphs=self._specifications(graphs, configuration))

    def read_configuration(self, file: ExportManifestFile) -> CoTracker3Configuration:
        """
        Read the configuration saved with an export.

        Parameters
        ----------
        file : ExportManifestFile
            The recorded configuration object.

        Returns
        -------
        CoTracker3Configuration
            Configuration of the exported checkpoint.
        """
        return CoTracker3Configuration(
            window_frame_count=file.integer("window_frame_count"),
            model_height=file.integer("model_height"),
            model_width=file.integer("model_width"),
            iteration_count=file.integer("iteration_count"),
        )

    def assemble(
        self,
        settings: PointTrackerSettings,
        configuration: CoTracker3Configuration,
        graphs: Mapping[str, GraphRuntime],
    ) -> "PointTracker":
        """
        Build the offline model, or the streaming model and its replay, on the graphs.

        Parameters
        ----------
        settings : PointTrackerSettings
            CoTracker3 settings.
        configuration : CoTracker3Configuration
            Configuration of the checkpoint.
        graphs : Mapping[str, GraphRuntime]
            The three graphs by role.

        Returns
        -------
        PointTracker
            Tracker of the checkpoint.

        Raises
        ------
        ValueError
            If ``parameters.iteration_count`` differs from the iteration count fixed in exported graphs.
        """
        from ...tracker import PointTracker

        self._require_exported_iteration_count(settings, configuration.iteration_count)
        runtimes: CoTracker3GraphRuntimes = CoTracker3GraphRuntimes(
            encoder=graphs[CoTracker3GraphRuntimes.ENCODER_ROLE],
            sampler=graphs[CoTracker3GraphRuntimes.SAMPLER_ROLE],
            refiner=graphs[CoTracker3GraphRuntimes.REFINER_ROLE],
        )
        if not configuration.is_online:
            support_grid_size: int = self._support_grid_size(settings, self.OFFLINE_SUPPORT_GRID_SIZE)
            video_model: CoTracker3VideoTrackingModel = CoTracker3VideoTrackingModel(
                runtimes, configuration, support_grid_size, settings.frame_batch_size
            )
            return PointTracker(settings, video_model, None)
        stream_model: CoTracker3StreamTrackingModel = CoTracker3StreamTrackingModel(
            runtimes, configuration, self._support_grid_size(settings, self.ONLINE_SUPPORT_GRID_SIZE)
        )
        return PointTracker(settings, StreamReplayVideoTrackingModel(stream_model), stream_model)

    @staticmethod
    def _support_grid_size(settings: PointTrackerSettings, default: int) -> int:
        return default if settings.parameters.support_grid_size is None else settings.parameters.support_grid_size

    def _specifications(
        self, graphs: "CoTrackerThreeGraphs", configuration: CoTracker3Configuration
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
                role=CoTracker3GraphRuntimes.ENCODER_ROLE,
                module=graphs.encoder,
                example_inputs={"frames": torch.rand(frames, 3, height, width) * 255.0},
                output_names=graphs.encoder.output_names,
                dynamic_axes=graphs.encoder.dynamic_axes,
                is_batched=True,
            ),
            GraphSpecification(
                role=CoTracker3GraphRuntimes.SAMPLER_ROLE,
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
            GraphSpecification(
                role=CoTracker3GraphRuntimes.REFINER_ROLE,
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
        )
