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
from .configuration import AllTrackerConfiguration
from .graph_runtimes import AllTrackerGraphRuntimes
from .stream_tracking_model import AllTrackerStreamTrackingModel
from .video_tracking_model import AllTrackerVideoTrackingModel

if TYPE_CHECKING:
    from alltracker.graphs import AllTrackerGraphs

    from ...tracker import PointTracker


class AllTrackerBackendLoader(BackendLoader[AllTrackerConfiguration]):
    """
    Loads AllTracker checkpoints with the graphs of the ``alltracker`` package.

    They become an offline model and a streaming model. The graphs are exported with dynamic frame sizes, so one
    export serves every ``model_size``.
    """

    BACKEND: ClassVar[TrackerBackend] = TrackerBackend.ALLTRACKER
    SUPPORTED_PARAMETERS: ClassVar[frozenset[TrackingParameter]] = frozenset(
        {TrackingParameter.ITERATION_COUNT, TrackingParameter.MODEL_SIZE}
    )
    EXAMPLE_FRAME_COUNT: ClassVar[int] = 2
    EXAMPLE_PADDED_HEIGHT: ClassVar[int] = 128
    EXAMPLE_PADDED_WIDTH: ClassVar[int] = 192

    def read_checkpoint(
        self, settings: PointTrackerSettings, checkpoint: Path
    ) -> LoadedGraphs[AllTrackerConfiguration]:
        """
        Load an AllTracker checkpoint as its frame encoder and window refiner.

        Parameters
        ----------
        settings : PointTrackerSettings
            AllTracker settings; ``parameters.iteration_count`` sets the refinement iterations.
        checkpoint : Path
            ``alltracker.pth``, ``alltracker_kub.pth``, ``alltracker_tiny.pth`` or ``alltracker_tiny_kub.pth`` of
            ``aharley/alltracker``, or a checkpoint like them.

        Returns
        -------
        LoadedGraphs[AllTrackerConfiguration]
            Graphs and configuration of the checkpoint.

        Raises
        ------
        ModuleNotFoundError
            If the ``alltracker`` extra is not installed.
        """
        from alltracker.graphs import AllTrackerGraphs

        graphs: AllTrackerGraphs = AllTrackerGraphs.from_checkpoint(
            checkpoint,
            iteration_count=settings.parameters.iteration_count or AllTrackerConfiguration.DEFAULT_ITERATION_COUNT,
        )
        configuration: AllTrackerConfiguration = AllTrackerConfiguration(
            window_frame_count=graphs.window_len,
            window_step=graphs.window_step,
            iteration_count=graphs.iteration_count,
        )
        return LoadedGraphs(configuration=configuration, graphs=self._specifications(graphs))

    def read_configuration(self, file: ExportManifestFile) -> AllTrackerConfiguration:
        """
        Read the configuration saved with an export.

        Parameters
        ----------
        file : ExportManifestFile
            The recorded configuration object.

        Returns
        -------
        AllTrackerConfiguration
            Configuration of the exported checkpoint.
        """
        return AllTrackerConfiguration(
            window_frame_count=file.integer("window_frame_count"),
            window_step=file.integer("window_step"),
            iteration_count=file.integer("iteration_count"),
        )

    def assemble(
        self,
        settings: PointTrackerSettings,
        configuration: AllTrackerConfiguration,
        graphs: Mapping[str, GraphRuntime],
    ) -> "PointTracker":
        """
        Build the offline and streaming models on the graphs.

        Parameters
        ----------
        settings : PointTrackerSettings
            AllTracker settings; ``parameters.model_size`` sets the size frames are resized to.
        configuration : AllTrackerConfiguration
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
            If ``parameters.iteration_count`` differs from the iteration count fixed in exported graphs.
        """
        from ...tracker import PointTracker

        self._require_exported_iteration_count(settings, configuration.iteration_count)
        runtimes: AllTrackerGraphRuntimes = AllTrackerGraphRuntimes(
            encoder=graphs[AllTrackerGraphRuntimes.ENCODER_ROLE], refiner=graphs[AllTrackerGraphRuntimes.REFINER_ROLE]
        )
        model_size: ImageSize | None = settings.parameters.model_size
        return PointTracker(
            settings,
            AllTrackerVideoTrackingModel(runtimes, configuration, model_size, settings.frame_batch_size),
            AllTrackerStreamTrackingModel(runtimes, configuration, model_size),
        )

    def _specifications(self, graphs: "AllTrackerGraphs") -> tuple[GraphSpecification, ...]:
        frames: torch.Tensor = (
            torch.rand(self.EXAMPLE_FRAME_COUNT, 3, self.EXAMPLE_PADDED_HEIGHT, self.EXAMPLE_PADDED_WIDTH) * 255.0
        )
        with torch.no_grad():
            feature_maps: torch.Tensor = graphs.encoder(frames)
        window: int = graphs.window_len
        window_feature_maps: torch.Tensor = feature_maps[torch.arange(window) % self.EXAMPLE_FRAME_COUNT]
        coarse_shape: tuple[int, ...] = (window, 2, *feature_maps.shape[2:])
        feature_axes: dict[int, str] = {2: "feature_height", 3: "feature_width"}
        return (
            GraphSpecification(
                role=AllTrackerGraphRuntimes.ENCODER_ROLE,
                module=graphs.encoder,
                example_inputs={"frames": frames},
                output_names=graphs.encoder.output_names,
                dynamic_axes={"frames": {0: "frame_count", 2: "padded_height", 3: "padded_width"}},
                is_batched=True,
            ),
            GraphSpecification(
                role=AllTrackerGraphRuntimes.REFINER_ROLE,
                module=graphs.window_refiner,
                example_inputs={
                    "anchor_feature_map": feature_maps[0],
                    "window_feature_maps": window_feature_maps,
                    "coarse_flows": torch.zeros(coarse_shape),
                    "coarse_logits": torch.zeros(coarse_shape),
                },
                output_names=graphs.window_refiner.output_names,
                dynamic_axes={
                    "anchor_feature_map": {1: "feature_height", 2: "feature_width"},
                    "window_feature_maps": feature_axes,
                    "coarse_flows": feature_axes,
                    "coarse_logits": feature_axes,
                },
                is_batched=False,
            ),
        )
