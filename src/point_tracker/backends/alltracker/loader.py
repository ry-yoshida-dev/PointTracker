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
from .checkpoint_configuration import AllTrackerCheckpointConfiguration
from .graph_role import AllTrackerGraphRole
from .graph_runtimes import AllTrackerGraphRuntimes
from .parameters import AllTrackerParameters
from .stream_model import AllTrackerStreamTrackingModel
from .tensor_name import AllTrackerTensorName
from .video_model import AllTrackerVideoTrackingModel

if TYPE_CHECKING:
    from alltracker.graphs import AllTrackerGraphs


class AllTrackerBackendLoader(BackendLoader[AllTrackerParameters, AllTrackerCheckpointConfiguration]):
    """
    Loads AllTracker checkpoints with the graphs of the ``alltracker`` package.

    They become an offline model and a streaming model. The graphs are exported with dynamic frame sizes, so one
    export serves every ``model_size``.
    """

    CONFIGURATION: type[AllTrackerCheckpointConfiguration] = AllTrackerCheckpointConfiguration
    EXAMPLE_FRAME_COUNT: ClassVar[int] = 2
    EXAMPLE_PADDED_HEIGHT: ClassVar[int] = 128
    EXAMPLE_PADDED_WIDTH: ClassVar[int] = 192

    def read_checkpoint(self, checkpoint: Path) -> LoadedGraphs[AllTrackerCheckpointConfiguration]:
        """
        Load an AllTracker checkpoint as its frame encoder and window refiner.

        Parameters
        ----------
        checkpoint : Path
            ``alltracker.pth``, ``alltracker_kub.pth``, ``alltracker_tiny.pth`` or ``alltracker_tiny_kub.pth`` of
            ``aharley/alltracker``, or a checkpoint like them.

        Returns
        -------
        LoadedGraphs[AllTrackerCheckpointConfiguration]
            Graphs and configuration of the checkpoint.

        Raises
        ------
        ModuleNotFoundError
            If the ``alltracker`` extra is not installed.
        """
        from alltracker.graphs import AllTrackerGraphs

        graphs: AllTrackerGraphs = AllTrackerGraphs.from_checkpoint(
            checkpoint,
            iteration_count=self._parameters.iteration_count
            or AllTrackerCheckpointConfiguration.DEFAULT_ITERATION_COUNT,
        )
        configuration: AllTrackerCheckpointConfiguration = AllTrackerCheckpointConfiguration(
            window_frame_count=graphs.window_len,
            window_step=graphs.window_step,
            iteration_count=graphs.iteration_count,
        )
        return LoadedGraphs(configuration=configuration, graphs=self._specifications(graphs))

    def assemble(
        self,
        configuration: AllTrackerCheckpointConfiguration,
        graphs: Mapping[str, GraphRuntime],
    ) -> tuple[VideoTrackingModel, StreamTrackingModel | None]:
        """
        Build the offline and streaming models on the graphs.

        Parameters
        ----------
        configuration : AllTrackerCheckpointConfiguration
            Configuration of the checkpoint.
        graphs : Mapping[str, GraphRuntime]
            The two graphs by role.

        Returns
        -------
        tuple[VideoTrackingModel, StreamTrackingModel | None]
            The offline and the streaming model.

        Raises
        ------
        ValueError
            If ``parameters.iteration_count`` differs from the iteration count fixed in exported graphs.
        """
        self._require_exported_iteration_count(self._parameters.iteration_count, configuration.iteration_count)
        runtimes: AllTrackerGraphRuntimes = AllTrackerGraphRuntimes(
            encoder=graphs[AllTrackerGraphRole.ENCODER], refiner=graphs[AllTrackerGraphRole.WINDOW_REFINER]
        )
        model_size: ImageSize | None = self._parameters.model_size.size
        return (
            AllTrackerVideoTrackingModel(runtimes, configuration, model_size, self._parameters.frame_batch_size),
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
                role=AllTrackerGraphRole.ENCODER,
                module=graphs.encoder,
                example_inputs={AllTrackerTensorName.FRAMES: frames},
                output_names=graphs.encoder.output_names,
                dynamic_axes={AllTrackerTensorName.FRAMES: {0: "frame_count", 2: "padded_height", 3: "padded_width"}},
                is_batched=True,
            ),
            GraphSpecification(
                role=AllTrackerGraphRole.WINDOW_REFINER,
                module=graphs.window_refiner,
                example_inputs={
                    AllTrackerTensorName.ANCHOR_FEATURE_MAP: feature_maps[0],
                    AllTrackerTensorName.WINDOW_FEATURE_MAPS: window_feature_maps,
                    AllTrackerTensorName.COARSE_FLOWS: torch.zeros(coarse_shape),
                    AllTrackerTensorName.COARSE_LOGITS: torch.zeros(coarse_shape),
                },
                output_names=graphs.window_refiner.output_names,
                dynamic_axes={
                    AllTrackerTensorName.ANCHOR_FEATURE_MAP: {1: "feature_height", 2: "feature_width"},
                    AllTrackerTensorName.WINDOW_FEATURE_MAPS: feature_axes,
                    AllTrackerTensorName.COARSE_FLOWS: feature_axes,
                    AllTrackerTensorName.COARSE_LOGITS: feature_axes,
                },
                is_batched=False,
            ),
        )
