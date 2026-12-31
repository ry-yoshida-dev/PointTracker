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
from .checkpoint_configuration import AllTrackerCheckpointConfiguration
from .model_runtimes import AllTrackerModelRuntimes
from .offline_model import AllTrackerOfflineTrackingModel
from .online_model import AllTrackerOnlineTrackingModel
from .parameters import AllTrackerParameters

if TYPE_CHECKING:
    from alltracker.graphs import AllTrackerGraphs


class AllTrackerBackendLoader(BackendLoader[AllTrackerParameters, AllTrackerCheckpointConfiguration]):
    """
    Loads AllTracker checkpoints with ``alltracker.graphs`` of the ``alltracker`` package.

    They track offline and online. The models are exported with dynamic frame sizes, so one
    export serves every ``model_size``.
    """

    PARAMETERS: type[AllTrackerParameters] = AllTrackerParameters
    CONFIGURATION: type[AllTrackerCheckpointConfiguration] = AllTrackerCheckpointConfiguration
    EXAMPLE_FRAME_COUNT: ClassVar[int] = 2
    EXAMPLE_PADDED_HEIGHT: ClassVar[int] = 128
    EXAMPLE_PADDED_WIDTH: ClassVar[int] = 192

    def read_checkpoint(
        self, checkpoint: DownloadedModel
    ) -> tuple[AllTrackerCheckpointConfiguration, dict[str, OnnxModelSource]]:
        """
        Load an AllTracker checkpoint as its frame encoder and window refiner.

        Parameters
        ----------
        checkpoint : DownloadedModel
            ``alltracker.pth``, ``alltracker_kub.pth``, ``alltracker_tiny.pth`` or ``alltracker_tiny_kub.pth`` of
            ``aharley/alltracker``, or a checkpoint like them.

        Returns
        -------
        tuple[AllTrackerCheckpointConfiguration, dict[str, OnnxModelSource]]
            Configuration and models of the checkpoint.

        Raises
        ------
        ModuleNotFoundError
            If the ``alltracker`` extra is not installed.
        """
        from alltracker.graphs import AllTrackerGraphs

        graphs: AllTrackerGraphs = AllTrackerGraphs.from_checkpoint(
            checkpoint.weights_path,
            iteration_count=self._parameters.iteration_count
            or AllTrackerCheckpointConfiguration.DEFAULT_ITERATION_COUNT,
        )
        configuration: AllTrackerCheckpointConfiguration = AllTrackerCheckpointConfiguration(
            window_frame_count=graphs.window_len,
            window_step=graphs.window_step,
            iteration_count=graphs.iteration_count,
        )
        return configuration, self._sources(graphs)

    def assemble(
        self,
        configuration: AllTrackerCheckpointConfiguration,
        runtimes: Mapping[str, ModelRuntime],
    ) -> tuple[OfflineTrackingModel, Callable[[], OnlineTrackingModel] | None]:
        """
        Build the offline and online models.

        Parameters
        ----------
        configuration : AllTrackerCheckpointConfiguration
            Configuration of the checkpoint.
        runtimes : Mapping[str, ModelRuntime]
            Runtime of every model, by role.

        Returns
        -------
        tuple[OfflineTrackingModel, Callable[[], OnlineTrackingModel] | None]
            The offline model and what opens an online one.

        Raises
        ------
        ValueError
            If ``parameters.iteration_count`` differs from the iteration count fixed in exported models.
        """
        self._require_exported_iteration_count(self._parameters.iteration_count, configuration.iteration_count)
        models: AllTrackerModelRuntimes = AllTrackerModelRuntimes(runtimes)
        model_size: ImageSize | None = self._parameters.model_size.size
        return (
            AllTrackerOfflineTrackingModel(models, configuration, model_size, self._execution.batch_size),
            partial(AllTrackerOnlineTrackingModel, models, configuration, model_size),
        )

    def _sources(self, graphs: "AllTrackerGraphs") -> dict[str, OnnxModelSource]:
        frames: torch.Tensor = (
            torch.rand(self.EXAMPLE_FRAME_COUNT, 3, self.EXAMPLE_PADDED_HEIGHT, self.EXAMPLE_PADDED_WIDTH) * 255.0
        )
        with torch.no_grad():
            feature_maps: torch.Tensor = graphs.encoder(frames)
        window: int = graphs.window_len
        window_feature_maps: torch.Tensor = feature_maps[torch.arange(window) % self.EXAMPLE_FRAME_COUNT]
        coarse_shape: tuple[int, ...] = (window, 2, *feature_maps.shape[2:])
        feature_axes: dict[int, str] = {2: "feature_height", 3: "feature_width"}
        return {
            AllTrackerModelRuntimes.ENCODER: OnnxModelSource(
                module=graphs.encoder,
                example_inputs={"frames": frames},
                output_names=graphs.encoder.output_names,
                dynamic_axes={"frames": {0: "frame_count", 2: "padded_height", 3: "padded_width"}},
                is_batched=True,
            ),
            AllTrackerModelRuntimes.WINDOW_REFINER: OnnxModelSource(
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
        }
