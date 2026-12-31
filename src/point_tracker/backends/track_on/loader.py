from collections.abc import Callable, Mapping
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

from inference_engine import ModelRuntime, OnnxModelSource
from model_downloader import DownloadedModel

from ..loader import BackendLoader
from ..offline_model import OfflineTrackingModel
from ..online_model import OnlineTrackingModel
from ..online_replay import OnlineReplayTrackingModel
from .checkpoint_configuration import TrackOnCheckpointConfiguration
from .model_runtimes import TrackOnModelRuntimes
from .online_model import TrackOnOnlineTrackingModel
from .parameters import TrackOnParameters
from .support_grid import TrackOnSupportGrid

if TYPE_CHECKING:
    from track_on import TrackOnModels


class TrackOnBackendLoader(BackendLoader[TrackOnParameters, TrackOnCheckpointConfiguration]):
    """
    Loads Track-On checkpoints and their DINOv3 backbone with the ``track_on`` package.

    They track online, and whole videos by replaying them from their first frame, as the authors' predictor does.
    """

    PARAMETERS: type[TrackOnParameters] = TrackOnParameters
    CONFIGURATION: type[TrackOnCheckpointConfiguration] = TrackOnCheckpointConfiguration
    EXAMPLE_POINT_COUNT: ClassVar[int] = 2

    def read_checkpoint(
        self, checkpoint: DownloadedModel
    ) -> tuple[TrackOnCheckpointConfiguration, dict[str, OnnxModelSource]]:
        """
        Load a Track-On checkpoint and its backbone as a frame encoder, query sampler and step.

        Parameters
        ----------
        checkpoint : DownloadedModel
            ``track_on_r.pt`` of ``gorkaydemir/track_on_r``, or a checkpoint like it, with the DINOv3 backbone as its
            companion unless ``parameters.backbone_file`` names one.

        Returns
        -------
        tuple[TrackOnCheckpointConfiguration, dict[str, OnnxModelSource]]
            Configuration and models of the checkpoint.

        Raises
        ------
        ModuleNotFoundError
            If the ``track_on`` extra is not installed.
        ValueError
            If the checkpoint comes without a backbone and ``parameters.backbone_file`` names none, or a file does not
            hold the weights of the network.
        FileNotFoundError
            If ``parameters.backbone_file`` does not exist.
        """
        backbone: Path = self._backbone_file(checkpoint)
        from track_on import TrackOnConfig, TrackOnModels

        architecture: TrackOnConfig = TrackOnConfig(
            memory_size=self._parameters.memory_size or TrackOnCheckpointConfiguration.DEFAULT_MEMORY_SIZE
        )
        models: TrackOnModels = TrackOnModels.from_checkpoint(checkpoint.weights_path, backbone, architecture)
        model_height, model_width = architecture.input_size
        configuration: TrackOnCheckpointConfiguration = TrackOnCheckpointConfiguration(
            model_height=model_height, model_width=model_width, memory_size=architecture.memory_size
        )
        return configuration, self._sources(models)

    def assemble(
        self, configuration: TrackOnCheckpointConfiguration, runtimes: Mapping[str, ModelRuntime]
    ) -> tuple[OfflineTrackingModel, Callable[[], OnlineTrackingModel] | None]:
        """
        Build the online model and the replay of it over videos.

        Parameters
        ----------
        configuration : TrackOnCheckpointConfiguration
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
            If ``parameters.memory_size`` differs from the memory size fixed in exported models.
        """
        requested: int | None = self._parameters.memory_size
        if requested is not None and requested != configuration.memory_size:
            raise ValueError(
                f"the models remember {configuration.memory_size} frames; export them again for {requested}."
            )
        open_online_model: Callable[[], OnlineTrackingModel] = partial(
            TrackOnOnlineTrackingModel,
            TrackOnModelRuntimes(runtimes),
            configuration,
            TrackOnSupportGrid(self._parameters.support_grid_size),
        )
        return (
            OnlineReplayTrackingModel(
                open_online_model, TrackOnOnlineTrackingModel.VISIBILITY_THRESHOLD, is_replayed_from_first_frame=True
            ),
            open_online_model,
        )

    def _backbone_file(self, checkpoint: DownloadedModel) -> Path:
        if self._parameters.backbone_file is not None:
            backbone: Path = Path(self._parameters.backbone_file).expanduser()
            if not backbone.is_file():
                raise FileNotFoundError(f"parameters.backbone_file is no file. got {backbone}")
            return backbone
        if not checkpoint.additional_file_paths:
            raise ValueError(
                f"{checkpoint.weights_path.name} comes without its DINOv3 backbone. Set parameters.backbone_file to a "
                + "local model.safetensors of facebook/dinov3-vits16plus-pretrain-lvd1689m, or name weights of the catalog, "
                + "which bring it."
            )
        return checkpoint.additional_file_paths[0]

    def _sources(self, models: "TrackOnModels") -> dict[str, OnnxModelSource]:
        return {
            TrackOnModelRuntimes.FRAME_ENCODER: OnnxModelSource(
                module=models.frame_encoder,
                example_inputs=models.frame_encoder.example_inputs(),
                output_names=models.frame_encoder.output_names,
                dynamic_axes=models.frame_encoder.dynamic_axes,
                is_batched=False,
            ),
            TrackOnModelRuntimes.QUERY_SAMPLER: OnnxModelSource(
                module=models.query_sampler,
                example_inputs=models.query_sampler.example_inputs(self.EXAMPLE_POINT_COUNT),
                output_names=models.query_sampler.output_names,
                dynamic_axes=models.query_sampler.dynamic_axes,
                is_batched=False,
            ),
            TrackOnModelRuntimes.STEP: OnnxModelSource(
                module=models.step,
                example_inputs=models.step.example_inputs(self.EXAMPLE_POINT_COUNT),
                output_names=models.step.output_names,
                dynamic_axes=models.step.dynamic_axes,
                is_batched=False,
            ),
        }
