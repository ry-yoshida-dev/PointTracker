from collections.abc import Callable, Mapping
from typing import ClassVar, override

from inference_engine import (
    ModelRuntime,
    OnnxModelSource,
    Precision,
    RuntimeKind,
    RuntimeSettings,
    TorchDevicePlacement,
)
from model_downloader import DownloadedModel

from ..loader import BackendLoader
from ..offline_model import OfflineTrackingModel
from ..online_model import OnlineTrackingModel
from .checkpoint_configuration import CowTracker2CheckpointConfiguration
from .parameters import CowTracker2Parameters


class CowTracker2BackendLoader(BackendLoader[CowTracker2Parameters, CowTracker2CheckpointConfiguration]):
    """
    Loads CoWTracker2 checkpoints with the ``cowtracker2`` package, for whole videos only.

    That package also holds the tracking logic, under the noncommercial license of the authors, so tracking with an
    export needs it too. It is imported when a checkpoint or export is loaded.
    """

    PARAMETERS: type[CowTracker2Parameters] = CowTracker2Parameters
    CONFIGURATION: type[CowTracker2CheckpointConfiguration] = CowTracker2CheckpointConfiguration
    IS_ONLINE_SUPPORTED: ClassVar[bool] = False

    def __init__(self, parameters: Mapping[str, object | None], execution: RuntimeSettings) -> None:
        """
        Check the parameters and the precision.

        Parameters
        ----------
        parameters : Mapping[str, object | None]
            Fields of ``PARAMETERS``; missing ones take their defaults.
        execution : RuntimeSettings
            How the models run.

        Raises
        ------
        TypeError
            If a parameter has a value of another type.
        ValueError
            If the backend has no such parameter or takes no such value for it, or PyTorch is to run it in float16.
        """
        super().__init__(parameters, execution)
        if execution.runtime is RuntimeKind.PYTORCH and execution.precision is Precision.FLOAT16:
            raise ValueError("CoWTracker2 runs in bfloat16, as its authors run it, or in float32, not in float16.")

    def read_checkpoint(
        self, checkpoint: DownloadedModel
    ) -> tuple[CowTracker2CheckpointConfiguration, dict[str, OnnxModelSource]]:
        """
        Load a CoWTracker2 checkpoint as a clip encoder, feature decoder and track head.

        Parameters
        ----------
        checkpoint : DownloadedModel
            ``cowtracker2.safetensors`` of ``facebook/cowtracker2``, or a checkpoint like it.

        Returns
        -------
        tuple[CowTracker2CheckpointConfiguration, dict[str, OnnxModelSource]]
            Configuration and models of the checkpoint, their weights mapped to the file rather than copied.

        Raises
        ------
        ModuleNotFoundError
            If the ``cowtracker2`` extra is not installed.
        ValueError
            If the file does not hold the weights of the network.
        """
        from cowtracker2.graphs import CowTracker2Config, CowTracker2Graphs, MatrixPrecision

        from .model_runtimes import CowTracker2ModelRuntimes

        architecture: CowTracker2Config = CowTracker2Config()
        graphs: CowTracker2Graphs = CowTracker2Graphs.from_checkpoint(
            checkpoint.weights_path, MatrixPrecision.FLOAT32, architecture
        )
        model_height, model_width = architecture.input_size
        sources: dict[str, OnnxModelSource] = {
            role: OnnxModelSource(
                module=module,
                example_inputs=module.example_inputs(),
                output_names=module.output_names,
                dynamic_axes=module.dynamic_axes,
                is_batched=False,
            )
            for role, module in (
                (CowTracker2ModelRuntimes.CLIP_ENCODER, graphs.clip_encoder),
                (CowTracker2ModelRuntimes.FEATURE_DECODER, graphs.feature_decoder),
                (CowTracker2ModelRuntimes.TRACK_HEAD, graphs.track_head),
            )
        }
        return CowTracker2CheckpointConfiguration(model_height=model_height, model_width=model_width), sources

    def assemble(
        self, configuration: CowTracker2CheckpointConfiguration, runtimes: Mapping[str, ModelRuntime]
    ) -> tuple[OfflineTrackingModel, Callable[[], OnlineTrackingModel] | None]:
        """
        Build the offline model.

        Parameters
        ----------
        configuration : CowTracker2CheckpointConfiguration
            Configuration of the checkpoint.
        runtimes : Mapping[str, ModelRuntime]
            Runtime of every model, by role.

        Returns
        -------
        tuple[OfflineTrackingModel, Callable[[], OnlineTrackingModel] | None]
            The offline model, and None, since the clip encoder attends to every frame of a clip at once.

        Raises
        ------
        ModuleNotFoundError
            If the ``cowtracker2`` extra is not installed.
        """
        from cowtracker2.graphs import SupportLattice, VideoTracker, VideoTrackerSettings, WindowPlan

        from .model_runtimes import CowTracker2ModelRuntimes
        from .offline_model import CowTracker2OfflineTrackingModel

        parameters: CowTracker2Parameters = self._parameters
        settings: VideoTrackerSettings = VideoTrackerSettings(
            support_lattice=None
            if parameters.support_radius is None
            else SupportLattice(radius=parameters.support_radius, spacing=parameters.support_spacing),
            window_plan=WindowPlan(
                length=parameters.window_length,
                stride=parameters.window_stride,
                max_memory_frames=parameters.max_memory_frames,
            ),
            max_point_frames=parameters.max_point_frames,
        )
        models: CowTracker2ModelRuntimes = CowTracker2ModelRuntimes(runtimes, self._execution.batch_size)
        return CowTracker2OfflineTrackingModel(VideoTracker(models, settings), configuration), None

    @override
    def _placement(self) -> TorchDevicePlacement:
        from .device_placement import CowTracker2DevicePlacement

        return CowTracker2DevicePlacement(self._execution.device, self._execution.precision)
