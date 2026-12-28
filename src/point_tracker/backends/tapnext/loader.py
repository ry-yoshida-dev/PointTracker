from collections.abc import Callable, Mapping
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

import torch
from image_tools import ImageSize
from inference_engine import ModelRuntime, OnnxModelSource

from ..loader import BackendLoader
from ..offline_model import OfflineTrackingModel
from ..online_model import OnlineTrackingModel
from .checkpoint_configuration import TapNextCheckpointConfiguration
from .model_runtimes import TapNextModelRuntimes
from .offline_model import TapNextOfflineTrackingModel
from .online_model import TapNextOnlineTrackingModel
from .parameters import TapNextParameters

if TYPE_CHECKING:
    from tapnet.graphs.tapnext import TapNextGraphs


class TapNextBackendLoader(BackendLoader[TapNextParameters, TapNextCheckpointConfiguration]):
    """
    Loads BootsTAPNext and TAPNext++ checkpoints with ``tapnet.graphs`` of the ``tapnet`` package.

    They track online, and whole videos as the authors evaluate them.
    """

    PARAMETERS: type[TapNextParameters] = TapNextParameters
    CONFIGURATION: type[TapNextCheckpointConfiguration] = TapNextCheckpointConfiguration
    EXAMPLE_POINT_COUNT: ClassVar[int] = 2

    def read_checkpoint(self, checkpoint: Path) -> tuple[TapNextCheckpointConfiguration, dict[str, OnnxModelSource]]:
        """
        Load a TAPNext checkpoint as its step and certainty models.

        Parameters
        ----------
        checkpoint : Path
            ``bootstapnext.pth``, ``tapnextpp_ckpt.pt`` or ``tapnextpp_512.ckpt`` of ``google/tapnet``, or a
            checkpoint like them.

        Returns
        -------
        tuple[TapNextCheckpointConfiguration, dict[str, OnnxModelSource]]
            Configuration and models of the checkpoint.

        Raises
        ------
        ModuleNotFoundError
            If the ``tapnet`` extra is not installed.
        """
        from tapnet.graphs.tapnext import TapNextGraphs

        size: ImageSize = self._parameters.model_size.size or TapNextCheckpointConfiguration.DEFAULT_MODEL_SIZE
        graphs: TapNextGraphs = TapNextGraphs.from_checkpoint(checkpoint, frame_size=(size.height, size.width))
        convolution_shape: torch.Size = graphs.step.initial_state(1).video_convolution_state.shape
        coordinate_height, coordinate_width = graphs.conventions.coordinate_space_size
        configuration: TapNextCheckpointConfiguration = TapNextCheckpointConfiguration(
            model_height=size.height,
            model_width=size.width,
            coordinate_height=coordinate_height,
            coordinate_width=coordinate_width,
            patch_count=int(convolution_shape[0]),
            depth=int(convolution_shape[1]),
            convolution_history=int(convolution_shape[2]),
            lru_width=int(convolution_shape[3]),
        )
        return configuration, self._sources(graphs)

    def assemble(
        self, configuration: TapNextCheckpointConfiguration, runtimes: Mapping[str, ModelRuntime]
    ) -> tuple[OfflineTrackingModel, Callable[[], OnlineTrackingModel] | None]:
        """
        Build the offline and online models.

        Parameters
        ----------
        configuration : TapNextCheckpointConfiguration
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
            If ``parameters.model_size`` differs from the frame size of the exported models.
        """
        self._require_exported_model_size(self._parameters.model_size.size, configuration.model_size)
        models: TapNextModelRuntimes = TapNextModelRuntimes(runtimes)
        is_weighted: bool = self._parameters.is_certainty_weighted
        return (
            TapNextOfflineTrackingModel(models, configuration, is_weighted),
            partial(TapNextOnlineTrackingModel, models, configuration, is_weighted),
        )

    def _sources(self, graphs: "TapNextGraphs") -> dict[str, OnnxModelSource]:
        step_inputs: dict[str, torch.Tensor] = graphs.step.example_inputs(self.EXAMPLE_POINT_COUNT)
        with torch.no_grad():
            step_outputs: tuple[torch.Tensor, ...] = graphs.step(*step_inputs.values())
        return {
            TapNextModelRuntimes.STEP: OnnxModelSource(
                module=graphs.step,
                example_inputs=step_inputs,
                output_names=graphs.step.output_names,
                dynamic_axes=graphs.step.dynamic_axes,
                is_batched=False,
            ),
            TapNextModelRuntimes.CERTAINTY: OnnxModelSource(
                module=graphs.certainty,
                example_inputs={
                    "tracks": step_outputs[0],
                    "track_logits": step_outputs[1],
                },
                output_names=graphs.certainty.output_names,
                dynamic_axes=graphs.certainty.dynamic_axes,
                is_batched=False,
            ),
        }
