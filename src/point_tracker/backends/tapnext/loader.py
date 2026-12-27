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
from .checkpoint_configuration import TapNextCheckpointConfiguration
from .graph_role import TapNextGraphRole
from .graph_runtimes import TapNextGraphRuntimes
from .parameters import TapNextParameters
from .stream_model import TapNextStreamTrackingModel
from .tensor_name import TapNextTensorName
from .video_model import TapNextVideoTrackingModel

if TYPE_CHECKING:
    from tapnet.graphs.tapnext import TapNextGraphs


class TapNextBackendLoader(BackendLoader[TapNextParameters, TapNextCheckpointConfiguration]):
    """
    Loads BootsTAPNext and TAPNext++ checkpoints with the graphs of the ``tapnet`` package.

    They become a streaming model and an offline model running the authors' evaluation.
    """

    CONFIGURATION: type[TapNextCheckpointConfiguration] = TapNextCheckpointConfiguration
    EXAMPLE_POINT_COUNT: ClassVar[int] = 2

    def read_checkpoint(self, checkpoint: Path) -> LoadedGraphs[TapNextCheckpointConfiguration]:
        """
        Load a TAPNext checkpoint as its step and certainty graphs.

        Parameters
        ----------
        checkpoint : Path
            ``bootstapnext.pth``, ``tapnextpp_ckpt.pt`` or ``tapnextpp_512.ckpt`` of ``google/tapnet``, or a
            checkpoint like them.

        Returns
        -------
        LoadedGraphs[TapNextCheckpointConfiguration]
            Graphs and configuration of the checkpoint.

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
        return LoadedGraphs(configuration=configuration, graphs=self._specifications(graphs))

    def assemble(
        self, configuration: TapNextCheckpointConfiguration, graphs: Mapping[str, GraphRuntime]
    ) -> tuple[VideoTrackingModel, StreamTrackingModel | None]:
        """
        Build the offline and streaming models on the graphs.

        Parameters
        ----------
        configuration : TapNextCheckpointConfiguration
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
            If ``parameters.model_size`` differs from the frame size of exported graphs.
        """
        self._require_exported_model_size(self._parameters.model_size.size, configuration.model_size)
        runtimes: TapNextGraphRuntimes = TapNextGraphRuntimes(
            step=graphs[TapNextGraphRole.STEP], certainty=graphs[TapNextGraphRole.CERTAINTY]
        )
        is_weighted: bool = self._parameters.is_certainty_weighted
        return (
            TapNextVideoTrackingModel(runtimes, configuration, is_weighted),
            TapNextStreamTrackingModel(runtimes, configuration, is_weighted),
        )

    def _specifications(self, graphs: "TapNextGraphs") -> tuple[GraphSpecification, ...]:
        step_inputs: dict[str, torch.Tensor] = graphs.step.example_inputs(self.EXAMPLE_POINT_COUNT)
        with torch.no_grad():
            step_outputs: tuple[torch.Tensor, ...] = graphs.step(*step_inputs.values())
        return (
            GraphSpecification(
                role=TapNextGraphRole.STEP,
                module=graphs.step,
                example_inputs=step_inputs,
                output_names=graphs.step.output_names,
                dynamic_axes=graphs.step.dynamic_axes,
                is_batched=False,
            ),
            GraphSpecification(
                role=TapNextGraphRole.CERTAINTY,
                module=graphs.certainty,
                example_inputs={
                    TapNextTensorName.TRACKS: step_outputs[0],
                    TapNextTensorName.TRACK_LOGITS: step_outputs[1],
                },
                output_names=graphs.certainty.output_names,
                dynamic_axes=graphs.certainty.dynamic_axes,
                is_batched=False,
            ),
        )
