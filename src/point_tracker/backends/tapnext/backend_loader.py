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
from .configuration import TapNextConfiguration
from .graph_runtimes import TapNextGraphRuntimes
from .stream_tracking_model import TapNextStreamTrackingModel
from .video_tracking_model import TapNextVideoTrackingModel

if TYPE_CHECKING:
    from tapnet.graphs.tapnext import TapNextGraphs

    from ...tracker import PointTracker


class TapNextBackendLoader(BackendLoader[TapNextConfiguration]):
    """
    Loads BootsTAPNext and TAPNext++ checkpoints with the graphs of the ``tapnet`` package.

    They become a streaming model and an offline model running the authors' evaluation.
    """

    BACKEND: ClassVar[TrackerBackend] = TrackerBackend.TAPNEXT
    SUPPORTED_PARAMETERS: ClassVar[frozenset[TrackingParameter]] = frozenset(
        {TrackingParameter.MODEL_SIZE, TrackingParameter.CERTAINTY_WEIGHTING}
    )
    EXAMPLE_POINT_COUNT: ClassVar[int] = 2

    def read_checkpoint(self, settings: PointTrackerSettings, checkpoint: Path) -> LoadedGraphs[TapNextConfiguration]:
        """
        Load a TAPNext checkpoint as its step and certainty graphs.

        Parameters
        ----------
        settings : PointTrackerSettings
            TAPNext settings; ``parameters.model_size`` sets the frame size (512x512 for ``tapnextpp_512.ckpt``).
        checkpoint : Path
            ``bootstapnext.pth``, ``tapnextpp_ckpt.pt`` or ``tapnextpp_512.ckpt`` of ``google/tapnet``, or a
            checkpoint like them.

        Returns
        -------
        LoadedGraphs[TapNextConfiguration]
            Graphs and configuration of the checkpoint.

        Raises
        ------
        ModuleNotFoundError
            If the ``tapnet`` extra is not installed.
        """
        from tapnet.graphs.tapnext import TapNextGraphs

        size: ImageSize = settings.parameters.model_size or TapNextConfiguration.DEFAULT_MODEL_SIZE
        graphs: TapNextGraphs = TapNextGraphs.from_checkpoint(checkpoint, frame_size=(size.height, size.width))
        convolution_shape: torch.Size = graphs.step.initial_state(1).video_convolution_state.shape
        coordinate_height, coordinate_width = graphs.conventions.coordinate_space_size
        configuration: TapNextConfiguration = TapNextConfiguration(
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

    def read_configuration(self, file: ExportManifestFile) -> TapNextConfiguration:
        """
        Read the configuration saved with an export.

        Parameters
        ----------
        file : ExportManifestFile
            The recorded configuration object.

        Returns
        -------
        TapNextConfiguration
            Configuration of the exported checkpoint.
        """
        return TapNextConfiguration(
            model_height=file.integer("model_height"),
            model_width=file.integer("model_width"),
            coordinate_height=file.integer("coordinate_height"),
            coordinate_width=file.integer("coordinate_width"),
            patch_count=file.integer("patch_count"),
            depth=file.integer("depth"),
            convolution_history=file.integer("convolution_history"),
            lru_width=file.integer("lru_width"),
        )

    def assemble(
        self, settings: PointTrackerSettings, configuration: TapNextConfiguration, graphs: Mapping[str, GraphRuntime]
    ) -> "PointTracker":
        """
        Build the offline and streaming models on the graphs.

        Parameters
        ----------
        settings : PointTrackerSettings
            TAPNext settings; ``parameters.is_certainty_weighted`` chooses the visibility score.
        configuration : TapNextConfiguration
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
            If ``parameters.model_size`` differs from the frame size of exported graphs.
        """
        from ...tracker import PointTracker

        self._require_exported_model_size(settings, configuration.model_size)
        runtimes: TapNextGraphRuntimes = TapNextGraphRuntimes(
            step=graphs[TapNextGraphRuntimes.STEP_ROLE], certainty=graphs[TapNextGraphRuntimes.CERTAINTY_ROLE]
        )
        is_weighted: bool = settings.parameters.is_certainty_weighted
        return PointTracker(
            settings,
            TapNextVideoTrackingModel(runtimes, configuration, is_weighted),
            TapNextStreamTrackingModel(runtimes, configuration, is_weighted),
        )

    def _specifications(self, graphs: "TapNextGraphs") -> tuple[GraphSpecification, ...]:
        step_inputs: dict[str, torch.Tensor] = graphs.step.example_inputs(self.EXAMPLE_POINT_COUNT)
        with torch.no_grad():
            step_outputs: tuple[torch.Tensor, ...] = graphs.step(*step_inputs.values())
        return (
            GraphSpecification(
                role=TapNextGraphRuntimes.STEP_ROLE,
                module=graphs.step,
                example_inputs=step_inputs,
                output_names=graphs.step.output_names,
                dynamic_axes=graphs.step.dynamic_axes,
                is_batched=False,
            ),
            GraphSpecification(
                role=TapNextGraphRuntimes.CERTAINTY_ROLE,
                module=graphs.certainty,
                example_inputs={"tracks": step_outputs[0], "track_logits": step_outputs[1]},
                output_names=graphs.certainty.output_names,
                dynamic_axes=graphs.certainty.dynamic_axes,
                is_batched=False,
            ),
        )
