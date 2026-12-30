from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

from dataclass_initializer import DataclassInitializer
from image_tools import ImageSize
from inference_engine import (
    JsonObject,
    ModelRuntime,
    OnnxModelSource,
    RuntimeSettings,
    TorchDevicePlacement,
    TorchModelRuntime,
)
from model_downloader import DownloadedModel

from .offline_model import OfflineTrackingModel
from .online_model import OnlineTrackingModel

if TYPE_CHECKING:
    from _typeshed import DataclassInstance


class BackendLoader[ParametersT: "DataclassInstance", ConfigurationT: "DataclassInstance"](ABC):
    """
    Loads the tracking models of one backend, from a checkpoint or from an export of one.

    A backend splits a checkpoint into PyTorch modules, with the configuration the tracking logic around them needs
    (``read_checkpoint``), and builds its tracking models on whatever runs those modules (``assemble``).

    Attributes
    ----------
    PARAMETERS : type[ParametersT]
        What only this backend needs: the ``parameters`` section of the settings.
    CONFIGURATION : type[ConfigurationT]
        What the tracking logic needs of a checkpoint, saved with its exports.
    IS_ONLINE_SUPPORTED : bool
        Whether any checkpoint of the backend tracks frames one by one.
    """

    PARAMETERS: type[ParametersT]
    CONFIGURATION: type[ConfigurationT]
    IS_ONLINE_SUPPORTED: ClassVar[bool] = True

    def __init__(self, parameters: Mapping[str, object | None], execution: RuntimeSettings) -> None:
        """
        Check the parameters of the backend.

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
            If the backend has no such parameter or takes no such value for it.
        """
        self._parameters: ParametersT = DataclassInitializer.build(self.PARAMETERS, dict(parameters))
        self._execution: RuntimeSettings = execution

    def load_checkpoint(
        self, checkpoint: DownloadedModel
    ) -> tuple[OfflineTrackingModel, Callable[[], OnlineTrackingModel] | None]:
        """
        Load the tracking models of a checkpoint, run by PyTorch.

        Parameters
        ----------
        checkpoint : DownloadedModel
            Local checkpoint file, with the companion files its catalog entry declares.

        Returns
        -------
        tuple[OfflineTrackingModel, Callable[[], OnlineTrackingModel] | None]
            As ``assemble`` returns them.
        """
        configuration, models = self.read_checkpoint(checkpoint)
        placement: TorchDevicePlacement = self._placement()
        return self.assemble(
            configuration,
            {
                role: TorchModelRuntime(model.module, placement, tuple(model.example_inputs), model.output_names)
                for role, model in models.items()
            },
        )

    def load_export(
        self, directory: Path, model_names: Mapping[str, str], configuration: JsonObject
    ) -> tuple[OfflineTrackingModel, Callable[[], OnlineTrackingModel] | None]:
        """
        Load the tracking models of an export, run by ONNX Runtime or a Triton server.

        Parameters
        ----------
        directory : Path
            Export directory.
        model_names : Mapping[str, str]
            Recorded name of every model, by role.
        configuration : JsonObject
            Recorded fields of ``CONFIGURATION``.

        Returns
        -------
        tuple[OfflineTrackingModel, Callable[[], OnlineTrackingModel] | None]
            As ``assemble`` returns them.

        Raises
        ------
        ValueError
            If the parameters ask for what the exported models do not have.
        """
        return self.assemble(
            configuration.build(self.CONFIGURATION),
            {role: self._execution.open_model(directory, name) for role, name in model_names.items()},
        )

    @abstractmethod
    def read_checkpoint(self, checkpoint: DownloadedModel) -> tuple[ConfigurationT, dict[str, OnnxModelSource]]:
        """
        Load a checkpoint as PyTorch modules, in float32 on the CPU.

        The parameters may change the modules, e.g. their iteration count.

        Parameters
        ----------
        checkpoint : DownloadedModel
            Local checkpoint file, with the companion files its catalog entry declares.

        Returns
        -------
        tuple[ConfigurationT, dict[str, OnnxModelSource]]
            Configuration of the checkpoint, and every module by its role, with what running and exporting it needs.
        """

    @abstractmethod
    def assemble(
        self, configuration: ConfigurationT, runtimes: Mapping[str, ModelRuntime]
    ) -> tuple[OfflineTrackingModel, Callable[[], OnlineTrackingModel] | None]:
        """
        Build the tracking models of the backend on what runs the models of a checkpoint.

        Parameters
        ----------
        configuration : ConfigurationT
            Configuration of the checkpoint.
        runtimes : Mapping[str, ModelRuntime]
            Runtime of every model, by role.

        Returns
        -------
        tuple[OfflineTrackingModel, Callable[[], OnlineTrackingModel] | None]
            Model tracking whole videos, and what opens an online model for a new video, None when the checkpoint cannot
            track online.

        Raises
        ------
        ValueError
            If the parameters ask for what exported models do not have.
        """

    def _placement(self) -> TorchDevicePlacement:
        return TorchDevicePlacement(self._execution.device, self._execution.precision)

    @staticmethod
    def _require_exported_iteration_count(requested: int | None, exported: int) -> None:
        if requested is not None and requested != exported:
            raise ValueError(f"the models refine {exported} times; export them again for {requested}.")

    @staticmethod
    def _require_exported_model_size(requested: ImageSize | None, exported: ImageSize) -> None:
        if requested is not None and requested != exported:
            raise ValueError(
                f"the models take {exported.width}x{exported.height} frames; export them again for "
                + f"{requested.width}x{requested.height}."
            )
