from typing import override

import torch
from cowtracker2.graphs import MatrixPrecision
from inference_engine import TorchDevicePlacement


class CowTracker2DevicePlacement(TorchDevicePlacement):
    """
    Places the CoWTracker2 modules, whose precision is that of their matrix products and convolutions only.

    Their normalizations, tokens and coordinates stay in float32, as in the authors' evaluation under bfloat16 autocast;
    casting whole modules and their inputs would round positions by whole pixels.
    """

    @override
    def prepare_model(self, model: torch.nn.Module) -> None:
        """
        Put a module in evaluation mode on the device, the weights of its matrix products in the precision.

        Parameters
        ----------
        model : torch.nn.Module
            Module of ``cowtracker2.graphs``, prepared in place.
        """
        model.eval()
        MatrixPrecision(self.precision.value).apply_to(model)
        model.to(self.device)

    @override
    def to_model_input(self, values: torch.Tensor) -> torch.Tensor:
        """
        Move an input to the device in its own type, which the modules convert where they need to.

        Parameters
        ----------
        values : torch.Tensor
            Floating-point input.

        Returns
        -------
        torch.Tensor
            Input on the device.
        """
        return self.to_device(values)
