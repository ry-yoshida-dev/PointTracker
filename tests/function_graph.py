"""A graph runtime computing its outputs with a Python function, standing in for exported graphs in tests."""

from collections.abc import Callable, Mapping

import torch
from inference_engine import Array, GraphRuntime

type GraphFunction = Callable[[Mapping[str, torch.Tensor]], dict[str, torch.Tensor]]


class FunctionGraph(GraphRuntime):
    """Runs ``function`` on the inputs and records every call."""

    def __init__(self, inputs: tuple[str, ...], outputs: tuple[str, ...], function: GraphFunction) -> None:
        self._inputs: tuple[str, ...] = inputs
        self._outputs: tuple[str, ...] = outputs
        self._function: GraphFunction = function
        self.calls: list[dict[str, torch.Tensor]] = []

    @property
    def input_names(self) -> tuple[str, ...]:
        return self._inputs

    @property
    def output_names(self) -> tuple[str, ...]:
        return self._outputs

    def run_tensors(self, inputs: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        assert tuple(inputs) == self._inputs
        self.calls.append(dict(inputs))
        outputs: dict[str, torch.Tensor] = self._function(inputs)
        assert tuple(outputs) == self._outputs
        return outputs

    def _run(self, inputs: dict[str, Array]) -> dict[str, Array]:
        raise NotImplementedError
