from collections.abc import Mapping
from dataclasses import dataclass

import torch


@dataclass(frozen=True, eq=False)
class GraphSpecification:
    """
    One graph of a tracking model: the PyTorch module run or exported, and how its inputs and outputs are named.

    Attributes
    ----------
    role : str
        Name of the graph within the model, e.g. ``encoder``, which exports record it under; a directory-safe name. A
        member of the graph roles of the backend, or such a member with a resolution.
    module : torch.nn.Module
        Module whose ``forward`` takes the inputs as keyword tensors and returns the outputs in order.
    example_inputs : Mapping[str, torch.Tensor]
        One example tensor per input, in graph order, to trace the module on; sizes on dynamic axes must be at
        least 2.
    output_names : tuple[str, ...]
        Names of the returned tensors, in order.
    dynamic_axes : Mapping[str, Mapping[int, str]]
        Axes of each input whose size may change, by name; axes sharing a name must agree.
    is_batched : bool
        Whether the first axis of every input and output is a batch of independent requests, which a Triton server
        may batch together.

    Raises
    ------
    ValueError
        If the role is blank, there is no input or output, or ``dynamic_axes`` names an unknown input.
    """

    role: str
    module: torch.nn.Module
    example_inputs: Mapping[str, torch.Tensor]
    output_names: tuple[str, ...]
    dynamic_axes: Mapping[str, Mapping[int, str]]
    is_batched: bool

    def __post_init__(self) -> None:
        if not self.role.strip():
            raise ValueError("role must not be blank.")
        if not self.example_inputs or not self.output_names:
            raise ValueError(f"the graph {self.role} needs inputs and outputs.")
        unknown: list[str] = sorted(set(self.dynamic_axes) - set(self.example_inputs))
        if unknown:
            raise ValueError(f"dynamic_axes of {self.role} names unknown inputs {unknown}.")

    @property
    def input_names(self) -> tuple[str, ...]:
        """
        Names of the inputs, in graph order.

        Returns
        -------
        tuple[str, ...]
            Input names.
        """
        return tuple(self.example_inputs)
