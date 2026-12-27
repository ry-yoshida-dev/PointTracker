from collections.abc import Mapping
from dataclasses import dataclass

import torch
from inference_engine import ModelRuntime


@dataclass(frozen=True, eq=False)
class ModelRuntimes:
    """
    The models a checkpoint is split into, run by any runtime.

    A backend adds the calls its tracking logic makes of them, and names their roles in class constants. The inputs and
    outputs have the names the modules of its fork declare.

    Attributes
    ----------
    runtimes : Mapping[str, ModelRuntime]
        Runtime of every model by its role, the name exports record it under.
    """

    runtimes: Mapping[str, ModelRuntime]

    def run_in_batches(
        self, role: str, input_name: str, frames: torch.Tensor, batch_size: int
    ) -> dict[str, torch.Tensor]:
        """
        Run a model whose one input is a stack of frames, batch by batch.

        Parameters
        ----------
        role : str
            Role of the model.
        input_name : str
            Name of the input.
        frames : torch.Tensor
            Frames along the first axis, shape (F, ...); at least one.
        batch_size : int
            Most frames per call.

        Returns
        -------
        dict[str, torch.Tensor]
            Every output, those of the batches joined along the first axis.
        """
        outputs: list[dict[str, torch.Tensor]] = [
            self.runtimes[role].run_tensors({input_name: frames[start : start + batch_size]})
            for start in range(0, len(frames), batch_size)
        ]
        return {name: torch.cat([output[name] for output in outputs]) for name in outputs[0]}
