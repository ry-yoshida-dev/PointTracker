from dataclasses import dataclass

import torch
from inference_engine import GraphRuntime


@dataclass(frozen=True, eq=False)
class BatchedGraph:
    """
    A graph whose one input is a stack of frames, run on at most ``batch_size`` frames per call.

    Attributes
    ----------
    graph : GraphRuntime
        Graph taking the frames.
    input_name : str
        Name of the input holding the frames along its first axis.
    batch_size : int
        Frames per call.

    Raises
    ------
    ValueError
        If ``batch_size`` is not positive.
    """

    graph: GraphRuntime
    input_name: str
    batch_size: int

    def __post_init__(self) -> None:
        if self.batch_size <= 0:
            raise ValueError(f"batch_size must be positive. got {self.batch_size}")

    def run(self, frames: torch.Tensor) -> dict[str, torch.Tensor]:
        """
        Run the graph over every frame, batch by batch.

        Parameters
        ----------
        frames : torch.Tensor
            Frames along the first axis, shape (F, ...).

        Returns
        -------
        dict[str, torch.Tensor]
            Every output, the outputs of the batches joined along the first axis.

        Raises
        ------
        ValueError
            If there is no frame.
        """
        if not frames.shape[0]:
            raise ValueError("there must be at least one frame.")
        outputs: list[dict[str, torch.Tensor]] = [
            self.graph.run_tensors({self.input_name: frames[start : start + self.batch_size]})
            for start in range(0, frames.shape[0], self.batch_size)
        ]
        return {name: torch.cat([output[name] for output in outputs]) for name in outputs[0]}
