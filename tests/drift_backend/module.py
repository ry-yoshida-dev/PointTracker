import torch


class DriftModule(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.velocity: torch.nn.Parameter = torch.nn.Parameter(torch.tensor([1.5, -0.5]))

    def forward(self, steps: torch.Tensor) -> torch.Tensor:
        return steps[:, None] * self.velocity[None, :]
