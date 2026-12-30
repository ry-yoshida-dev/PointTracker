from typing import ClassVar

import torch

from ..model_runtimes import ModelRuntimes
from .memory import TrackOnMemory


class TrackOnModelRuntimes(ModelRuntimes):
    """
    The three models of a Track-On checkpoint with the calls the tracking logic makes of them.

    Attributes
    ----------
    FRAME_ENCODER : str
        Role of the model turning a frame into features, the DINOv3 backbone included.
    QUERY_SAMPLER : str
        Role of the model reading the features of points on their query frame.
    STEP : str
        Role of the model tracking every point on one frame.
    """

    FRAME_ENCODER: ClassVar[str] = "frame_encoder"
    QUERY_SAMPLER: ClassVar[str] = "query_sampler"
    STEP: ClassVar[str] = "step"

    def encode(self, frame: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Encode a frame.

        Parameters
        ----------
        frame : torch.Tensor
            RGB values in ``[0, 1]`` at the model size, shape (3, H, W).

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            Fused features at stride 4, shape (cells, width), and the features of every stride one after the other,
            shape (tokens, width).
        """
        outputs: dict[str, torch.Tensor] = self.runtimes[self.FRAME_ENCODER].run_tensors({"frame": frame})
        return outputs["fused_features"], outputs["multiscale_features"]

    def sample(self, fused_features: torch.Tensor, query_points: torch.Tensor) -> torch.Tensor:
        """
        Read the features points are tracked with from their query frame on.

        Parameters
        ----------
        fused_features : torch.Tensor
            Fused features of the query frame.
        query_points : torch.Tensor
            ``(x, y)`` model coordinates, shape (Q, 2); at least one point.

        Returns
        -------
        torch.Tensor
            Query features, shape (Q, width).
        """
        return self.runtimes[self.QUERY_SAMPLER].run_tensors(
            {"fused_features": fused_features, "query_points": query_points}
        )["query_features"]

    def advance(
        self, fused_features: torch.Tensor, multiscale_features: torch.Tensor, memory: TrackOnMemory
    ) -> tuple[torch.Tensor, torch.Tensor, TrackOnMemory]:
        """
        Track every point of a memory on the next frame.

        Parameters
        ----------
        fused_features : torch.Tensor
            Fused features of the frame.
        multiscale_features : torch.Tensor
            Features of every stride of the frame.
        memory : TrackOnMemory
            Memory of at least one point.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor, TrackOnMemory]
            ``(x, y)`` model coordinates (Q, 2) and visibility scores in ``[0, 1]`` (Q,), on the CPU in float32, and the
            memory for the next frame.
        """
        outputs: dict[str, torch.Tensor] = self.runtimes[self.STEP].run_tensors(
            {
                "fused_features": fused_features,
                "multiscale_features": multiscale_features,
                "query_features": memory.query_features,
                "memory": memory.entries,
                "is_memory_empty": memory.is_empty,
            }
        )
        return (
            outputs["points"].float().cpu(),
            torch.sigmoid(outputs["visibility_logits"].float()).cpu(),
            memory.with_frame(outputs["memory_entry"]),
        )
