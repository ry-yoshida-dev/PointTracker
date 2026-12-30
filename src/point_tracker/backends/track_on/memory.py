from collections.abc import Sequence
from dataclasses import dataclass

import torch


@dataclass(frozen=True, eq=False)
class TrackOnMemory:
    """
    What Track-On carries from one frame to the next, one row per point.

    The tensors stay on the device and in the type the models return them.

    Attributes
    ----------
    query_features : torch.Tensor
        Features of each point on its query frame, shape (Q, width).
    entries : torch.Tensor
        What each point remembers of the last frames, oldest first, shape (Q, memory_size, width).
    is_empty : torch.Tensor
        Whether an entry holds no frame yet, shape (Q, memory_size).
    """

    query_features: torch.Tensor
    entries: torch.Tensor
    is_empty: torch.Tensor

    @classmethod
    def blank(cls, query_features: torch.Tensor, memory_size: int) -> "TrackOnMemory":
        """
        Build the memory of points that have been tracked on no frame yet.

        Parameters
        ----------
        query_features : torch.Tensor
            Features of the points on their query frame, shape (Q, width).
        memory_size : int
            Past frames every point remembers.

        Returns
        -------
        TrackOnMemory
            Memory of the points, every entry empty.
        """
        point_count, width = query_features.shape
        return cls(
            query_features,
            query_features.new_zeros(point_count, memory_size, width),
            query_features.new_ones(point_count, memory_size, dtype=torch.bool),
        )

    @classmethod
    def concatenate(cls, memories: Sequence["TrackOnMemory"]) -> "TrackOnMemory":
        """
        Join the points of several memories.

        Parameters
        ----------
        memories : Sequence[TrackOnMemory]
            At least one memory, all of the same memory size.

        Returns
        -------
        TrackOnMemory
            Memory of every point, in the order of ``memories``.
        """
        if len(memories) == 1:
            return memories[0]
        return cls(
            torch.cat([memory.query_features for memory in memories]),
            torch.cat([memory.entries for memory in memories]),
            torch.cat([memory.is_empty for memory in memories]),
        )

    def with_frame(self, frame_entries: torch.Tensor) -> "TrackOnMemory":
        """
        Remember a frame, forgetting the oldest one.

        Parameters
        ----------
        frame_entries : torch.Tensor
            What the step model gives to remember of the frame, shape (Q, width).

        Returns
        -------
        TrackOnMemory
            Memory for the next frame.
        """
        return TrackOnMemory(
            self.query_features,
            torch.cat([self.entries[:, 1:], frame_entries[:, None]], dim=1),
            torch.cat([self.is_empty[:, 1:], torch.zeros_like(self.is_empty[:, :1])], dim=1),
        )
