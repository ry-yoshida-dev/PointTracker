from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
import torch
from array_type import Float64Array
from image_container import ChannelOrder, ImageBatch
from image_tools import ImageSize


@dataclass(frozen=True)
class FrameAdapter(ABC):
    """
    Resizes frames of one size to the size a model takes, and maps coordinates both ways.

    Coordinates on both sides are pixel coordinates; each implementation follows the resizing and pixel convention of
    one model family.

    Attributes
    ----------
    image_size : ImageSize
        Size of the video frames.
    model_size : ImageSize
        Size frames are resized to.
    """

    image_size: ImageSize
    model_size: ImageSize

    @staticmethod
    def size_of(frames: ImageBatch) -> ImageSize:
        """
        Give the size of frames that are all of one size.

        Parameters
        ----------
        frames : ImageBatch
            Frames of one size; at least one.

        Returns
        -------
        ImageSize
            Frame size.
        """
        return ImageSize(width=frames.sizes.item(0, 0), height=frames.sizes.item(0, 1))

    @abstractmethod
    def prepare(self, frames: ImageBatch) -> torch.Tensor:
        """
        Turn frames into the input of the model.

        Parameters
        ----------
        frames : ImageBatch
            RGB frames of ``image_size``.

        Returns
        -------
        torch.Tensor
            Float32 values, shape (F, 3, height, width), on the CPU.

        Raises
        ------
        ValueError
            If the frames are not RGB or not of ``image_size``.
        """

    @abstractmethod
    def to_model(self, coordinates: Float64Array) -> Float64Array:
        """
        Map frame pixel coordinates to model coordinates.

        Parameters
        ----------
        coordinates : Float64Array
            ``(x, y)`` frame coordinates, shape (..., 2).

        Returns
        -------
        Float64Array
            ``(x, y)`` model coordinates, same shape.
        """

    @abstractmethod
    def to_frame(self, coordinates: Float64Array) -> Float64Array:
        """
        Map model coordinates to frame pixel coordinates.

        Parameters
        ----------
        coordinates : Float64Array
            ``(x, y)`` model coordinates, shape (..., 2).

        Returns
        -------
        Float64Array
            ``(x, y)`` frame coordinates, same shape.
        """

    def _pixel_tensor(self, frames: ImageBatch) -> torch.Tensor:
        if frames.channel_order is not ChannelOrder.RGB:
            raise ValueError(f"frames must be RGB. got {frames.channel_order}")
        if frames.is_padded or self.size_of(frames) != self.image_size:
            raise ValueError(
                f"frames must be {self.image_size.width}x{self.image_size.height}. "
                + f"got {np.unique(frames.sizes, axis=0).tolist()}"
            )
        # PyTorch picks the CPU convolution by memory layout, and the last bits of the results depend on it: one layout
        # for every batch keeps them the same however the frames were given.
        return frames.pixels.to(device="cpu", dtype=torch.float32, memory_format=torch.channels_last)
