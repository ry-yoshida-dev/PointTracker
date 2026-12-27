from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
import torch
from array_type import Float64Array
from image_size import ImageSize

from ..frames import VideoFrames


@dataclass(frozen=True)
class ModelFrame(ABC):
    """
    How frames of one size enter a model: resized to the size the model takes, with coordinates mapped both ways.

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

    @abstractmethod
    def prepare(self, frames: VideoFrames) -> torch.Tensor:
        """
        Turn frames into the input of the model.

        Parameters
        ----------
        frames : VideoFrames
            Frames of ``image_size``.

        Returns
        -------
        torch.Tensor
            Float32 values, shape (F, 3, height, width), on the CPU.

        Raises
        ------
        ValueError
            If the frames are not of ``image_size``.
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

    def _pixel_tensor(self, frames: VideoFrames) -> torch.Tensor:
        if frames.image_size != self.image_size:
            raise ValueError(
                f"frames must be {self.image_size.width}x{self.image_size.height}. "
                + f"got {frames.image_size.width}x{frames.image_size.height}"
            )
        # HostUpload.view keeps the zero stride of the first axis of `frame[None]`, for which PyTorch picks another CPU
        # convolution, so streams would differ from earlier versions in the last bits.
        return torch.from_numpy(np.require(frames.pixels, requirements=["C", "W"])).permute(0, 3, 1, 2).float()
