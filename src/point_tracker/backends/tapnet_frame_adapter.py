from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as functional
from array_type import Float64Array
from image_container import ImageBatch
from image_tools import ImageSize

from .frame_adapter import FrameAdapter


@dataclass(frozen=True)
class TapnetFrameAdapter(FrameAdapter):
    """
    Resizes frames for the tapnet models (TAPIR, causal TAPIR, TAPNext), with values scaled to ``[-1, 1]``.

    Frames are resized bilinearly, antialiased when shrinking as the authors' demos resize videos before the model.
    The models place pixel centers at ``+0.5`` while this package places them on integers, and give coordinates in a
    space of ``coordinate_size``, so a frame coordinate ``x`` becomes ``(x + 0.5) * coordinate / frame``.

    Attributes
    ----------
    coordinate_size : ImageSize
        Size of the pixel space query points and tracks are given in; ``model_size`` unless the model was trained at
        another size (TAPNext keeps 256x256 coordinates whatever the model size).
    """

    coordinate_size: ImageSize

    def prepare(self, frames: ImageBatch) -> torch.Tensor:
        """
        Resize frames to ``model_size`` and scale them to ``[-1, 1]``.

        Parameters
        ----------
        frames : ImageBatch
            RGB frames of ``image_size``.

        Returns
        -------
        torch.Tensor
            Float32 values in ``[-1, 1]``, shape (F, 3, height, width), on the CPU.

        Raises
        ------
        ValueError
            If the frames are not RGB or not of ``image_size``.
        """
        pixels: torch.Tensor = self._pixel_tensor(frames)
        size: tuple[int, int] = (self.model_size.height, self.model_size.width)
        if pixels.shape[2:] != size:
            pixels = functional.interpolate(pixels, size=size, mode="bilinear", align_corners=False, antialias=True)
        return pixels / 255.0 * 2.0 - 1.0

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
        return (coordinates + 0.5) * self._scale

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
        return coordinates / self._scale - 0.5

    @property
    def _scale(self) -> Float64Array:
        return np.array(
            [
                self.coordinate_size.width / self.image_size.width,
                self.coordinate_size.height / self.image_size.height,
            ]
        )
