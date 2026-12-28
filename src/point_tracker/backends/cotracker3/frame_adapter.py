from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as functional
from array_type import Float64Array
from image_container import ImageBatch

from ..frame_adapter import FrameAdapter


@dataclass(frozen=True)
class CoTracker3FrameAdapter(FrameAdapter):
    """
    Resizes frames as CoTracker3 resizes them: bilinearly with aligned corners, values kept in ``[0, 255]``.

    The centers of the corner pixels keep their place, so a coordinate scales by ``(model - 1) / (frame - 1)``.
    """

    def prepare(self, frames: ImageBatch) -> torch.Tensor:
        """
        Resize frames to ``model_size``.

        Parameters
        ----------
        frames : ImageBatch
            RGB frames of ``image_size``.

        Returns
        -------
        torch.Tensor
            Float32 values in ``[0, 255]``, shape (F, 3, height, width), on the CPU.

        Raises
        ------
        ValueError
            If the frames are not RGB or not of ``image_size``.
        """
        size: tuple[int, int] = (self.model_size.height, self.model_size.width)
        return functional.interpolate(self._pixel_tensor(frames), size=size, mode="bilinear", align_corners=True)

    def to_model(self, coordinates: Float64Array) -> Float64Array:
        """
        Map frame pixel coordinates to model pixel coordinates.

        Parameters
        ----------
        coordinates : Float64Array
            ``(x, y)`` frame coordinates, shape (..., 2).

        Returns
        -------
        Float64Array
            ``(x, y)`` model coordinates, same shape.
        """
        return coordinates * self._scale

    def to_frame(self, coordinates: Float64Array) -> Float64Array:
        """
        Map model pixel coordinates to frame pixel coordinates.

        Parameters
        ----------
        coordinates : Float64Array
            ``(x, y)`` model coordinates, shape (..., 2).

        Returns
        -------
        Float64Array
            ``(x, y)`` frame coordinates, same shape.
        """
        return coordinates / self._scale

    @property
    def _scale(self) -> Float64Array:
        return np.array(
            [
                (self.model_size.width - 1) / max(self.image_size.width - 1, 1),
                (self.model_size.height - 1) / max(self.image_size.height - 1, 1),
            ]
        )
