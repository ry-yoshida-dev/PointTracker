from dataclasses import dataclass

import torch
import torch.nn.functional as functional
from image_container import ImageBatch

from ..half_pixel_frame_adapter import HalfPixelFrameAdapter


@dataclass(frozen=True)
class TrackOnFrameAdapter(HalfPixelFrameAdapter):
    """
    Resizes frames as Track-On resizes them: bilinearly without antialiasing, with values scaled to ``[0, 1]``.
    """

    def prepare(self, frames: ImageBatch) -> torch.Tensor:
        """
        Scale frames to ``[0, 1]`` and resize them to ``model_size``.

        Parameters
        ----------
        frames : ImageBatch
            RGB frames of ``image_size``.

        Returns
        -------
        torch.Tensor
            Float32 values in ``[0, 1]``, shape (F, 3, height, width), on the CPU.

        Raises
        ------
        ValueError
            If the frames are not RGB or not of ``image_size``.
        """
        size: tuple[int, int] = (self.model_size.height, self.model_size.width)
        return functional.interpolate(
            self._pixel_tensor(frames) / 255.0, size=size, mode="bilinear", align_corners=False
        )
