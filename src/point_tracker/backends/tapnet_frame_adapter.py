from dataclasses import dataclass

import torch
import torch.nn.functional as functional
from image_container import ImageBatch

from .half_pixel_frame_adapter import HalfPixelFrameAdapter


@dataclass(frozen=True)
class TapnetFrameAdapter(HalfPixelFrameAdapter):
    """
    Resizes frames for the tapnet models (TAPIR, causal TAPIR, TAPNext), with values scaled to ``[-1, 1]``.

    Frames are resized bilinearly, antialiased when shrinking as the authors' demos resize videos before the model.
    """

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
