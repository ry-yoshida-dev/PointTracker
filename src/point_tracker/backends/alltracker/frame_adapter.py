from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

import numpy as np
import torch
import torch.nn.functional as functional
from array_type import Float64Array
from image_container import ImageBatch
from image_tools import ImageSize

from ..frame_adapter import FrameAdapter

if TYPE_CHECKING:
    from alltracker.graphs import FramePadding


@dataclass(frozen=True)
class AllTrackerFrameAdapter(FrameAdapter):
    """
    Resizes and pads frames as AllTracker takes them, values kept in ``[0, 255]``.

    Frames are resized bilinearly without aligned corners, keeping pixel centers on integers in both, so a frame
    coordinate ``x`` becomes ``(x + 0.5) * model / frame - 0.5``; then they are padded by replicating their borders,
    centered, to multiples of 64, as the authors' code does. Model coordinates are those of the padded frame.

    Attributes
    ----------
    padding : FramePadding
        Padding of the resized frames.
    """

    DEMO_LONGER_SIDE: ClassVar[int] = 1024
    SIZE_MULTIPLE: ClassVar[int] = 8

    padding: "FramePadding"

    @classmethod
    def for_frames(cls, image_size: ImageSize, model_size: ImageSize | None) -> "AllTrackerFrameAdapter":
        """
        Plan the resizing and padding of frames of one size.

        Parameters
        ----------
        image_size : ImageSize
            Size of the frames.
        model_size : ImageSize | None
            Size to resize to; ``None`` scales the longer side to 1024 and floors both sides to multiples of 8, as
            the authors' demo does.

        Returns
        -------
        AllTrackerFrameAdapter
            The plan.

        Raises
        ------
        ModuleNotFoundError
            If the ``alltracker`` extra is not installed.
        """
        from alltracker.graphs import FramePadding

        size: ImageSize = model_size or cls._demo_size(image_size)
        return cls(image_size=image_size, model_size=size, padding=FramePadding.for_size(size.height, size.width))

    def prepare(self, frames: ImageBatch) -> torch.Tensor:
        """
        Resize and pad frames.

        Parameters
        ----------
        frames : ImageBatch
            RGB frames of ``image_size``.

        Returns
        -------
        torch.Tensor
            Float32 values in ``[0, 255]``, shape (F, 3, padded height, padded width), on the CPU.

        Raises
        ------
        ValueError
            If the frames are not RGB or not of ``image_size``.
        """
        pixels: torch.Tensor = self._pixel_tensor(frames)
        size: tuple[int, int] = (self.model_size.height, self.model_size.width)
        if pixels.shape[2:] != size:
            pixels = functional.interpolate(pixels, size=size, mode="bilinear", align_corners=False)
        return self.padding.pad(pixels)

    def to_model(self, coordinates: Float64Array) -> Float64Array:
        """
        Map frame pixel coordinates to padded model coordinates.

        Parameters
        ----------
        coordinates : Float64Array
            ``(x, y)`` frame coordinates, shape (..., 2).

        Returns
        -------
        Float64Array
            ``(x, y)`` coordinates on the padded model frame, same shape.
        """
        return (coordinates + 0.5) * self._scale - 0.5 + self._offset

    def to_frame(self, coordinates: Float64Array) -> Float64Array:
        """
        Map padded model coordinates to frame pixel coordinates.

        Parameters
        ----------
        coordinates : Float64Array
            ``(x, y)`` coordinates on the padded model frame, shape (..., 2).

        Returns
        -------
        Float64Array
            ``(x, y)`` frame coordinates, same shape.
        """
        return (coordinates - self._offset + 0.5) / self._scale - 0.5

    @property
    def _scale(self) -> Float64Array:
        return np.array(
            [self.model_size.width / self.image_size.width, self.model_size.height / self.image_size.height]
        )

    @property
    def _offset(self) -> Float64Array:
        return np.array([float(self.padding.left), float(self.padding.top)])

    @classmethod
    def _demo_size(cls, image_size: ImageSize) -> ImageSize:
        scale: float = cls.DEMO_LONGER_SIDE / max(image_size.width, image_size.height)
        return ImageSize(
            width=max(int(image_size.width * scale) // cls.SIZE_MULTIPLE * cls.SIZE_MULTIPLE, cls.SIZE_MULTIPLE),
            height=max(int(image_size.height * scale) // cls.SIZE_MULTIPLE * cls.SIZE_MULTIPLE, cls.SIZE_MULTIPLE),
        )
