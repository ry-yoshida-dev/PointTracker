from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import numpy as np
from array_type import UInt8Array
from image_container import ImageContainerType
from image_tools import ImageSize
from PIL import Image

type FrameInput = Image.Image | ImageContainerType


@dataclass(frozen=True, eq=False)
class VideoFrames:
    """
    Frames of one video as 8-bit RGB pixels, all of one size.

    Attributes
    ----------
    pixels : UInt8Array
        RGB values, shape (T, H, W, 3).

    Raises
    ------
    ValueError
        If ``pixels`` is not a non-empty (T, H, W, 3) array of 8-bit values.
    """

    pixels: UInt8Array

    def __post_init__(self) -> None:
        if self.pixels.ndim != 4 or self.pixels.shape[3] != 3 or self.pixels.dtype != np.uint8:
            raise ValueError(
                f"pixels must be a uint8 array of shape (T, H, W, 3). got {self.pixels.dtype}{self.pixels.shape}"
            )
        if not all(self.pixels.shape[:3]):
            raise ValueError(f"pixels must hold at least one non-empty frame. got shape {self.pixels.shape}")

    @classmethod
    def from_inputs(cls, frames: Sequence[FrameInput]) -> "VideoFrames":
        """
        Convert frames of any image type and channel order to RGB.

        Parameters
        ----------
        frames : Sequence[FrameInput]
            Frames in temporal order.

        Returns
        -------
        VideoFrames
            Stacked RGB frames.

        Raises
        ------
        ValueError
            If there is no frame or the frames differ in size.
        """
        if not frames:
            raise ValueError("a video needs at least one frame.")
        pixels: list[UInt8Array] = [cls.to_rgb_pixels(frame) for frame in frames]
        shapes: set[tuple[int, ...]] = {frame.shape for frame in pixels}
        if len(shapes) != 1:
            raise ValueError(f"every frame must have the same size. got {sorted(shapes)}")
        return cls(pixels=np.stack(pixels))

    @staticmethod
    def to_rgb_pixels(frame: FrameInput) -> UInt8Array:
        """
        Convert one frame to RGB pixels.

        Parameters
        ----------
        frame : FrameInput
            PIL image of any mode or ``image_container`` container of any channel order.

        Returns
        -------
        UInt8Array
            RGB values, shape (H, W, 3).
        """
        image: Image.Image = frame if isinstance(frame, Image.Image) else frame.to_PIL()
        return np.asarray(image if image.mode == "RGB" else image.convert("RGB"), dtype=np.uint8)

    @property
    def image_size(self) -> ImageSize:
        """
        Size of every frame.

        Returns
        -------
        ImageSize
            Frame width and height.
        """
        return ImageSize(width=int(self.pixels.shape[2]), height=int(self.pixels.shape[1]))

    def __len__(self) -> int:
        """
        Count the frames.

        Returns
        -------
        int
            Frame count.
        """
        return int(self.pixels.shape[0])

    def __iter__(self) -> Iterator[UInt8Array]:
        """
        Iterate over the frames.

        Yields
        ------
        UInt8Array
            RGB values of each frame, shape (H, W, 3).
        """
        yield from self.pixels

    def reversed(self) -> "VideoFrames":
        """
        Give the same frames in reverse temporal order.

        Returns
        -------
        VideoFrames
            Frames from last to first, sharing memory with these.
        """
        return VideoFrames(pixels=self.pixels[::-1])
