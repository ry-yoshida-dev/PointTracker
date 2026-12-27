from dataclasses import dataclass
from typing import ClassVar

from image_size import ImageSize


@dataclass(frozen=True)
class TapNextCheckpointConfiguration:
    """
    What the tracking logic around the TAPNext graphs needs of a checkpoint, saved with its exports.

    BootsTAPNext and TAPNext++ run at 256x256 by default; the TAPNext++ 512 checkpoint needs a 512x512 model size,
    which its checkpoint does not record. A point counts as visible from a score of 0.5, i.e. a positive visibility
    logit.

    Attributes
    ----------
    model_height : int
        Height in pixels frames are resized to.
    model_width : int
        Width in pixels frames are resized to.
    coordinate_height : int
        Height of the pixel space of query points and tracks, the training size whatever the model size.
    coordinate_width : int
        Width of the pixel space of query points and tracks.
    patch_count : int
        Video tokens of a frame.
    depth : int
        Recurrent blocks of the network.
    convolution_history : int
        Past inputs each temporal convolution keeps.
    lru_width : int
        Width of the recurrent state.

    Raises
    ------
    ValueError
        If a size or count is not positive.
    """

    DEFAULT_MODEL_SIZE: ClassVar[ImageSize] = ImageSize(width=256, height=256)
    VISIBILITY_THRESHOLD: ClassVar[float] = 0.5

    model_height: int
    model_width: int
    coordinate_height: int
    coordinate_width: int
    patch_count: int
    depth: int
    convolution_history: int
    lru_width: int

    def __post_init__(self) -> None:
        values: tuple[int, ...] = (
            self.model_height,
            self.model_width,
            self.coordinate_height,
            self.coordinate_width,
            self.patch_count,
            self.depth,
            self.convolution_history,
            self.lru_width,
        )
        if min(values) <= 0:
            raise ValueError(f"every size and count of the configuration must be positive. got {self}")

    @property
    def model_size(self) -> ImageSize:
        """
        Size frames are resized to.

        Returns
        -------
        ImageSize
            ``model_width`` x ``model_height``.
        """
        return ImageSize(width=self.model_width, height=self.model_height)

    @property
    def coordinate_size(self) -> ImageSize:
        """
        Size of the pixel space of query points and tracks.

        Returns
        -------
        ImageSize
            ``coordinate_width`` x ``coordinate_height``.
        """
        return ImageSize(width=self.coordinate_width, height=self.coordinate_height)
