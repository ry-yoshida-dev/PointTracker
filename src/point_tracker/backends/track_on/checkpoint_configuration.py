from dataclasses import dataclass
from typing import ClassVar

from image_tools import ImageSize


@dataclass(frozen=True)
class TrackOnCheckpointConfiguration:
    """
    What the tracking logic around the Track-On models needs of a checkpoint, saved with its exports.

    Attributes
    ----------
    model_height : int
        Height in pixels frames are resized to, fixed by the checkpoint.
    model_width : int
        Width in pixels frames are resized to, fixed by the checkpoint.
    memory_size : int
        Past frames every point remembers.

    Raises
    ------
    ValueError
        If a size is not positive.
    """

    DEFAULT_MEMORY_SIZE: ClassVar[int] = 72

    model_height: int
    model_width: int
    memory_size: int

    def __post_init__(self) -> None:
        if min(self.model_height, self.model_width, self.memory_size) <= 0:
            raise ValueError(f"every size of the configuration must be positive. got {self}")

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
