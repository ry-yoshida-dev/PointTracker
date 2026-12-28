from dataclasses import dataclass
from typing import ClassVar

from image_tools import ImageSize


@dataclass(frozen=True)
class TapirCheckpointConfiguration:
    """
    What the tracking logic around the TAPIR models needs of a checkpoint, saved with its exports.

    The feature levels follow from the model size as the authors define them (``TapirConfig.for_video_size``). The
    released checkpoints were trained at 256x256 and refine 4 times per level by default.

    Attributes
    ----------
    model_height : int
        Height in pixels frames are resized to.
    model_width : int
        Width in pixels frames are resized to.
    iteration_count : int
        Refinement iterations per feature level, fixed in the exported models.

    Raises
    ------
    ValueError
        If a size or the iteration count is not positive.
    """

    DEFAULT_MODEL_SIZE: ClassVar[ImageSize] = ImageSize(width=256, height=256)
    DEFAULT_ITERATION_COUNT: ClassVar[int] = 4

    model_height: int
    model_width: int
    iteration_count: int

    def __post_init__(self) -> None:
        if self.model_height <= 0 or self.model_width <= 0:
            raise ValueError(f"the model size must be positive. got {self.model_width}x{self.model_height}")
        if self.iteration_count <= 0:
            raise ValueError(f"iteration_count must be positive. got {self.iteration_count}")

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
