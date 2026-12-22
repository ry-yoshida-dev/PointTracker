from dataclasses import dataclass


@dataclass(frozen=True)
class ImageSize:
    """
    Pixel size of a video frame.

    Attributes
    ----------
    width : int
        Frame width in pixels.
    height : int
        Frame height in pixels.

    Raises
    ------
    ValueError
        If the width or height is not positive.
    """

    width: int
    height: int

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise ValueError(f"width and height must be positive. got ({self.width}, {self.height})")
