from dataclasses import dataclass

from image_tools import ImageSize


@dataclass(frozen=True, kw_only=True)
class RequestedModelSize:
    """
    Size the parameters ask a model to resize frames to; without one, the model or export runs at its own.

    Attributes
    ----------
    width : int | None
        Width in pixels, given together with ``height``.
    height : int | None
        Height in pixels.

    Raises
    ------
    ValueError
        If only one side is given, or a side is not positive.
    """

    width: int | None = None
    height: int | None = None

    def __post_init__(self) -> None:
        if (self.width is None) is not (self.height is None):
            raise ValueError(f"a model size needs both width and height. got {self.width} and {self.height}")
        if self.width is not None and self.width <= 0 or self.height is not None and self.height <= 0:
            raise ValueError(f"a model size must be positive. got {self.width}x{self.height}")

    @property
    def size(self) -> ImageSize | None:
        """
        The requested size.

        Returns
        -------
        ImageSize | None
            The size, or None when none is requested.
        """
        if self.width is None or self.height is None:
            return None
        return ImageSize(width=self.width, height=self.height)
