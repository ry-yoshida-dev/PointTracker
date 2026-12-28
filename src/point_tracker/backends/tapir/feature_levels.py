from dataclasses import dataclass

from image_tools import ImageSize


@dataclass(frozen=True)
class TapirFeatureLevels:
    """
    Resolutions TAPIR encodes frames at: the initial level of the cost volume, then each refinement level.

    Attributes
    ----------
    initial : ImageSize
        Resolution of the initial estimate.
    refinements : tuple[ImageSize, ...]
        Resolution of each refinement level, in order.

    Raises
    ------
    ValueError
        If there is no refinement level.
    """

    initial: ImageSize
    refinements: tuple[ImageSize, ...]

    def __post_init__(self) -> None:
        if not self.refinements:
            raise ValueError("TAPIR needs at least one refinement level.")

    @property
    def distinct(self) -> tuple[ImageSize, ...]:
        """
        Every resolution once, in order of first use.

        Returns
        -------
        tuple[ImageSize, ...]
            Distinct resolutions.
        """
        return tuple(dict.fromkeys((self.initial, *self.refinements)))
