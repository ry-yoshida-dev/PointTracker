from dataclasses import dataclass

from .level_size import LevelSize


@dataclass(frozen=True)
class FeatureLevels:
    """
    Resolutions TAPIR encodes frames at: the initial level of the cost volume, then each refinement level.

    Attributes
    ----------
    initial : LevelSize
        Resolution of the initial estimate.
    refinements : tuple[LevelSize, ...]
        Resolution of each refinement level, in order.

    Raises
    ------
    ValueError
        If there is no refinement level.
    """

    initial: LevelSize
    refinements: tuple[LevelSize, ...]

    def __post_init__(self) -> None:
        if not self.refinements:
            raise ValueError("TAPIR needs at least one refinement level.")

    @property
    def distinct(self) -> tuple[LevelSize, ...]:
        """
        Every resolution once, in order of first use.

        Returns
        -------
        tuple[LevelSize, ...]
            Distinct resolutions.
        """
        return tuple(dict.fromkeys((self.initial, *self.refinements)))
