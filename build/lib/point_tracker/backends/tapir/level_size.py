from dataclasses import dataclass


@dataclass(frozen=True)
class LevelSize:
    """
    Resolution of one TAPIR feature level, naming the graphs exported for it.

    Attributes
    ----------
    height : int
        Height in pixels.
    width : int
        Width in pixels.
    """

    height: int
    width: int

    @property
    def suffix(self) -> str:
        """
        Suffix of the roles of graphs exported at this resolution.

        Returns
        -------
        str
            ``<height>x<width>``.
        """
        return f"{self.height}x{self.width}"
