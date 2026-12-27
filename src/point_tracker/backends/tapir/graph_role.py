from enum import StrEnum

from image_size import ImageSize


class TapirGraphRole(StrEnum):
    """
    Graphs a TAPIR checkpoint is split into.

    Those taking feature grids of a fixed size come once per feature level resolution, so exports record them under a
    name suffixed with it (``at``).

    Attributes
    ----------
    ENCODER : str
        Frames to features, once per resolution.
    QUERY_SAMPLER : str
        Features of the queries on their frames, once per resolution.
    INITIAL_ESTIMATOR : str
        Initial tracks from the cost volume of the initial level.
    TRACK_REFINER : str
        Refinement of tracks on one level, once per resolution.
    """

    ENCODER = "encoder"
    QUERY_SAMPLER = "query_sampler"
    INITIAL_ESTIMATOR = "initial_estimator"
    TRACK_REFINER = "track_refiner"

    def at(self, size: ImageSize) -> str:
        """
        Name of the graph of this role taking one resolution.

        Parameters
        ----------
        size : ImageSize
            Level resolution.

        Returns
        -------
        str
            ``<role>_<height>x<width>``.
        """
        return f"{self}_{size.height}x{size.width}"
