from dataclasses import dataclass

from ...image_size import ImageSize


@dataclass(frozen=True)
class CausalTapirConfiguration:
    """
    What the tracking logic around the causal TAPIR graphs needs of a checkpoint, saved with its exports.

    Attributes
    ----------
    model_height : int
        Height in pixels frames are resized to.
    model_width : int
        Width in pixels frames are resized to.
    iteration_count : int
        Refinement iterations per feature level, fixed in the exported graphs.
    refinement_step_count : int
        Refinement iterations over every level, each keeping its own causal history.
    block_count : int
        Blocks of the refinement mixer.
    hidden_dimension : int
        Width of the refinement mixer.

    Raises
    ------
    ValueError
        If a value is not positive.
    """

    model_height: int
    model_width: int
    iteration_count: int
    refinement_step_count: int
    block_count: int
    hidden_dimension: int

    def __post_init__(self) -> None:
        values: tuple[int, ...] = (
            self.model_height,
            self.model_width,
            self.iteration_count,
            self.refinement_step_count,
            self.block_count,
            self.hidden_dimension,
        )
        if min(values) <= 0:
            raise ValueError(f"every value of the configuration must be positive. got {self}")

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
