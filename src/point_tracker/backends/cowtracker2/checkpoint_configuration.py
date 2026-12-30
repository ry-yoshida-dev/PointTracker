from dataclasses import dataclass


@dataclass(frozen=True)
class CowTracker2CheckpointConfiguration:
    """
    What the tracking logic around the CoWTracker2 models needs of a checkpoint, saved with its exports.

    Attributes
    ----------
    model_height : int
        Height in pixels frames are resized to, fixed by the checkpoint.
    model_width : int
        Width in pixels frames are resized to, fixed by the checkpoint.

    Raises
    ------
    ValueError
        If a size is not positive.
    """

    model_height: int
    model_width: int

    def __post_init__(self) -> None:
        if min(self.model_height, self.model_width) <= 0:
            raise ValueError(f"every size of the configuration must be positive. got {self}")
