from dataclasses import dataclass


@dataclass(frozen=True, kw_only=True)
class TrackOnParameters:
    """
    What only Track-On needs: the ``parameters`` section of settings with ``backend`` ``track_on``.

    Attributes
    ----------
    backbone_file : str | None
        Local ``model.safetensors`` of ``facebook/dinov3-vits16plus-pretrain-lvd1689m``, the DINOv3 backbone Track-On
        checkpoints leave out. None takes the one the catalog declares with the checkpoint; a checkpoint outside the
        catalog needs a file here. A file given here is used even when the catalog declares one. Exports hold the
        backbone, so tracking with one ignores this.
    support_grid_size : int
        Side of the regular grid of extra points tracked from the first frame of the video on next to the queried
        points, as context for them; 0 tracks the queried points alone. The authors use 20, i.e. 400 points.
    memory_size : int | None
        Past frames every point remembers; None takes the 72 the authors use for inference, or the size fixed in an
        export.

    Raises
    ------
    ValueError
        If ``backbone_file`` is blank, ``support_grid_size`` is negative or ``memory_size`` is not positive.
    """

    backbone_file: str | None = None
    support_grid_size: int = 20
    memory_size: int | None = None

    def __post_init__(self) -> None:
        if self.backbone_file is not None and not self.backbone_file.strip():
            raise ValueError("backbone_file must not be blank; use None for the backbone of the catalog.")
        if self.support_grid_size < 0:
            raise ValueError(f"support_grid_size must not be negative. got {self.support_grid_size}")
        if self.memory_size is not None and self.memory_size <= 0:
            raise ValueError(f"memory_size must be positive. got {self.memory_size}")
