from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from array_type import Float64Array
from image_tools import ImageSize


@dataclass(frozen=True)
class CoTracker3CheckpointConfiguration:
    """
    What the tracking logic around the CoTracker3 models needs of a checkpoint, saved with its exports.

    Attributes
    ----------
    window_frame_count : int
        Frames the model attends to at once: 60 for the offline checkpoint, which takes a whole video in one window
        of any length, 16 for the online checkpoint, which slides over the video by half a window.
    model_height : int
        Height in pixels frames are resized to.
    model_width : int
        Width in pixels frames are resized to.
    iteration_count : int
        Refinement iterations of the window refiner, fixed in its export.

    Raises
    ------
    ValueError
        If the window has fewer than 2 frames, the model fewer than 2 pixels per side or the iteration count is not
        positive.
    """

    OFFLINE_WINDOW_FRAME_COUNT: ClassVar[int] = 60
    SUPPORT_GRID_MARGIN_FRACTION: ClassVar[float] = 1.0 / 64.0

    window_frame_count: int
    model_height: int
    model_width: int
    iteration_count: int

    def __post_init__(self) -> None:
        if self.window_frame_count < 2 or self.model_height <= 1 or self.model_width <= 1:
            raise ValueError(
                f"the window needs 2 frames and the model 2 pixels per side. got {self.window_frame_count} frames, "
                + f"{self.model_width}x{self.model_height}"
            )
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

    @property
    def is_online(self) -> bool:
        """
        Whether the checkpoint slides over videos by half a window, so it can track online.

        A checkpoint records no mode, only the length of its time embedding: the released offline checkpoint has 60
        frames, so any other length is taken for an online checkpoint, as in the authors' code.

        Returns
        -------
        bool
            True unless the window has 60 frames.
        """
        return self.window_frame_count != self.OFFLINE_WINDOW_FRAME_COUNT

    @property
    def window_step(self) -> int:
        """
        Frames a sliding window moves by.

        Returns
        -------
        int
            Half the window.
        """
        return self.window_frame_count // 2

    def support_points(self, grid_size: int) -> Float64Array:
        """
        Lay out the regular grid of context points tracked on the first frame next to the queried points.

        Tracking points jointly lets the model use their motion as context; the grid gives every query that context.
        Points span the model frame with a margin of 1/64 of its width, row by row.

        Parameters
        ----------
        grid_size : int
            Points per side; 0 gives none.

        Returns
        -------
        Float64Array
            ``(x, y)`` model coordinates, shape (grid_size * grid_size, 2).
        """
        if grid_size == 0:
            return np.zeros((0, 2))
        if grid_size == 1:
            return np.array([[self.model_width / 2.0, self.model_height / 2.0]])
        margin: float = self.model_width * self.SUPPORT_GRID_MARGIN_FRACTION
        xs: Float64Array = np.linspace(margin, self.model_width - margin, grid_size)
        ys: Float64Array = np.linspace(margin, self.model_height - margin, grid_size)
        grid_x, grid_y = np.meshgrid(xs, ys, indexing="xy")
        return np.stack([grid_x.ravel(), grid_y.ravel()], axis=1)
