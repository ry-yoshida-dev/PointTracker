from dataclasses import dataclass, field

import numpy as np

from ...array_types import FloatArray
from .anchor_run import AnchorRun


@dataclass(eq=False)
class RunSlot:
    """
    An anchor run of a stream, with its place in the stream and the estimates waiting for other runs.

    Attributes
    ----------
    run : AnchorRun
        The run.
    anchor_frame : int
        Stream index of the run's anchor frame.
    coordinates : dict[int, FloatArray]
        Settled ``(x, y)`` padded model coordinates of the run's points, shape (M, 2), by stream frame.
    scores : dict[int, FloatArray]
        Settled visibility scores of the run's points, shape (M,), by stream frame.
    """

    run: AnchorRun
    anchor_frame: int
    coordinates: dict[int, FloatArray] = field(default_factory=lambda: dict[int, FloatArray]())
    scores: dict[int, FloatArray] = field(default_factory=lambda: dict[int, FloatArray]())

    @property
    def settled_until(self) -> int:
        """
        Stream index after the last frame the run has settled.

        Returns
        -------
        int
            Anchor frame plus the run's settled frames.
        """
        return self.anchor_frame + self.run.settled_count

    def store(self, first_frame: int, coordinates: FloatArray, scores: FloatArray) -> None:
        """
        Keep estimates of the run until every run has settled their frames.

        Parameters
        ----------
        first_frame : int
            Frame of the first estimate, counted from the anchor frame.
        coordinates : FloatArray
            ``(x, y)`` padded model coordinates, shape (F, M, 2).
        scores : FloatArray
            Visibility scores, shape (F, M).
        """
        for offset in range(coordinates.shape[0]):
            frame: int = self.anchor_frame + first_frame + offset
            self.coordinates[frame] = coordinates[offset]
            self.scores[frame] = scores[offset]

    def take(self, frame: int) -> tuple[FloatArray, FloatArray]:
        """
        Remove the estimates of a frame.

        Parameters
        ----------
        frame : int
            Stream frame.

        Returns
        -------
        tuple[FloatArray, FloatArray]
            Coordinates (M, 2) and scores (M,); untracked before the anchor frame.
        """
        if frame < self.anchor_frame:
            return np.full((self.run.point_count, 2), np.nan), np.zeros(self.run.point_count)
        return self.coordinates.pop(frame), self.scores.pop(frame)
