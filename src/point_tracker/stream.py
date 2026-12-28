import numpy as np
import torch
from array_type import BoolArray, Float64Array, Int64Array
from image_container import ImageBatch, ImageInput
from image_tools import ImageSize

from .backends import StreamTracker, TrackEstimate
from .queries import PointSelector
from .results import PointFrame


class TrackingStream:
    """
    Points tracked through frames that arrive one by one, e.g. from a camera.

    Each frame is given to ``push`` with the points queried on it. A model may need later frames before it settles
    the positions on a frame (CoTracker3 settles frames in steps of half its window), so ``push`` returns the frames
    settled by the new frame, possibly none, and ``finish`` the remaining ones at the end of the stream. A settled
    frame holds every point added up to the newest frame; points queried after it have no position on it.
    """

    def __init__(self, tracker: StreamTracker, visibility_threshold: float) -> None:
        """
        Open a stream on the tracker of a model.

        Parameters
        ----------
        tracker : StreamTracker
            Tracks the points on the frames of this stream, as the model does.
        visibility_threshold : float
            Score from which a point counts as visible.
        """
        self._tracker: StreamTracker = tracker
        self._visibility_threshold: float = visibility_threshold
        self._image_size: ImageSize | None = None
        self._frame_count: int = 0
        self._point_ids: list[int] = []
        self._query_frame_indices: list[int] = []
        self._is_finished: bool = False

    @property
    def frame_count(self) -> int:
        """
        Number of frames pushed so far; also the index the next frame gets.

        Returns
        -------
        int
            Frame count.
        """
        return self._frame_count

    @property
    def image_size(self) -> ImageSize | None:
        """
        Size of the frames.

        Returns
        -------
        ImageSize | None
            Frame size; ``None`` before the first frame.
        """
        return self._image_size

    @property
    def point_ids(self) -> Int64Array:
        """
        Identifiers of the points, in the order they were added.

        Returns
        -------
        Int64Array
            Point identifiers, shape (N,).
        """
        return np.array(self._point_ids, dtype=np.int64)

    @property
    def query_frame_indices(self) -> Int64Array:
        """
        Frame each point was queried on, in the order of ``point_ids``.

        Returns
        -------
        Int64Array
            Query frame indices, shape (N,).
        """
        return np.array(self._query_frame_indices, dtype=np.int64)

    @property
    def is_finished(self) -> bool:
        """
        Whether ``finish`` ended the stream.

        Returns
        -------
        bool
            True once finished.
        """
        return self._is_finished

    def push(self, frame: ImageInput, selector: PointSelector | None = None) -> tuple[PointFrame, ...]:
        """
        Track the points on the next frame, optionally adding points queried on it.

        Parameters
        ----------
        frame : ImageInput
            Next frame.
        selector : PointSelector | None, optional
            Points to start tracking from this frame.

        Returns
        -------
        tuple[PointFrame, ...]
            Frames settled by this frame, in order; empty while the model waits for more frames.

        Raises
        ------
        ValueError
            If the stream is finished, the frame size differs from the previous frames or the selector does not fit.
        """
        if self._is_finished:
            raise ValueError("the stream is finished.")
        image: ImageBatch = ImageBatch.from_inputs([frame], device=torch.device("cpu"))
        frame_size: ImageSize = ImageSize(width=image.sizes.item(0, 0), height=image.sizes.item(0, 1))
        if self._image_size is not None and frame_size != self._image_size:
            raise ValueError(
                f"stream frames must be {self._image_size.width}x{self._image_size.height}. "
                + f"got {frame_size.width}x{frame_size.height}"
            )
        coordinates: Float64Array = np.zeros((0, 2)) if selector is None else selector.resolve(frame_size)
        estimate: TrackEstimate = self._tracker.push(image, coordinates)
        self._image_size = frame_size
        first_id: int = len(self._point_ids)
        self._point_ids.extend(range(first_id, first_id + len(coordinates)))
        self._query_frame_indices.extend([self._frame_count] * len(coordinates))
        self._frame_count += 1
        return self._frames_of(estimate, frame_size)

    def finish(self) -> tuple[PointFrame, ...]:
        """
        End the stream and settle the frames still waiting for later frames.

        Returns
        -------
        tuple[PointFrame, ...]
            Remaining frames, in order.

        Raises
        ------
        ValueError
            If the stream is already finished.
        """
        if self._is_finished:
            raise ValueError("the stream is finished.")
        self._is_finished = True
        if self._image_size is None:
            return ()
        return self._frames_of(self._tracker.finish(), self._image_size)

    def _frames_of(self, estimate: TrackEstimate, image_size: ImageSize) -> tuple[PointFrame, ...]:
        if not estimate.frame_count:
            return ()
        point_ids: Int64Array = np.array(self._point_ids[: estimate.point_count], dtype=np.int64)
        is_visible: BoolArray = estimate.is_visible(self._visibility_threshold)
        return tuple(
            PointFrame(
                frame_index=estimate.first_frame_index + offset,
                point_ids=point_ids,
                coordinates=estimate.coordinates[offset].astype(np.float64, copy=False),
                visibility_scores=estimate.visibility_scores[offset].astype(np.float64, copy=False),
                is_visible=is_visible[offset],
                image_size=image_size,
            )
            for offset in range(estimate.frame_count)
        )
