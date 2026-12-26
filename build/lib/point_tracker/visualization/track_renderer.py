from dataclasses import dataclass, field

import cv2
import numpy as np
from array_type import BoolArray, Float64Array, UInt8Array
from color import ID2IntColor
from numpy.typing import NDArray

from ..frames import FrameInput, VideoFrames
from ..result import PointTracks


@dataclass(frozen=True, kw_only=True)
class TrackRenderer:
    """
    Draws tracked points and their recent trails over the frames of a video.

    Each point keeps the color a renderer first gives its identifier, across frames and videos drawn by that
    renderer; colors are drawn at random, so other renderers give other colors. Occluded points are drawn as hollow
    circles when ``is_occluded_drawn`` holds; a trail joins the positions of the last frames where the point was
    visible.

    Attributes
    ----------
    point_radius : int
        Radius of the point markers in pixels.
    trail_length : int
        Number of past frames the trail of each point spans; 0 draws no trail.
    line_thickness : int
        Thickness of trails and hollow markers in pixels.
    is_occluded_drawn : bool
        Whether points that are tracked but not visible are drawn.

    Raises
    ------
    ValueError
        If a size is negative or the radius and thickness are not positive.
    """

    point_radius: int = 3
    trail_length: int = 10
    line_thickness: int = 1
    is_occluded_drawn: bool = False
    _colors: ID2IntColor = field(default_factory=ID2IntColor, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.point_radius <= 0 or self.line_thickness <= 0:
            raise ValueError(
                f"point_radius and line_thickness must be positive. got {self.point_radius}, {self.line_thickness}"
            )
        if self.trail_length < 0:
            raise ValueError(f"trail_length must not be negative. got {self.trail_length}")

    def render(self, frame: FrameInput, tracks: PointTracks, frame_index: int) -> UInt8Array:
        """
        Draw the points of one frame and their trails.

        Parameters
        ----------
        frame : FrameInput
            Frame to draw on; it is not modified.
        tracks : PointTracks
            Tracks containing the frame.
        frame_index : int
            Index of the frame in ``tracks``.

        Returns
        -------
        UInt8Array
            RGB drawing, shape (H, W, 3).

        Raises
        ------
        IndexError
            If the frame index is out of range.
        ValueError
            If the frame size differs from the size of the tracks.
        """
        if not 0 <= frame_index < tracks.frame_count:
            raise IndexError(f"frame_index must be in [0, {tracks.frame_count}). got {frame_index}")
        canvas: UInt8Array = VideoFrames.to_rgb_pixels(frame).copy()
        if (canvas.shape[1], canvas.shape[0]) != (tracks.image_size.width, tracks.image_size.height):
            raise ValueError(
                f"the frame must be {tracks.image_size.width}x{tracks.image_size.height}. "
                + f"got {canvas.shape[1]}x{canvas.shape[0]}"
            )
        first: int = max(0, frame_index - self.trail_length)
        for column, point_id in enumerate(tracks.point_ids):
            color: tuple[int, int, int] = self._color(int(point_id))
            self._draw_trail(
                canvas,
                tracks.coordinates[first : frame_index + 1, column],
                tracks.is_visible[first : frame_index + 1, column],
                color,
            )
            self._draw_marker(
                canvas, tracks.coordinates[frame_index, column], bool(tracks.is_visible[frame_index, column]), color
            )
        return canvas

    def _color(self, point_id: int) -> tuple[int, int, int]:
        red, green, blue = self._colors.get_rgb_int_color(str(point_id))
        return (int(red), int(green), int(blue))

    def _draw_trail(
        self, canvas: UInt8Array, coordinates: Float64Array, is_visible: BoolArray, color: tuple[int, int, int]
    ) -> None:
        visible: Float64Array = coordinates[is_visible]
        if len(visible) < 2:
            return
        polyline: NDArray[np.int32] = np.rint(visible).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(
            canvas, [polyline], isClosed=False, color=color, thickness=self.line_thickness, lineType=cv2.LINE_AA
        )

    def _draw_marker(
        self, canvas: UInt8Array, coordinates: Float64Array, is_visible: bool, color: tuple[int, int, int]
    ) -> None:
        if bool(np.isnan(coordinates).any()) or not (is_visible or self.is_occluded_drawn):
            return
        center: tuple[int, int] = (int(round(float(coordinates[0]))), int(round(float(coordinates[1]))))
        thickness: int = cv2.FILLED if is_visible else self.line_thickness
        cv2.circle(canvas, center, self.point_radius, color, thickness=thickness, lineType=cv2.LINE_AA)
