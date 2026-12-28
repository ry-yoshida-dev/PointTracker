from dataclasses import dataclass, field

import numpy as np
from array_type import BoolArray, Float64Array, Int64Array, UInt8Array
from color import IdColorAssigner, RgbIntType
from image_container import ImageInput, PILImageContainer
from image_drawing import Canvas, ChannelOrder, LineStyle, OpenCVDrawer, PointStyle

from ..results import PointTracks


@dataclass(frozen=True, kw_only=True)
class TrackRenderer:
    """
    Draws tracked points and their recent trails over the frames of a video.

    Each point keeps the color a renderer first gives its identifier, across frames and videos drawn by that
    renderer; colors are drawn at random, so other renderers give other colors. Occluded points are drawn as hollow
    circles when ``is_occluded_drawn`` holds; a trail joins the positions of the last frames where the point was
    visible. Markers are drawn over every trail.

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
    _colors: IdColorAssigner = field(default_factory=IdColorAssigner, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.point_radius <= 0 or self.line_thickness <= 0:
            raise ValueError(
                f"point_radius and line_thickness must be positive. got {self.point_radius}, {self.line_thickness}"
            )
        if self.trail_length < 0:
            raise ValueError(f"trail_length must not be negative. got {self.trail_length}")

    def render(self, frame: ImageInput, tracks: PointTracks, frame_index: int) -> UInt8Array:
        """
        Draw the points of one frame and their trails.

        Parameters
        ----------
        frame : ImageInput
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
        pixels: UInt8Array = np.asarray(PILImageContainer.from_input(frame).value, dtype=np.uint8)
        if (pixels.shape[1], pixels.shape[0]) != (tracks.image_size.width, tracks.image_size.height):
            raise ValueError(
                f"the frame must be {tracks.image_size.width}x{tracks.image_size.height}. "
                + f"got {pixels.shape[1]}x{pixels.shape[0]}"
            )
        first: int = max(0, frame_index - self.trail_length)
        coordinates: Float64Array = np.rint(tracks.coordinates[first : frame_index + 1])
        is_visible: BoolArray = tracks.is_visible[first : frame_index + 1]
        colors: UInt8Array = self._point_colors(tracks.point_ids)
        # A trail of one position would be drawn as a dot.
        trailed: Int64Array = np.flatnonzero(is_visible.sum(axis=0) >= 2)
        canvas: Canvas[UInt8Array] = Canvas.open(pixels, channel_order=ChannelOrder.RGB, drawer=OpenCVDrawer())
        canvas.draw_polylines(
            [coordinates[is_visible[:, column], column] for column in trailed],
            LineStyle(thickness=self.line_thickness),
            colors=colors[trailed],
        )
        is_visible_now: BoolArray = is_visible[-1]
        if self.is_occluded_drawn:
            canvas.draw_points(
                coordinates[-1][~is_visible_now],
                PointStyle(radius=float(self.point_radius), is_filled=False, thickness=self.line_thickness),
                colors=colors[~is_visible_now],
            )
        canvas.draw_points(
            coordinates[-1][is_visible_now],
            PointStyle(radius=float(self.point_radius)),
            colors=colors[is_visible_now],
        )
        return canvas.render()

    def _point_colors(self, point_ids: Int64Array) -> UInt8Array:
        colors: list[RgbIntType] = [self._colors.get_rgb_int_color(str(point_id)) for point_id in point_ids]
        return np.array(colors, dtype=np.uint8).reshape(-1, 3)
