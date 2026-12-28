"""
Track points through a video file and write a video of their tracks.

Usage
-----
python examples/track_video.py VIDEO OUTPUT.mp4 --weights cotracker3-scaled-offline --spacing 32
python examples/track_video.py VIDEO OUTPUT.mp4 --weights cotracker3-scaled-online \
    --point 420,310 --point 100,80 --frame 0 --stream
python examples/track_video.py VIDEO OUTPUT.mp4 --backend alltracker --weights alltracker \
    --model-size 512x288

Points are a grid of ``--spacing`` pixels, or the ``--point x,y`` given, drawn on ``--frame``. By default the whole
video is loaded and the points are tracked in both directions; ``--stream`` feeds the frames one by one instead,
adding the points when ``--frame`` arrives, for checkpoints able to stream. ``--model-size WIDTHxHEIGHT`` sets the
size frames are resized to, for the backends that take one.
"""

import argparse
import dataclasses
from pathlib import Path

import cv2
import numpy as np
from array_type import UInt8Array
from image_container import ChannelOrder, ImageContainer, ImageContainerType
from image_tools import ImageSize
from inference_engine import Device, RuntimeSettings
from model_downloader import WeightsSettings

from point_tracker import (
    CoordinatesPointSelector,
    GridPointSelector,
    PointFrame,
    PointSelector,
    PointTracker,
    PointTrackerSettings,
    PointTracks,
    TrackerBackend,
    TrackerLoader,
    TrackingStream,
    TrackRenderer,
)

COORDINATE_SEPARATOR: str = ","
SIZE_SEPARATOR: str = "x"
DESCRIPTION: str = "Track points through a video file and write a video of their tracks."
VIDEO_CODEC: str = "mp4v"
# Frame rate of the drawing when the video does not give one.
DEFAULT_FPS: float = 30.0


def parse_arguments() -> argparse.Namespace:
    """
    Read the command line.

    Returns
    -------
    argparse.Namespace
        Parsed arguments.
    """
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=DESCRIPTION)
    parser.add_argument("video", type=Path, help="video to track")
    parser.add_argument("output", type=Path, help="mp4 file to write")
    parser.add_argument("--backend", type=TrackerBackend, default=TrackerBackend.COTRACKER3, help="tracking backend")
    parser.add_argument("--weights", required=True, help="name in TRACKER_WEIGHTS, or a file, local or on the Hub")
    parser.add_argument("--device", type=Device, default=Device.AUTO, help="device to run on")
    parser.add_argument("--spacing", type=float, default=32.0, help="grid spacing in pixels when no --point is given")
    parser.add_argument("--point", action="append", default=[], help="x,y of a point to track; repeatable")
    parser.add_argument("--frame", type=int, default=0, help="frame the points are drawn on")
    parser.add_argument("--max-frames", type=int, default=None, help="frames to read at most")
    parser.add_argument("--stream", action="store_true", help="feed frames one by one")
    parser.add_argument("--model-size", type=parse_size, default=None, help="WIDTHxHEIGHT frames are resized to")
    return parser.parse_args()


def parse_size(text: str) -> ImageSize:
    """
    Read a size written as ``WIDTHxHEIGHT``.

    Parameters
    ----------
    text : str
        The size, e.g. ``512x288``.

    Returns
    -------
    ImageSize
        The size.
    """
    width, height = text.split(SIZE_SEPARATOR)
    return ImageSize(width=int(width), height=int(height))


def build_selector(arguments: argparse.Namespace) -> PointSelector:
    """
    Build the selector of the command line.

    Parameters
    ----------
    arguments : argparse.Namespace
        Parsed arguments.

    Returns
    -------
    PointSelector
        The given points, or a grid.
    """
    if not arguments.point:
        return GridPointSelector.with_spacing(arguments.spacing)
    coordinates: list[tuple[float, float]] = []
    for text in arguments.point:
        x_text, y_text = text.split(COORDINATE_SEPARATOR)
        coordinates.append((float(x_text), float(y_text)))
    return CoordinatesPointSelector.from_coordinates(coordinates)


def read_frames(path: Path, max_frames: int | None) -> tuple[list[ImageContainerType], float]:
    """
    Read the frames of a video.

    Parameters
    ----------
    path : Path
        Video file.
    max_frames : int | None
        Frames to read at most; None reads all.

    Returns
    -------
    tuple[list[ImageContainerType], float]
        Frames and frame rate; ``DEFAULT_FPS`` when the video gives none.

    Raises
    ------
    FileNotFoundError
        If the video cannot be opened.
    """
    capture: cv2.VideoCapture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise FileNotFoundError(f"cannot open {path}")
    frames: list[ImageContainerType] = []
    while max_frames is None or len(frames) < max_frames:
        is_read, frame = capture.read()
        if not is_read:
            break
        frames.append(ImageContainer.register(image=np.asarray(frame, dtype=np.uint8), channel_order=ChannelOrder.BGR))
    fps: float = float(capture.get(cv2.CAP_PROP_FPS)) or DEFAULT_FPS
    capture.release()
    return frames, fps


def track_stream(
    tracker: PointTracker, frames: list[ImageContainerType], selector: PointSelector, frame: int
) -> PointTracks:
    """
    Track a video as a stream and gather the settled frames into tracks.

    Parameters
    ----------
    tracker : PointTracker
        Tracker able to stream.
    frames : list[ImageContainerType]
        Frames of the video.
    selector : PointSelector
        Points to add.
    frame : int
        Frame the points are added on.

    Returns
    -------
    PointTracks
        Tracks of the points.
    """
    stream: TrackingStream = tracker.start_stream()
    settled: list[PointFrame] = []
    for index, image in enumerate(frames):
        settled.extend(stream.push(image, selector if index == frame else None))
    settled.extend(stream.finish())
    return PointTracks.from_frames(settled, stream.query_frame_indices)


def main() -> None:
    """
    Track the video of the command line and write the drawing.
    """
    arguments: argparse.Namespace = parse_arguments()
    frames, fps = read_frames(arguments.video, arguments.max_frames)
    size_argument: ImageSize | None = arguments.model_size
    parameters: dict[str, object | None] = (
        {} if size_argument is None else {"model_size": dataclasses.asdict(size_argument)}
    )
    tracker: PointTracker = TrackerLoader.load(
        PointTrackerSettings(
            backend=arguments.backend,
            parameters=parameters,
            weights=WeightsSettings(name=arguments.weights),
            execution=RuntimeSettings(device=arguments.device),
        )
    )
    selector: PointSelector = build_selector(arguments)
    tracks: PointTracks = (
        track_stream(tracker, frames, selector, arguments.frame)
        if arguments.stream
        else tracker.track(frames, selector, frame_index=arguments.frame)
    )
    renderer: TrackRenderer = TrackRenderer()
    size: tuple[int, int] = (tracks.image_size.width, tracks.image_size.height)
    writer: cv2.VideoWriter = cv2.VideoWriter(str(arguments.output), cv2.VideoWriter.fourcc(*VIDEO_CODEC), fps, size)
    for index, image in enumerate(frames):
        drawing: UInt8Array = renderer.render(image, tracks, index)
        writer.write(ImageContainer.register(image=drawing, channel_order=ChannelOrder.RGB).to_array(ChannelOrder.BGR))
    writer.release()
    print(f"{len(tracks)} points through {tracks.frame_count} frames written to {arguments.output}")


if __name__ == "__main__":
    main()
