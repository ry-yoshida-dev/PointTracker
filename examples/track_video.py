"""
Track points through a video file and write a video of their tracks.

Usage
-----
python examples/track_video.py VIDEO OUTPUT.mp4 --weights cotracker3-scaled-offline --spacing 32
python examples/track_video.py VIDEO OUTPUT.mp4 --weights cotracker3-scaled-online \
    --point 420,310 --point 100,80 --frame 0 --online
python examples/track_video.py VIDEO OUTPUT.mp4 --backend alltracker --weights alltracker \
    --model-size 512x288

Points are a grid of ``--spacing`` pixels, or the ``--point x,y`` given, drawn on ``--frame``. By default the whole
video is loaded and the points are tracked in both directions; ``--online`` tracks frame by frame as they are read
instead, adding the points when ``--frame`` arrives, for checkpoints able to track online.
``--model-size WIDTHxHEIGHT`` sets the size frames are resized to, for the backends that take one.
"""

import argparse
import dataclasses
from pathlib import Path

from array_type import UInt8Array
from image_container import ChannelOrder, ImageContainer, ImageContainerType
from image_tools import ImageSize
from inference_engine import Device, RuntimeSettings
from model_downloader import WeightsSettings
from video_handler import (
    BGRFrame,
    OpenCVVideoReader,
    OpenCVVideoWriter,
    VideoReadParameters,
    VideoWriteParameters,
)

from point_tracker import (
    CoordinatesPointSelector,
    GridPointSelector,
    OnlinePointTracker,
    PointFrame,
    PointSelector,
    PointTrackerSettings,
    PointTracks,
    TrackerBackend,
    TrackerLoader,
    TrackRenderer,
)

COORDINATE_SEPARATOR: str = ","
SIZE_SEPARATOR: str = "x"
DESCRIPTION: str = "Track points through a video file and write a video of their tracks."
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
    parser.add_argument("--online", action="store_true", help="track frame by frame as they are read")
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


def to_container(frame: BGRFrame) -> ImageContainerType:
    """
    Tell a frame of a video reader is BGR.

    Parameters
    ----------
    frame : BGRFrame
        Frame as OpenCV decodes it.

    Returns
    -------
    ImageContainerType
        The frame with its channel order.
    """
    return ImageContainer.register(image=frame, channel_order=ChannelOrder.BGR)


def track_online(
    tracker: OnlinePointTracker, reader: OpenCVVideoReader, selector: PointSelector, frame_index: int
) -> PointTracks:
    """
    Track a video while it is read and gather the settled frames into tracks.

    Parameters
    ----------
    tracker : OnlinePointTracker
        Tracker without frames.
    reader : OpenCVVideoReader
        Reader at the start of the video.
    selector : PointSelector
        Points to add.
    frame_index : int
        Frame the points are added on.

    Returns
    -------
    PointTracks
        Tracks of the points.
    """
    settled: list[PointFrame] = []
    for index, frame in enumerate(reader):
        settled.extend(tracker.track(to_container(frame), selector if index == frame_index else None))
    settled.extend(tracker.finish())
    return PointTracks.from_frames(settled, tracker.query_frame_indices)


def main() -> None:
    """
    Track the video of the command line and write the drawing.
    """
    arguments: argparse.Namespace = parse_arguments()
    size_argument: ImageSize | None = arguments.model_size
    settings: PointTrackerSettings = PointTrackerSettings(
        backend=arguments.backend,
        parameters={} if size_argument is None else {"model_size": dataclasses.asdict(size_argument)},
        weights=WeightsSettings(name=arguments.weights),
        execution=RuntimeSettings(device=arguments.device),
    )
    selector: PointSelector = build_selector(arguments)
    renderer: TrackRenderer = TrackRenderer()
    with OpenCVVideoReader(str(arguments.video), VideoReadParameters(stop_frame=arguments.max_frames)) as reader:
        tracks: PointTracks = (
            track_online(TrackerLoader.load_online(settings), reader, selector, arguments.frame)
            if arguments.online
            else TrackerLoader.load_offline(settings).track(
                [to_container(frame) for frame in reader], {arguments.frame: selector}
            )
        )
        reader.reset()
        parameters: VideoWriteParameters = VideoWriteParameters(fps=reader.metadata.fps or DEFAULT_FPS)
        with OpenCVVideoWriter(str(arguments.output), parameters) as writer:
            for index, frame in enumerate(reader):
                drawing: UInt8Array = renderer.render(to_container(frame), tracks, index)
                drawn: ImageContainerType = ImageContainer.register(image=drawing, channel_order=ChannelOrder.RGB)
                writer.write(drawn.to_array(ChannelOrder.BGR))
    print(f"{len(tracks)} points through {tracks.frame_count} frames written to {arguments.output}")


if __name__ == "__main__":
    main()
