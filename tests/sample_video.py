"""Frames of a real video for the tests on released checkpoints."""

from pathlib import Path

import cv2
import numpy as np
from array_type import UInt8Array
from image_container import ChannelOrder, ImageBatch, ImageContainer, ImageContainerType


def sample_video(video_path: Path, frame_size: tuple[int, int], frame_count: int) -> ImageBatch:
    """Read the first ``frame_count`` frames, resized to ``frame_size`` (width, height), as RGB."""
    capture: cv2.VideoCapture = cv2.VideoCapture(str(video_path))
    frames: list[ImageContainerType] = []
    while len(frames) < frame_count:
        is_read, frame = capture.read()
        if not is_read:
            break
        resized: UInt8Array = np.asarray(cv2.resize(frame, frame_size), dtype=np.uint8)
        frames.append(ImageContainer.register(image=resized, channel_order=ChannelOrder.BGR))
    return ImageBatch.from_inputs(frames)
