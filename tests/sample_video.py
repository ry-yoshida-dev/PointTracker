"""Frames of a real video for the tests on released checkpoints."""

from pathlib import Path

import cv2
import numpy as np
from array_type import UInt8Array

from point_tracker import VideoFrames


def sample_video(video_path: Path, frame_size: tuple[int, int], frame_count: int) -> VideoFrames:
    """Read the first ``frame_count`` frames, resized to ``frame_size`` (width, height), as RGB."""
    capture: cv2.VideoCapture = cv2.VideoCapture(str(video_path))
    frames: list[UInt8Array] = []
    while len(frames) < frame_count:
        is_read, frame = capture.read()
        if not is_read:
            break
        frames.append(np.asarray(cv2.cvtColor(cv2.resize(frame, frame_size), cv2.COLOR_BGR2RGB), dtype=np.uint8))
    return VideoFrames(pixels=np.stack(frames))
