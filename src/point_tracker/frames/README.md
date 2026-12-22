# frames

## Overview

Frames given to trackers: any PIL image or `image_container` container, converted to 8-bit RGB pixels; and windows
sliding over frames as they arrive.

## Components

| Component | Description |
| --------- | ----------- |
| [frame_input.py](./frame_input.py) | `FrameInput`: the image types trackers accept. |
| [video_frames.py](./video_frames.py) | `VideoFrames`: the RGB frames of one video, all of one size. |
| [frame_window.py](./frame_window.py) | `FrameWindow`: per-frame items of a window sliding over frames as they arrive. |
