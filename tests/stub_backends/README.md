# stub_backends

## Overview

Stub models of the tapnet, Track-On and CoWTracker2 backends with predictable tracks, to test the tracking logic around them.

## Components

| Component | Description |
| --------- | ----------- |
| [tapir.py](./tapir.py) | `StubTapir`: every refinement level moves tracks by one model pixel. |
| [causal_tapir.py](./causal_tapir.py) | `StubCausalTapir`: every step moves a point by one model pixel. |
| [tapnext.py](./tapnext.py) | `StubTapNext`: tracks recurrent queries over frames. |
| [track_on.py](./track_on.py) | `StubTrackOn`: every step moves a point by one model pixel, counted in its memory. |
| [cowtracker2.py](./cowtracker2.py) | `StubCowTracker2`: every frame of a clip moves points by one model pixel and raises their motion score. |
| [values.py](./values.py) | Model size and logit shared with the tests. |
