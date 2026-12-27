# stub_backends

## Overview

Stub graphs of the tapnet backends with predictable tracks, to test the tracking logic around them.

## Components

| Component | Description |
| --------- | ----------- |
| [tapir.py](./tapir.py) | `StubTapir`: every refinement level moves tracks by one model pixel. |
| [causal_tapir.py](./causal_tapir.py) | `StubCausalTapir`: every step moves a point by one model pixel. |
| [tapnext.py](./tapnext.py) | `StubTapNext`: tracks recurrent queries over frames. |
| [values.py](./values.py) | Model size and logit shared with the tests. |
