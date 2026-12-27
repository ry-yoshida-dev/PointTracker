import pytest

from point_tracker.backends.frame_window import FrameWindow


def test_window_slides_by_its_step_and_pads_with_the_newest_item() -> None:
    window: FrameWindow[str] = FrameWindow(length=4, step=2)
    for item in "abcd":
        window.add(item)

    assert window.is_complete
    assert window.take() == (0, ["a", "b", "c", "d"])
    assert window.start == 2 and not window.is_complete

    window.add("e")

    assert window.take() == (2, ["c", "d", "e", "e"])


def test_take_needs_a_frame_of_the_window() -> None:
    window: FrameWindow[int] = FrameWindow(length=2, step=2)
    window.add(0)
    window.take()

    with pytest.raises(IndexError, match="no frame"):
        window.take()


@pytest.mark.parametrize(("length", "step"), [(0, 1), (2, 0), (2, 3)])
def test_window_rejects_invalid_sizes(length: int, step: int) -> None:
    with pytest.raises(ValueError):
        FrameWindow[int](length, step)
