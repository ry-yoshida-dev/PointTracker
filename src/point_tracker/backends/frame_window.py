class FrameWindow[ItemT]:
    """
    Per-frame items (e.g. feature maps) of a window of frames sliding over frames that arrive one by one.

    The window holds ``length`` frames from ``start``; it is complete once its last frame has arrived. ``take`` gives
    its items, repeating the newest one for frames that have not arrived (at the end of a stream), then slides the
    window by ``step`` and drops the items no later window holds.
    """

    def __init__(self, length: int, step: int) -> None:
        """
        Open a window starting at frame 0.

        Parameters
        ----------
        length : int
            Frames of the window.
        step : int
            Frames the window slides by.

        Raises
        ------
        ValueError
            If ``length`` is not positive or ``step`` is not from 1 to ``length``.
        """
        if length <= 0 or not 1 <= step <= length:
            raise ValueError(f"length must be positive and step from 1 to length. got {length} and {step}")
        self._length: int = length
        self._step: int = step
        self._items: dict[int, ItemT] = {}
        self._frame_count: int = 0
        self._start: int = 0

    @property
    def start(self) -> int:
        """
        First frame of the window.

        Returns
        -------
        int
            Frame index.
        """
        return self._start

    @property
    def frame_count(self) -> int:
        """
        Frames added so far.

        Returns
        -------
        int
            Frame count.
        """
        return self._frame_count

    @property
    def is_complete(self) -> bool:
        """
        Whether the last frame of the window has arrived.

        Returns
        -------
        bool
            True once ``start + length`` frames were added.
        """
        return self._frame_count >= self._start + self._length

    def add(self, item: ItemT) -> None:
        """
        Add the item of the next frame.

        Parameters
        ----------
        item : ItemT
            Item of frame ``frame_count``.
        """
        self._items[self._frame_count] = item
        self._frame_count += 1

    def take(self) -> tuple[int, list[ItemT]]:
        """
        Give the items of the window and slide it.

        Returns
        -------
        tuple[int, list[ItemT]]
            First frame of the window and its ``length`` items, the newest one repeated for frames not added.

        Raises
        ------
        IndexError
            If no frame of the window has arrived.
        """
        if self._frame_count <= self._start:
            raise IndexError(f"no frame of the window from frame {self._start} has arrived.")
        start: int = self._start
        items: list[ItemT] = [
            self._items[min(index, self._frame_count - 1)] for index in range(start, start + self._length)
        ]
        self._start = start + self._step
        for index in [index for index in self._items if index < self._start]:
            del self._items[index]
        return start, items
