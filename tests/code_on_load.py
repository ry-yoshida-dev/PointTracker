class CodeOnLoad:
    """Runs code when a pickle of it is loaded."""

    def __reduce__(self) -> tuple[object, tuple[str]]:
        return (print, ("code ran",))
