from pathlib import Path


class StubHub:
    """Stands in for ``huggingface_hub.hf_hub_download``, giving one file and recording the requests."""

    def __init__(self, file: Path) -> None:
        self.file: Path = file
        self.requests: list[tuple[object, object, object]] = []

    def download(self, **keywords: object) -> str:
        self.requests.append((keywords["repo_id"], keywords["filename"], keywords["revision"]))
        return str(self.file)
