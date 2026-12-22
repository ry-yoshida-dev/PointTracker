from pathlib import Path
from typing import ClassVar


class CheckpointFile:
    """
    Finds the checkpoint file a ``weights_path`` names.

    A local file is used as is; a file of a Hugging Face Hub repository is downloaded into the Hub cache.
    """

    HUB_PATH_MINIMUM_PARTS: ClassVar[int] = 3

    @classmethod
    def resolve(cls, weights_path: str) -> Path:
        """
        Find or download the checkpoint.

        Parameters
        ----------
        weights_path : str
            Local file path, or ``<owner>/<repository>/<file>`` on the Hugging Face Hub, where ``<file>`` may contain
            folders.

        Returns
        -------
        Path
            Local checkpoint file.

        Raises
        ------
        FileNotFoundError
            If ``weights_path`` is neither an existing file nor a Hub file path.
        """
        local: Path = Path(weights_path).expanduser()
        if local.is_file():
            return local
        parts: list[str] = weights_path.strip("/").split("/")
        if local.is_absolute() or len(parts) < cls.HUB_PATH_MINIMUM_PARTS:
            raise FileNotFoundError(
                f"{weights_path} is neither a local file nor a Hugging Face Hub file <owner>/<repository>/<file>."
            )
        import huggingface_hub

        downloaded: str = huggingface_hub.hf_hub_download(repo_id="/".join(parts[:2]), filename="/".join(parts[2:]))
        return Path(downloaded)
