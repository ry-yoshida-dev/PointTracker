import re
from pathlib import Path
from typing import ClassVar

from file_downloader import DownloadError, HuggingFaceSource, RemoteFile
from license_kit import UNDECLARED_LICENSE, License, WorkOrigin
from model_downloader import DownloadedModel, ModelDownloader, ModelWeights, UnsafePickleError, WeightFormat

from ..weights import TRACKER_WEIGHTS


class CheckpointFile:
    """
    Finds the checkpoint file a ``weights_path`` names, after checking its intended use.

    A local file is used as is. A file of a Hugging Face Hub repository is downloaded into the Hub cache and its pickle
    scanned: at its pinned commit, verified against its digest, when ``TRACKER_WEIGHTS`` declares it, and from the
    ``main`` branch otherwise, where a copy found in the cache is not refreshed.
    """

    HUB_PATH_MINIMUM_PARTS: ClassVar[int] = 3
    HUB_URL: ClassVar[str] = "https://huggingface.co"

    @classmethod
    def resolve(
        cls, weights_path: str, model_downloader: ModelDownloader, weights_license: License | None = None
    ) -> DownloadedModel:
        """
        Find or download the checkpoint.

        Parameters
        ----------
        weights_path : str
            Local file path, or ``<owner>/<repository>/<file>`` on the Hugging Face Hub, where ``<file>`` may contain
            folders.
        model_downloader : ModelDownloader
            Downloader with its Hub settings, use policy and pickle scan.
        weights_license : License | None
            License of a checkpoint the catalog does not declare; None checks it as undeclared.

        Returns
        -------
        DownloadedModel
            Local checkpoint file with the assessment of its use.

        Raises
        ------
        FileNotFoundError
            If ``weights_path`` is neither an existing file nor a Hub file path.
        ValueError
            If ``weights_license`` is given for a checkpoint of the catalog, or the Hub path is invalid.
        license_kit.UseRestrictionError
            If the licensing does not permit the intended use.
        file_downloader.DownloadError
            If the file cannot be downloaded or does not match its digest.
        model_downloader.UnsafePickleError
            If the downloaded pickle imports names outside the allowlist of the downloader.
        """
        local: Path = Path(weights_path).expanduser()
        if local.is_file():
            # An absolute path is never taken for the name of catalog weights.
            return model_downloader.resolve(TRACKER_WEIGHTS, str(local.absolute()), licensing=weights_license)
        parts: list[str] = weights_path.strip("/").split("/")
        if local.is_absolute() or len(parts) < cls.HUB_PATH_MINIMUM_PARTS:
            raise FileNotFoundError(
                f"{weights_path} is neither a local file nor a Hugging Face Hub file <owner>/<repository>/<file>."
            )
        source: HuggingFaceSource = HuggingFaceSource(repository_id="/".join(parts[:2]), filename="/".join(parts[2:]))
        declared: ModelWeights | None = cls._declared(source)
        if declared is not None and weights_license is not None:
            raise ValueError(
                f"{weights_path} is catalog weights, which declare their own licensing; "
                + "weights_license is for other weights."
            )
        weights: ModelWeights = cls._undeclared(source, weights_license) if declared is None else declared
        try:
            return model_downloader.download(weights)
        except DownloadError as error:
            error.add_note(
                f"If {weights_path} is cached at another commit or cannot be reached from here, download it once "
                + "online, or set weights_path to a local copy of the file."
            )
            raise
        except UnsafePickleError as error:
            error.add_note(
                "Loading the checkpoint could run code. If you trust its publisher, build with a ModelDownloader whose "
                + "format_policy.pickle_scanner allows the names listed above, or set weights_path to a local copy of "
                + "the file, which is not scanned."
            )
            raise

    @staticmethod
    def _declared(source: HuggingFaceSource) -> ModelWeights | None:
        for weights in TRACKER_WEIGHTS:
            for candidate in weights.file.sources:
                if (
                    isinstance(candidate, HuggingFaceSource)
                    and candidate.repository_id == source.repository_id
                    and candidate.filename == source.filename
                ):
                    return weights
        return None

    @classmethod
    def _undeclared(cls, source: HuggingFaceSource, weights_license: License | None) -> ModelWeights:
        hub_path: str = f"{source.repository_id}/{source.filename}"
        return ModelWeights(
            name=re.sub(r"[^a-z0-9._-]+", "-", hub_path.lower()).lstrip("._-"),
            file=RemoteFile(filename=Path(source.filename).name, sources=(source,)),
            # The backends load every checkpoint with torch.load.
            weight_format=WeightFormat.PICKLE,
            weights_license=UNDECLARED_LICENSE if weights_license is None else weights_license,
            origin=WorkOrigin(
                authors=source.repository_id.split("/")[0], project_url=f"{cls.HUB_URL}/{source.repository_id}"
            ),
        )
