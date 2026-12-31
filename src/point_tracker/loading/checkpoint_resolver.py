import re
from dataclasses import replace
from pathlib import Path
from typing import ClassVar

from file_downloader import DownloadError, HuggingFaceSource, RemoteFile
from license_kit import WorkOrigin
from model_downloader import (
    DownloadedModel,
    ModelDownloader,
    ModelWeights,
    UnsafePickleError,
    WeightsSettings,
)

from ..backends.checkpoint_format import CheckpointFormat
from ..backends.weights import TRACKER_WEIGHTS


class CheckpointResolver:
    """
    Finds the checkpoint file weights settings name, after checking its intended use.

    A local file goes before everything else and is used as is. Weights of ``TRACKER_WEIGHTS``, named as in the catalog
    or by their Hub path, are downloaded at their pinned commit and verified. Any other file of a Hugging Face Hub
    repository, ``<owner>/<repository>/<file>``, comes from the revision of the settings, where a copy found in the
    cache is not refreshed. Downloaded pickles are scanned.
    """

    HUB_PATH_MINIMUM_PARTS: ClassVar[int] = 3
    HUB_URL: ClassVar[str] = "https://huggingface.co"

    @classmethod
    def resolve(cls, settings: WeightsSettings, model_downloader: ModelDownloader) -> DownloadedModel:
        """
        Find or download the checkpoint.

        Parameters
        ----------
        settings : WeightsSettings
            Weights to find; the ``<file>`` of a Hub path may contain folders.
        model_downloader : ModelDownloader
            Downloader with its Hub settings, use policy and pickle scan.

        Returns
        -------
        DownloadedModel
            Local checkpoint file with its license.

        Raises
        ------
        FileNotFoundError
            If the name is neither an existing file, a name of the catalog nor a Hub file path.
        ValueError
            If a license is given for weights of the catalog, a revision for anything but another Hub file,
            ``is_pickle_allowed`` for any weights, or the Hub path is invalid.
        license_kit.UseRestrictionError
            If the licensing does not permit the intended use.
        file_downloader.DownloadError
            If the file cannot be downloaded or does not match its digest.
        model_downloader.UnsafePickleError
            If the downloaded pickle imports names outside the allowlist of the downloader.
        """
        local: Path = Path(settings.name).expanduser()
        if local.is_file():
            # An absolute path is never taken for the name of catalog weights.
            return model_downloader.resolve(TRACKER_WEIGHTS, replace(settings, name=str(local.absolute())))
        try:
            if settings.name in TRACKER_WEIGHTS:
                return model_downloader.resolve(TRACKER_WEIGHTS, settings)
            source: HuggingFaceSource = cls._source(settings)
            declared: ModelWeights | None = cls._declared(source)
            if declared is not None:
                return model_downloader.resolve(TRACKER_WEIGHTS, replace(settings, name=declared.name))
            return model_downloader.download(cls._undeclared(source, settings))
        except DownloadError as error:
            error.add_note(
                f"If {settings.name} is cached at another commit or cannot be reached from here, download it once "
                + "online, or name a local copy of the file."
            )
            raise
        except UnsafePickleError as error:
            error.add_note(
                "Loading the checkpoint could run code. If you trust its publisher, load with a ModelDownloader whose "
                + "format_policy.pickle_scanner allows the names listed above, or name a local copy of the file, which "
                + "is not scanned."
            )
            raise

    @classmethod
    def _source(cls, settings: WeightsSettings) -> HuggingFaceSource:
        parts: list[str] = settings.name.strip("/").split("/")
        if Path(settings.name).expanduser().is_absolute() or len(parts) < cls.HUB_PATH_MINIMUM_PARTS:
            raise FileNotFoundError(
                f"{settings.name} is neither a local file, weights of the catalog nor a Hugging Face Hub file "
                + f"<owner>/<repository>/<file>. The catalog has {', '.join(TRACKER_WEIGHTS.names)}."
            )
        return HuggingFaceSource(
            repository_id="/".join(parts[:2]),
            filename="/".join(parts[2:]),
            revision="main" if settings.revision is None else settings.revision,
        )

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
    def _undeclared(cls, source: HuggingFaceSource, settings: WeightsSettings) -> ModelWeights:
        if settings.is_pickle_allowed:
            raise ValueError(f"is_pickle_allowed is for transformers checkpoints. got {settings}")
        hub_path: str = f"{source.repository_id}/{source.filename}"
        return ModelWeights(
            name=re.sub(r"[^a-z0-9._-]+", "-", hub_path.lower()).lstrip("._-"),
            file=RemoteFile(filename=Path(source.filename).name, sources=(source,)),
            weight_format=CheckpointFormat.from_filename(source.filename),
            weights_license=TRACKER_WEIGHTS.license_of(settings),
            origin=WorkOrigin(
                authors=source.repository_id.split("/")[0], project_url=f"{cls.HUB_URL}/{source.repository_id}"
            ),
        )
