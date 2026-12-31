from dataclasses import dataclass

from file_downloader import HuggingFaceSource, RemoteFile
from license_kit import DatasetTerms, LicenseExpression, WorkOrigin
from model_downloader import ModelWeights

from .checkpoint_format import CheckpointFormat


@dataclass(frozen=True, kw_only=True)
class CheckpointRepository:
    """
    One commit of a Hugging Face repository holding checkpoints, declared as catalog weights one by one.

    Attributes
    ----------
    repository_id : str
        ``<owner>/<name>`` of the model repository.
    revision : str
        Commit hash the checkpoints are pinned to.
    """

    repository_id: str
    revision: str

    def weights(
        self,
        name: str,
        *,
        filename: str,
        sha256: str,
        size_bytes: int,
        weights_license: LicenseExpression,
        origin: WorkOrigin,
        training_datasets: tuple[DatasetTerms, ...] = (),
        companions: tuple[RemoteFile, ...] = (),
    ) -> ModelWeights:
        """
        Declare one checkpoint of the repository.

        Parameters
        ----------
        name : str
            Name of the weights in the catalog.
        filename : str
            Checkpoint file at the root of the repository, whose suffix tells its format.
        sha256 : str
            Digest of the file.
        size_bytes : int
            Size of the file.
        weights_license : LicenseExpression
            License the weights are published under, combined with ``UNESTABLISHED_TRAINING_DATA`` when they were
            trained on data whose terms are not established.
        origin : WorkOrigin
            Authors, project and paper to credit.
        training_datasets : tuple[DatasetTerms, ...]
            Datasets with known terms the weights were trained on, backbone pre-training included.
        companions : tuple[RemoteFile, ...]
            Further files the checkpoint needs, such as a backbone it leaves out, whose license ``weights_license``
            includes.

        Returns
        -------
        ModelWeights
            Weights downloaded at the pinned commit and verified, and scanned if pickled.

        Raises
        ------
        ValueError
            If the repository id, ``filename``, or ``sha256`` is invalid.
        """
        return ModelWeights(
            name=name,
            file=self.remote_file(filename, sha256=sha256, size_bytes=size_bytes),
            weight_format=CheckpointFormat.from_filename(filename),
            weights_license=weights_license,
            origin=origin,
            training_datasets=training_datasets,
            companions=companions,
        )

    def remote_file(self, filename: str, *, sha256: str, size_bytes: int) -> RemoteFile:
        """
        Declare one file of the repository.

        Parameters
        ----------
        filename : str
            File at the root of the repository.
        sha256 : str
            Digest of the file.
        size_bytes : int
            Size of the file.

        Returns
        -------
        RemoteFile
            File downloaded at the pinned commit and verified.

        Raises
        ------
        ValueError
            If the repository id, ``filename``, or ``sha256`` is invalid.
        """
        return RemoteFile(
            filename=filename,
            sources=(HuggingFaceSource(repository_id=self.repository_id, filename=filename, revision=self.revision),),
            sha256=sha256,
            size_bytes=size_bytes,
        )
