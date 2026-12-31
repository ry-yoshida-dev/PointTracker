from pathlib import PurePath
from typing import ClassVar

from model_downloader import WeightFormat


class CheckpointFormat:
    """
    Tells the format of a checkpoint from its file name.

    Attributes
    ----------
    SAFETENSORS_SUFFIX : str
        Suffix of checkpoints that hold tensors only and cannot run code.
    """

    SAFETENSORS_SUFFIX: ClassVar[str] = ".safetensors"

    @classmethod
    def from_filename(cls, filename: str) -> WeightFormat:
        """
        Return the format of a checkpoint.

        Parameters
        ----------
        filename : str
            Name or path of the file.

        Returns
        -------
        WeightFormat
            ``SAFETENSORS`` by its suffix, else ``PICKLE``, which ``torch.save`` writes under any suffix and which is
            scanned before loading.
        """
        is_safetensors: bool = PurePath(filename).suffix == cls.SAFETENSORS_SUFFIX
        return WeightFormat.SAFETENSORS if is_safetensors else WeightFormat.PICKLE
