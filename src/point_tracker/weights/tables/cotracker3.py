"""
CoTracker3 checkpoints of ``facebook/cotracker3``.

License: the repository's model card declares ``license: cc-by-nc-4.0`` (Hugging Face Hub metadata).

Training data: "pre-trained on synthetic data (from Kubric) and then fine-tuned on real videos", 15,000 of them for the
published ``scaled`` models ("Kub+15k") (CoTracker3 paper, figure 1 and table 1). The Kubric renderings are published as
``facebook/CoTracker3_Kubric`` under Apache-2.0; the real videos and their terms are not published.

Pinned to the commit read in December 2026; the digests are the Hub's LFS object ids.
"""

from license_kit import License, LicenseCombination, WorkOrigin
from model_downloader import ModelWeights

from ..checkpoint import TrackerCheckpoint
from ..checkpoint_repository import CheckpointRepository
from ..unestablished_training_data import UNESTABLISHED_TRAINING_DATA

_REPOSITORY: CheckpointRepository = CheckpointRepository(
    repository_id="facebook/cotracker3", revision="bf55ea50d4390e1820a267f131cd6587240fb2c5"
)
_ORIGIN: WorkOrigin = WorkOrigin(
    authors="Nikita Karaev et al., Meta AI and Visual Geometry Group, University of Oxford",
    project_url="https://github.com/facebookresearch/co-tracker",
    paper_url="https://arxiv.org/abs/2410.11831",
)
_LICENSE: LicenseCombination = LicenseCombination(parts=(License.CC_BY_NC_4_0, UNESTABLISHED_TRAINING_DATA))

COTRACKER3_WEIGHTS: tuple[ModelWeights, ...] = (
    _REPOSITORY.weights(
        TrackerCheckpoint.COTRACKER3_SCALED_OFFLINE,
        filename="scaled_offline.pth",
        sha256="2670d4562ed69326dda775a26e54883925cd11b6fc9b24cb7aa9f8078bce7834",
        size_bytes=101890938,
        weights_license=_LICENSE,
        origin=_ORIGIN,
    ),
    _REPOSITORY.weights(
        TrackerCheckpoint.COTRACKER3_SCALED_ONLINE,
        filename="scaled_online.pth",
        sha256="205d34789f19699d64b22cf93f9b697f15f28d4025240e31532e504109837218",
        size_bytes=101695610,
        weights_license=_LICENSE,
        origin=_ORIGIN,
    ),
)
"""CoTracker3 offline and online, trained on Kubric and pseudo-labelled real videos."""
