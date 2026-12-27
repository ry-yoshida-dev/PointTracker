"""
TAPIR, BootsTAPIR, TAPNext and TAPNext++ checkpoints of ``google/tapnet``.

License: the repository's model card declares ``license: apache-2.0`` (Hugging Face Hub metadata) and states "All
checkpoints are released under the Apache License 2.0", as does the README of https://github.com/google-deepmind/tapnet.

Training data, all of it following Kubric renderings, whose generator and MOVi datasets are published in an Apache-2.0
repository (https://github.com/google-research/kubric) without separate terms:

- TAPIR: "We conduct training exclusively on the Kubric dataset" (TAPIR paper).
- BootsTAPIR, offline and causal: "over 15 million 24-frame clips from publicly-available online videos, in conjunction
  with standard training on Kubric" (BootsTAP paper); the clips and their terms are not published.
- BootsTAPNext: Kubric, then "the same dataset presented in BootsTAP" (TAPNext paper).
- TAPNext++: "a fine-tuned BootsTAPNext checkpoint [...] fine-tuned on PointOdyssey and Kubric-1024" (tapnet README);
  ``license_kit`` defines no terms for PointOdyssey.

Pinned to the commit read in December 2026; the digests are the Hub's LFS object ids.
"""

from license_kit import License, LicenseCombination, WorkOrigin
from model_downloader import ModelWeights

from ..checkpoint import TrackerCheckpoint
from ..checkpoint_repository import CheckpointRepository
from ..unestablished_training_data import UNESTABLISHED_TRAINING_DATA

_REPOSITORY: CheckpointRepository = CheckpointRepository(
    repository_id="google/tapnet", revision="5d3fb48e76c5422841e38501514121e251beabb7"
)
_PROJECT_URL: str = "https://github.com/google-deepmind/tapnet"
_BOOTSTAPIR_ORIGIN: WorkOrigin = WorkOrigin(
    authors="Carl Doersch et al., Google DeepMind",
    project_url=_PROJECT_URL,
    paper_url="https://arxiv.org/abs/2402.00847",
)
_TAPNEXTPP_ORIGIN: WorkOrigin = WorkOrigin(
    authors="Sebastian Jung et al., Google DeepMind",
    project_url=_PROJECT_URL,
    paper_url="https://arxiv.org/abs/2604.10582",
)
_LICENSE_WITH_REAL_VIDEOS: LicenseCombination = LicenseCombination(
    parts=(License.APACHE_2_0, UNESTABLISHED_TRAINING_DATA)
)

TAPNET_WEIGHTS: tuple[ModelWeights, ...] = (
    _REPOSITORY.weights(
        TrackerCheckpoint.TAPIR_PANNING,
        filename="tapir_checkpoint_panning.pt",
        sha256="628611c656b3bd65d4a70fbf5526b62afe82d1b085ce6044685287fb78509daa",
        size_bytes=124348474,
        weights_license=License.APACHE_2_0,
        origin=WorkOrigin(
            authors="Carl Doersch et al., Google DeepMind",
            project_url=_PROJECT_URL,
            paper_url="https://arxiv.org/abs/2306.08637",
        ),
    ),
    _REPOSITORY.weights(
        TrackerCheckpoint.BOOTSTAPIR_V2,
        filename="bootstapir_checkpoint_v2.pt",
        sha256="8493c7a69e02c85b9382fbb3c7b8b539b36bc08ede744b9e99feb739a0129f4b",
        size_bytes=218886140,
        weights_license=_LICENSE_WITH_REAL_VIDEOS,
        origin=_BOOTSTAPIR_ORIGIN,
    ),
    _REPOSITORY.weights(
        TrackerCheckpoint.CAUSAL_BOOTSTAPIR,
        filename="causal_bootstapir_checkpoint.pt",
        sha256="87c1e752cf5ce56e3e2f7da460aeb4d40fc826d04ef2939bade86a5c7495377f",
        size_bytes=218887028,
        weights_license=_LICENSE_WITH_REAL_VIDEOS,
        origin=_BOOTSTAPIR_ORIGIN,
    ),
    _REPOSITORY.weights(
        TrackerCheckpoint.BOOTSTAPNEXT,
        filename="bootstapnext.pth",
        sha256="425eeff19437554a74742e1a9e1077dd1059248ecdd77a84c689ea2847fa80a4",
        size_bytes=978292409,
        weights_license=_LICENSE_WITH_REAL_VIDEOS,
        origin=WorkOrigin(
            authors="Artem Zholus et al., Google DeepMind",
            project_url=_PROJECT_URL,
            paper_url="https://arxiv.org/abs/2504.05579",
        ),
    ),
    _REPOSITORY.weights(
        TrackerCheckpoint.TAPNEXTPP,
        filename="tapnextpp_ckpt.pt",
        sha256="cb96a43444ccb4fbdb25d800b88c7ba196179a526e78f01b021a16b1c1eff6da",
        size_bytes=2532282370,
        weights_license=_LICENSE_WITH_REAL_VIDEOS,
        origin=_TAPNEXTPP_ORIGIN,
    ),
    _REPOSITORY.weights(
        TrackerCheckpoint.TAPNEXTPP_512,
        filename="tapnextpp_512.ckpt",
        sha256="6cd0e793fdcface3063d63f8ed3819bcf74c2c0468fe1fef85acee4de2f3609f",
        size_bytes=2532283010,
        weights_license=_LICENSE_WITH_REAL_VIDEOS,
        origin=_TAPNEXTPP_ORIGIN,
    ),
)
"""The PyTorch checkpoints of the TAP models the TAPIR, causal TAPIR and TAPNext backends load."""
