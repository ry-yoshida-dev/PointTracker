"""
AllTracker checkpoints of ``aharley/alltracker``.

License: the repository's model card declares ``license: mit`` (Hugging Face Hub metadata).

Training data: "Stage 1 is kubric alone; Stage 2 is a mix of datasets" (README of
https://github.com/aharley/alltracker). The ``kub`` checkpoints are those of stage 1, on the official Kubric MOVi-F
data, published in an Apache-2.0 repository without separate terms. Stage 2 adds point tracking and optical flow
datasets (DynamicReplica, PointOdyssey, FlyingChairs, FlyingThings3D, Monkaa, Driving, AutoFlow, Spring, VIPER, HD1K,
KITTI and TartanAir), for which ``license_kit`` defines no terms.

Backbone: "Our CNN backbone is based on a pre-trained ConvNeXt-Tiny" (AllTracker paper), loaded as
``ConvNeXt_Tiny_Weights.DEFAULT`` of torchvision in ``nets/blocks.py``, which is trained on ImageNet-1K. The tiny
checkpoints use a ``BasicEncoder`` instead (supplementary material), built without pre-trained weights in
``nets/alltracker.py``.

Pinned to the commit read in December 2026; the digests are the Hub's LFS object ids.
"""

from license_kit import DatasetTerms, License, LicenseCombination, WorkOrigin
from model_downloader import ModelWeights

from ..checkpoint import TrackerCheckpoint
from ..checkpoint_repository import CheckpointRepository
from ..unestablished_training_data import UNESTABLISHED_TRAINING_DATA

_REPOSITORY: CheckpointRepository = CheckpointRepository(
    repository_id="aharley/alltracker", revision="c8ba31225828cab9ec512d0627f0f826e641a877"
)
_ORIGIN: WorkOrigin = WorkOrigin(
    authors="Adam W. Harley et al.",
    project_url="https://github.com/aharley/alltracker",
    paper_url="https://arxiv.org/abs/2506.07310",
)
_LICENSE_WITH_DATASET_MIX: LicenseCombination = LicenseCombination(parts=(License.MIT, UNESTABLISHED_TRAINING_DATA))

ALLTRACKER_WEIGHTS: tuple[ModelWeights, ...] = (
    _REPOSITORY.weights(
        TrackerCheckpoint.ALLTRACKER,
        filename="alltracker.pth",
        sha256="ffd9ebcfb6d206d594b646999a150540f92c049cf9b2bf940facf7123f62aa1d",
        size_bytes=66005722,
        weights_license=_LICENSE_WITH_DATASET_MIX,
        origin=_ORIGIN,
        training_datasets=(DatasetTerms.IMAGENET_1K,),
    ),
    _REPOSITORY.weights(
        TrackerCheckpoint.ALLTRACKER_KUBRIC,
        filename="alltracker_kub.pth",
        sha256="4c7841a5263d78a1f229f97907841b772d4149aea0235ed24c04be0f3f8e9e40",
        size_bytes=66008282,
        weights_license=License.MIT,
        origin=_ORIGIN,
        training_datasets=(DatasetTerms.IMAGENET_1K,),
    ),
    _REPOSITORY.weights(
        TrackerCheckpoint.ALLTRACKER_TINY,
        filename="alltracker_tiny.pth",
        sha256="43991b4fcee5bec0f828e7cc556ef3cfa379fc44874f56ccb531f59f5aaf234e",
        size_bytes=25236708,
        weights_license=_LICENSE_WITH_DATASET_MIX,
        origin=_ORIGIN,
    ),
    _REPOSITORY.weights(
        TrackerCheckpoint.ALLTRACKER_TINY_KUBRIC,
        filename="alltracker_tiny_kub.pth",
        sha256="78b1faff75c20dfdbcb7b4c28eb4021b94349fd7fd5edfa86728475b9d0d3d96",
        size_bytes=25236708,
        weights_license=License.MIT,
        origin=_ORIGIN,
    ),
)
"""AllTracker and AllTracker-Tiny, trained on Kubric alone or on the mix of datasets too."""
