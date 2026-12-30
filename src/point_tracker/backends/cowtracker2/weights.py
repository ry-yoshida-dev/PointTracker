"""
CoWTracker2 of ``facebook/cowtracker2``, for noncommercial research only.

License: the model card and the repository of the code, https://github.com/facebookresearch/cowtracker2, name the FAIR
Noncommercial Research License, which forbids commercial and other non-research use of the weights and of "any outputs
or results" of them. Their backbone is that of VGGT-Omega, published under the same license, whose image encoder is a
DINOv3 ViT-L/16; the layers of it "may be used and distributed in accordance with the terms of the DINOv3 License
Agreement" (header of the code), so that license is combined here.

Training data: the tracker is trained on Kubric (results table of the README of the code). What VGGT-Omega was trained
on is not established here, hence ``UNESTABLISHED_TRAINING_DATA``. DINOv3 is pre-trained on LVD-1689M, web images that
are not published, into which its paper (arXiv:2508.10104) mixes ImageNet-1K, ImageNet-22K and Mapillary Street-level
Sequences; ``DatasetTerms`` does not define the terms of the last.

Pinned to the commit read in December 2026; the digest is the Hub's LFS object id.
"""

from license_kit import DatasetTerms, LicenseCombination, WorkOrigin
from model_downloader import ModelWeights

from ..checkpoint_repository import CheckpointRepository
from ..dinov3_license import DINOV3_LICENSE
from ..fair_noncommercial_license import FAIR_NONCOMMERCIAL_LICENSE
from ..unestablished_training_data import UNESTABLISHED_TRAINING_DATA

_REPOSITORY: CheckpointRepository = CheckpointRepository(
    repository_id="facebook/cowtracker2", revision="ba58b873b63bee1ef8193b691232389fb743c4ba"
)

COWTRACKER2_WEIGHTS: tuple[ModelWeights, ...] = (
    _REPOSITORY.weights(
        "cowtracker2",
        filename="cowtracker2.safetensors",
        sha256="207ddcc0e8aca0edd618d631d7c1089db079dbadb60d41c1a19b76d73b9d8587",
        size_bytes=3883348916,
        weights_license=LicenseCombination(
            parts=(FAIR_NONCOMMERCIAL_LICENSE, DINOV3_LICENSE, UNESTABLISHED_TRAINING_DATA)
        ),
        origin=WorkOrigin(
            authors="Zihang Lai, Tom Monnier and Andrea Vedaldi",
            project_url="https://github.com/facebookresearch/cowtracker2",
            paper_url="https://arxiv.org/abs/2612.37752",
        ),
        training_datasets=(DatasetTerms.IMAGENET_1K, DatasetTerms.IMAGENET_21K),
    ),
)
"""CoWTracker2, trained on Kubric, over a VGGT-Omega backbone. Noncommercial research use only."""
