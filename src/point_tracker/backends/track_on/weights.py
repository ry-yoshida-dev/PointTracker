"""
Track-On-R of ``gorkaydemir/track_on_r``, with the DINOv3 backbone its checkpoint leaves out.

License: the repository's model card declares ``license: mit`` (Hugging Face Hub metadata), as is the code of
https://github.com/gorkaydemir/track_on. "Track-On checkpoints do not include the DINOv3 backbone weights due to
licensing restrictions" (model card), so the backbone is a companion file from Meta's own repository,
``facebook/dinov3-vits16plus-pretrain-lvd1689m``, under the DINOv3 License. That repository is gated: its license must
be accepted on the Hub, and the download needs a token of the account that did.

Training data: "Synthetic pretraining of the tracker on TAP-Vid Kubric", then "Real-world fine-tuning using
verifier-guided pseudo-labels" on "the TAO dataset with additional videos from OVIS and VSPW", the verifier being
trained "on the K-Epic dataset" (README of the code); ``license_kit`` defines no terms for them. The backbone is
pre-trained on LVD-1689M, web images that are not published, into which the DINOv3 paper (arXiv:2508.10104) mixes
ImageNet-1K, ImageNet-22K and Mapillary Street-level Sequences; ``DatasetTerms`` does not define the terms of the last.

Pinned to the commits read in December 2026; the digests are the Hub's LFS object ids.
"""

from license_kit import DatasetTerms, License, LicenseCombination, WorkOrigin
from model_downloader import ModelWeights

from ..checkpoint_repository import CheckpointRepository
from ..dinov3_license import DINOV3_LICENSE
from ..unestablished_training_data import UNESTABLISHED_TRAINING_DATA

_REPOSITORY: CheckpointRepository = CheckpointRepository(
    repository_id="gorkaydemir/track_on_r", revision="9401fe5c9ec6e21fb4f6070f05ac9ce75e3c9845"
)
_BACKBONE_REPOSITORY: CheckpointRepository = CheckpointRepository(
    repository_id="facebook/dinov3-vits16plus-pretrain-lvd1689m", revision="c93d816fc9e567563bc068f01475bec89cc634a6"
)

TRACK_ON_WEIGHTS: tuple[ModelWeights, ...] = (
    _REPOSITORY.weights(
        "track-on-r",
        filename="track_on_r.pt",
        sha256="a77165e6e84b8c4ffe735a6da5fb8554bcd616bb522a3a911fae22abe9f2e214",
        size_bytes=93892091,
        weights_license=LicenseCombination(parts=(License.MIT, DINOV3_LICENSE, UNESTABLISHED_TRAINING_DATA)),
        origin=WorkOrigin(
            authors="Görkay Aydemir, Fatma Güney and Weidi Xie; DINOv3 backbone by Meta AI",
            project_url="https://github.com/gorkaydemir/track_on",
            paper_url="https://arxiv.org/abs/2603.12217",
        ),
        training_datasets=(DatasetTerms.IMAGENET_1K, DatasetTerms.IMAGENET_21K),
        additional_files=(
            _BACKBONE_REPOSITORY.remote_file(
                "model.safetensors",
                sha256="208146e499dace99e4c9376ddb8a26f77d64c31c46c4dc4b86ff8bc63b0235e2",
                size_bytes=114794096,
            ),
        ),
    ),
)
"""Track-On-R, trained on Kubric and pseudo-labelled real videos, over a frozen DINOv3 ViT-S+/16."""
