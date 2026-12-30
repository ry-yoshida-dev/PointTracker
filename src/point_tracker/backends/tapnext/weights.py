"""
VimoTracker-Fast of ``CompVis/vimo-tracker``, a TAPNext++ network distilled from a video diffusion model.

The checkpoints of ``google/tapnet`` are in ``tapnet_weights``, shared with the TAPIR backends.

License: the repository's model card declares ``license: cc-by-nc-4.0`` (Hugging Face Hub metadata). Its NOTICE adds
"Fine-tuned from the TAPNext++ checkpoint by Google DeepMind [...] Apache License 2.0" and "Trained on the outputs of
tracker_cosmos.safetensors. Built on NVIDIA Cosmos"; it places the NVIDIA Open Model License on the Cosmos trackers
themselves, not on this checkpoint.

Training data: videos of TAO, OVIS and VSPW, labelled by VimoTracker-Cosmos, and Kubric MOVi-F
(``train/student/README.md`` of https://github.com/CompVis/vimo-tracker), after the data of TAPNext++; ``license_kit``
defines no terms for the real videos.

Pinned to the commit read in December 2026; the digest is the Hub's LFS object id.
"""

from license_kit import License, LicenseCombination, WorkOrigin
from model_downloader import ModelWeights

from ..checkpoint_repository import CheckpointRepository
from ..unestablished_training_data import UNESTABLISHED_TRAINING_DATA

_REPOSITORY: CheckpointRepository = CheckpointRepository(
    repository_id="CompVis/vimo-tracker", revision="5489fdd2cdc1f7c1dcaa03b9982c88889425333f"
)

VIMO_WEIGHTS: tuple[ModelWeights, ...] = (
    _REPOSITORY.weights(
        "vimo-fast",
        filename="student_tapnextpp.safetensors",
        sha256="789c795f82f7598971685e080c5ccb8e76342f1a2ee9eee8826105a45b23bee6",
        size_bytes=978183516,
        weights_license=LicenseCombination(
            parts=(License.CC_BY_NC_4_0, License.APACHE_2_0, UNESTABLISHED_TRAINING_DATA)
        ),
        origin=WorkOrigin(
            authors="Kolja Bauer and Björn Ommer, CompVis at LMU Munich",
            project_url="https://github.com/CompVis/vimo-tracker",
            paper_url="https://arxiv.org/abs/2612.13468",
        ),
    ),
)
"""VimoTracker-Fast, which the TAPNext backend loads."""
