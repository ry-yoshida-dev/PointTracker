from dataclasses import dataclass
from typing import ClassVar

import torch
from cowtracker2.graphs import ClipTracks

from ..model_runtimes import ModelRuntimes


@dataclass(frozen=True, eq=False)
class CowTracker2ModelRuntimes(ModelRuntimes):
    """
    The three models of a CoWTracker2 checkpoint, as ``cowtracker2.graphs.VideoTracker`` calls them.

    Attributes
    ----------
    CLIP_ENCODER : str
        Role of the model encoding every frame of a clip together.
    FEATURE_DECODER : str
        Role of the model turning encoded frames into feature maps.
    TRACK_HEAD : str
        Role of the model tracking points of the first frame on the feature maps of a clip.
    frame_batch_size : int
        Frames per call of the feature decoder.
    """

    CLIP_ENCODER: ClassVar[str] = "clip_encoder"
    FEATURE_DECODER: ClassVar[str] = "feature_decoder"
    TRACK_HEAD: ClassVar[str] = "track_head"

    frame_batch_size: int

    def encode_clip(self, frames: torch.Tensor) -> torch.Tensor:
        """
        Encode the frames of a clip.

        Parameters
        ----------
        frames : torch.Tensor
            RGB values in ``[0, 1]`` at the model size, shape (S, 3, H, W); at least 2 frames.

        Returns
        -------
        torch.Tensor
            Feature maps, shape (S, channels, H / 2, W / 2).
        """
        frames = frames.to(self.runtimes[self.CLIP_ENCODER].tensor_device)
        clip_features: torch.Tensor = self.runtimes[self.CLIP_ENCODER].run_tensors({"frames": frames})["clip_features"]
        return torch.cat(
            [
                self.runtimes[self.FEATURE_DECODER].run_tensors(
                    {
                        "clip_features": clip_features[start : start + self.frame_batch_size],
                        "frames": frames[start : start + self.frame_batch_size],
                    }
                )["feature_maps"]
                for start in range(0, len(frames), self.frame_batch_size)
            ]
        )

    def track_points(self, feature_maps: torch.Tensor, query_points: torch.Tensor) -> ClipTracks:
        """
        Track points of the first frame of a clip.

        Parameters
        ----------
        feature_maps : torch.Tensor
            Feature maps of the clip.
        query_points : torch.Tensor
            ``(x, y)`` model coordinates, shape (N, 2).

        Returns
        -------
        ClipTracks
            Positions, visibility, confidence and motion of every point on every frame of the clip.
        """
        outputs: dict[str, torch.Tensor] = self.runtimes[self.TRACK_HEAD].run_tensors(
            {"feature_maps": feature_maps, "query_points": query_points}
        )
        return ClipTracks(
            points=outputs["points"],
            visibility=outputs["visibility"],
            confidence=outputs["confidence"],
            motion=outputs["motion"],
        )
