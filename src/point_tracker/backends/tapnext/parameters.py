from dataclasses import dataclass, field

from ..requested_model_size import RequestedModelSize


@dataclass(frozen=True, kw_only=True)
class TapNextParameters:
    """
    What only TAPNext needs: the ``parameters`` section of settings with ``backend`` ``tapnext``.

    Attributes
    ----------
    model_size : RequestedModelSize
        Size frames are resized to; none takes 256x256. The TAPNext++ 512 checkpoint needs 512x512.
    is_certainty_weighted : bool
        Whether the visibility probability is weighted by the certainty of the coordinate head, the stricter rule of the
        authors' evaluation, instead of being the score alone.
    """

    model_size: RequestedModelSize = field(default_factory=RequestedModelSize)
    is_certainty_weighted: bool = False
