from dataclasses import dataclass

from .graph_specification import GraphSpecification


@dataclass(frozen=True, eq=False)
class LoadedGraphs[ConfigurationT]:
    """
    The graphs of a checkpoint as PyTorch modules, with the configuration the tracking logic around them needs.

    Attributes
    ----------
    configuration : ConfigurationT
        Backend-specific configuration read from the checkpoint, saved with an export.
    graphs : tuple[GraphSpecification, ...]
        Every graph of the model.

    Raises
    ------
    ValueError
        If two graphs share a role.
    """

    configuration: ConfigurationT
    graphs: tuple[GraphSpecification, ...]

    def __post_init__(self) -> None:
        roles: list[str] = [graph.role for graph in self.graphs]
        if len(set(roles)) != len(roles):
            raise ValueError(f"graph roles must be unique. got {roles}")
