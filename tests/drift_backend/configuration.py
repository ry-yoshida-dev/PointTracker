from dataclasses import dataclass


@dataclass(frozen=True)
class DriftConfiguration:
    score: float
