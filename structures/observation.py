from dataclasses import dataclass
from .locator import Box


@dataclass
class Observation:
    classe: str
    score: float
    frame: int
    locator: Box
    objectID: int
    flag: str
