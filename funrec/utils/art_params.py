from dataclasses import dataclass
from typing import Literal, Optional

import numpy as np


@dataclass
class ArticulationParams:
    """Articulation of a part: the joint type with its axis and, for a revolute joint, a pivot point."""
    type: Literal["revolute", "prismatic"]
    axis: np.ndarray                             # (3,) direction, stored as a unit vector
    pivot: Optional[np.ndarray] = None           # (3,) point on the axis; None for prismatic
    range: Optional[tuple[float, float]] = None  # (min, max) state, radians or metres

    def __post_init__(self):
        norm = np.linalg.norm(self.axis)
        if norm <= 1e-8:
            raise ValueError("Axis vector must be non-zero.")
        self.axis = self.axis / norm
