from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class MaxResult:
    """
    Standard result for any max-finder strategy.

    peak_index : int
        Index in the original (non-upsampled) y-array where the peak is reported.
    peak_x : float
        Estimated position in x units. This can lie between measured samples.
    peak_y : float
        Estimated signal or filter response height at peak_x, depending on the method.
    score : float | None
        Optional quality/score from the strategy (e.g., convolution maximum).
    method : str
        Short name/identifier of the strategy used.
    extra : dict
        Free-form bag for strategy-specific diagnostics.
    """
    peak_index: int
    peak_x: float
    peak_y: float
    score: float | None
    method: str
    extra: dict[str, Any] = field(default_factory=dict)

