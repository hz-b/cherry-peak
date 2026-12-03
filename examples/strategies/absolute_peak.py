"""Example external finder for cherry-peak."""
from dataclasses import replace

import numpy as np
from cherry_peak import MaxFinderStrategy, MaxResult, make_strategy, register_strategy


@register_strategy
class AbsolutePeakStrategy(MaxFinderStrategy):
    """Locate the maximum of the absolute signal."""

    name = "absolute_peak"

    def __init__(self):
        self._argmax = make_strategy("argmax")

    def find_max(self, x: np.ndarray, y: np.ndarray) -> MaxResult:
        magnitude = np.abs(np.asarray(y, dtype=float))
        result = self._argmax.find_max(x, magnitude)
        return replace(result, method=self.name)
