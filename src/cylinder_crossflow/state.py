"""
Configure freestream properties and conservative vector state initialization
"""

from dataclasses import KW_ONLY, InitVar, dataclass
from numpy.typing import NDArray

import math
import numpy as np

from cylinder_crossflow.gas import IdealGas
from cylinder_crossflow.util import _validate_scalar_float


@dataclass(frozen=True)
class Freestream:
	mach: float = 0.2
	alpha: float = 0

	_: KW_ONLY
	deg: InitVar[bool] = False

	def __post_init__(self, deg: bool) -> None:
		_validate_scalar_float(self.mach, "mach number", 0, inclusive=True)
		_validate_scalar_float(self.alpha, "angle")

		if deg:
			object.__setattr__(self, "alpha", math.radians(self.alpha))

	def conservative_state(self, gas: IdealGas) -> NDArray[np.float64]:
		"""Construct the non-dimensional conservative state vector for the freestream.

		:param gas: The fluid in the farfield.
		:return: The non-dimensional conservative state vector with size (4,).
		"""
		return np.array(
			[
				1,
				self.mach * np.cos(self.alpha),
				self.mach * np.sin(self.alpha),
				1 / (gas.gamma * (gas.gamma - 1)) + 0.5 * self.mach ** 2
			],
			dtype=np.float64
		)

def initialize_state(n_cells: int, u_star: NDArray[np.float64]) -> NDArray[np.float64]:
	if isinstance(n_cells, bool) or (not isinstance(n_cells, int) and not isinstance(n_cells, np.integer)):
		raise TypeError(f"Number of cells must be an integer, got {type(n_cells).__name__}")

	if n_cells <= 0:
		raise ValueError(f"Number of cells must be a positive integer: {n_cells}")

	if u_star.shape != (4,):
		raise ValueError(f"Expected shape (4,) for conservative state vector, got {u_star.shape}")

	return np.tile(u_star, (n_cells, 1))