from dataclasses import dataclass
from numbers import Real
from numpy.typing import NDArray

import numpy as np


@dataclass(frozen=True)
class IdealGas:
	gamma: float = 1.4

	def __post_init__(self):
		if isinstance(self.gamma, bool) or not isinstance(self.gamma, Real):
			raise TypeError(f"Specific heat ratio must be a scalar real number, got {type(self.gamma).__name__}")

		if not np.isfinite(self.gamma):
			raise ValueError("Specific heat ratio must be positive and finite")

		if self.gamma <= 1:
			raise ValueError(f"Specific heat ratio must be greater than 1: {self.gamma}")

	def pressure(self, u: NDArray[np.float64]) -> NDArray[np.float64]:
		if np.ndim(u) == 0 or np.shape(u)[-1] != 4:
			raise TypeError(f"Invalid conserved quantity vector shape: {np.shape(u)}")

		# For 1D conserved variable vectors, the density term will be a scalar. Wrap it into a Numpy array to allow for masking
		rho = np.asarray(u[..., 0], dtype=np.float64)
		if np.any(~np.isfinite(u)):
			mask = np.any(~np.isfinite(u), axis=-1)
			raise ValueError(f"Non-finite quantities at cell(s): {np.flatnonzero(mask)}")

		if np.any(mask := rho <= 0):
			raise ValueError(f"Non-positive density at cell(s): {np.flatnonzero(mask)}, densities: {rho[mask]}")

		p = np.asarray((self.gamma - 1) * (u[..., 3] - 0.5 * u[..., 1] ** 2 / rho - 0.5 * u[..., 2] ** 2 / rho), dtype=np.float64)
		if np.any(~np.isfinite(p)):
			mask = ~np.isfinite(p)
			raise ValueError(f"Non-finite pressure(s) computed at cell(s): {np.flatnonzero(mask)}")

		if np.any(mask := p <= 0):
			raise ValueError(f"Non-positive pressure(s) computed at cell(s): {np.flatnonzero(mask)}, pressures: {p[mask]}")

		return p

if __name__ == "__main__":
	air = IdealGas()
	air.pressure(np.array([[-1, 0, 0, -2.5], [0, 1, 1, 2.5], [1, 1, 1, 1]], dtype=np.float64))