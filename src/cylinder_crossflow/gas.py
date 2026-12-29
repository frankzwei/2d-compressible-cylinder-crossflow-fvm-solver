from dataclasses import dataclass
from numpy.typing import NDArray

import numpy as np

from cylinder_crossflow.util import _validate_positive, _validate_positive_finite, _validate_scalar_float


def _validate_conservative_state(u: NDArray[np.float64]) -> None:
	if u.ndim == 0 or u.shape[-1] != 4:
		raise ValueError(f"Invalid conserved quantity vector shape: {u.shape}")

	if np.any(invalid := ~np.isfinite(u)):
		bad_cells = np.any(invalid, axis=-1)
		raise ValueError(f"Non-finite quantities detected at cell(s): {np.flatnonzero(bad_cells)}")

	# Density is already finite, validate all densities are positive
	_validate_positive(u[..., 0], "density")

@dataclass
class ThermodynamicProperties:
	pressure: NDArray[np.float64]
	temperature: NDArray[np.float64]
	sound_speed: NDArray[np.float64]
	internal_energy: NDArray[np.float64]
	total_enthalpy: NDArray[np.float64]

@dataclass(frozen=True)
class IdealGas:
	gamma: float = 1.4
	R: float = 287.05

	def __post_init__(self):
		_validate_scalar_float(self.gamma, "specific heat ratio", 1)
		_validate_scalar_float(self.R, "specific gas constant", 0)
		
	def evaluate(self, u: NDArray[np.float64]) -> ThermodynamicProperties:
		_validate_conservative_state(u)

		rho = np.asarray(u[..., 0], dtype=np.float64)
		p = np.asarray((self.gamma - 1) * (u[..., 3] - 0.5 * u[..., 1] ** 2 / rho - 0.5 * u[..., 2] ** 2 / rho), dtype=np.float64)
		_validate_positive_finite(p, "pressure")

		# Compute additional thermodynamic properties
		a = np.sqrt(self.gamma * p / rho)
		T = p / (self.R * rho)
		e = p / ((self.gamma - 1) * rho)
		H = (u[..., 3] + p) / rho

		return ThermodynamicProperties(p, T, a, e, H)