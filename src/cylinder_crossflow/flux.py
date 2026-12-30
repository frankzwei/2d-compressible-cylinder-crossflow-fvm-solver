"""
Perform physical inviscid flux calculations
"""

from numpy.typing import NDArray

import numpy as np

from cylinder_crossflow.gas import IdealGas


def _validate_unit_normal(unit_normal: NDArray[np.float64]) -> None:
	"""Validate the unit normal vector array. This method requires the last dimension of the
	array to be 2, all normal vector components are finite, and their magnitude is one.

	:param unit_normal: The array of unit normal vector components.
	:raises ValueError: If the unit normal array has the wrong shape.
	:raises ValueError: If the unit normal array contains non-finite values.
	:raises ValueError: If the vector magnitude is not close to one.
	"""
	if unit_normal.ndim == 0 or unit_normal.shape[-1] != 2:
		raise ValueError(f"Invalid unit normal array shape: {unit_normal.shape}")

	if np.any(invalid := ~np.isfinite(unit_normal)):
		bad_cells = np.any(invalid, axis=-1)
		raise ValueError(f"Non-finite unit normal components: {np.flatnonzero(bad_cells)}")

	norms = np.linalg.norm(unit_normal, axis=-1)
	if np.any(invalid := ~np.isclose(norms, 1, rtol=0, atol=1e-12)):
		raise ValueError(f"Normal vector magnitude is not one: {np.flatnonzero(invalid)}")

def cartesian_fluxes(u: NDArray[np.float64], gas: IdealGas) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
	"""Compute the inviscid X and Y direction fluxes in Cartesian coordinates.

	:param u: The conservative state vector.
	:param gas: The fluid.
	:return: The X and Y inviscid fluxes.
	"""
	properties = gas.evaluate(u)
	F = np.stack(
		(
			u[..., 1],
			u[..., 1] ** 2 / u[..., 0] + properties.pressure,
			u[..., 1] * u[..., 2] / u[..., 0],
			u[..., 1] * properties.total_enthalpy
		),
		axis=-1
	)

	G = np.stack(
		(
			u[..., 2],
			u[..., 1] * u[..., 2] / u[..., 0],
			u[..., 2] ** 2 / u[..., 0] + properties.pressure,
			u[..., 2] * properties.total_enthalpy
		),
		axis=-1
	)

	return F, G

def normal_flux(u: NDArray[np.float64], unit_normal: NDArray[np.float64], gas: IdealGas) -> NDArray[np.float64]:
	"""Compute the physical inviscid flux in the direction of the unit normal.

	The final axis of each input array contains the vector components. All leading dimensions must be
	compatible for broadcasting. This allows a single conservative state to be evaluated against multiple
	unit normals, multiple states against a single unit normal, or multiple states against their
	corresponding unit normals.

	:param u: The conservative state array of shape (..., 4).
	:param unit_normal: The array of unit normals of shape (..., 2).
	:param gas: The ideal gas fluid.
	:return: The normal flux through the surface.
	"""
	_validate_unit_normal(unit_normal)
	properties = gas.evaluate(u)

	nx = unit_normal[..., 0]
	ny = unit_normal[..., 1]

	# Compute normal velocity
	un = (u[..., 1] * nx + u[..., 2] * ny) / u[..., 0]
	nx, ny, un = np.broadcast_arrays(nx, ny, un)  # Broadcast arrays into common shape for stacking

	# Separate the pressure term matrix for readability
	p_matrix = np.stack((np.zeros_like(nx, dtype=np.float64), nx, ny, un), axis=-1)
	return un[..., None] * u + properties.pressure[..., None] * p_matrix