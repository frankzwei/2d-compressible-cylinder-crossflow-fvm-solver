import numpy as np
import pytest

from cylinder_crossflow.flux import cartesian_fluxes, normal_flux
from cylinder_crossflow.gas import IdealGas


STATES = np.array([[1, 0, 0, 2.5], [2, 0.6, -0.8, 2.75]])
NORMALS = np.array([[0.6, 0.8], [0.8, 0.6]])


@pytest.fixture
def air():
	return IdealGas(1.4, 1 / 1.4)

@pytest.fixture
def u_star():
	return np.array([2, 0.6, -0.8, 2.75], dtype=np.float64)

def test_cartesian_flux_single_conservative_state_vector(air):
	u = np.array([2, 0.6, -0.8, 2.75], dtype=np.float64)
	F, G = cartesian_fluxes(u, air)
	assert F.shape == u.shape
	assert G.shape == u.shape

def test_cartesian_flux_multiple_conservative_state_vectors(air):
	u = np.array([[1, 0, 0, 2.5], [2, 0, 0, 2.75], [2, 0.6, -0.8, 2.75]], dtype=np.float64)
	F, G = cartesian_fluxes(u, air)
	assert F.shape == u.shape
	assert G.shape == u.shape

@pytest.mark.parametrize("u", [STATES[0], STATES], ids=["single-state", "multiple-states"])
@pytest.mark.parametrize("unit_normal", [NORMALS[0], NORMALS], ids=["single-normal", "multiple-normals"])
def test_normal_flux_returns_correct_shapes(air, u, unit_normal):
	expected = np.broadcast_shapes(u.shape[:-1], unit_normal.shape[:-1]) + (4,)
	assert normal_flux(u, unit_normal, air).shape == expected

def test_inviscid_flux_computation(u_star, air):
	F_star, G_star = cartesian_fluxes(u_star, air)
	np.testing.assert_allclose(F_star, [0.6, 1.18, -0.24, 1.125], rtol=0, atol=1e-12)
	np.testing.assert_allclose(G_star, [-0.8, -0.24, 1.32, -1.5], rtol=0, atol=1e-12)

	np.testing.assert_allclose(normal_flux(u_star, np.array([0.8, 0.6]), air), [0, 0.8, 0.6, 0], rtol=0, atol=1e-12)
	np.testing.assert_allclose(normal_flux(u_star, np.array([0.6, 0.8]), air), [-0.28, 0.516, 0.912, -0.525], rtol=0, atol=1e-12)

@pytest.mark.parametrize("unit_normal", [np.zeros(2), np.array([1, 1]), np.array([2, 0])])
def test_reject_normal_vectors_with_non_unit_magnitude(u_star, air, unit_normal):
	with pytest.raises(ValueError, match=r"Normal vector magnitude is not one: \[0\]"):
		normal_flux(u_star, unit_normal, air)

@pytest.mark.parametrize("unit_normal", [np.array([np.nan, 1]), np.array([-1, np.inf]), np.array([0, -np.inf])])
def test_reject_non_finite_normal_vector_components(u_star, air, unit_normal):
	with pytest.raises(ValueError, match=r"Non-finite unit normal components: \[0\]"):
		normal_flux(u_star, unit_normal, air)

@pytest.mark.parametrize("unit_normal", [np.array(1.0), np.array([1, 0, 0]), np.array([1, -1, 0.5])])
def test_reject_normal_vectors_incorrect_shape(u_star, air, unit_normal):
	with pytest.raises(ValueError, match=r"Invalid unit normal array shape"):
		normal_flux(u_star, unit_normal, air)