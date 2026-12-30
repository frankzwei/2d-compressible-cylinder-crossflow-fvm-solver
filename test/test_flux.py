import numpy as np
import pytest

from cylinder_crossflow.flux import cartesian_fluxes, normal_flux
from cylinder_crossflow.state import Freestream


STATES = np.array([[1, 0, 0, 5], [2, 0.6, -0.8, 2.75]])
NORMALS = np.array([[0.8, 0.6], [0.6, 0.8]])


def test_cartesian_flux_single_conservative_state_vector(nondimensional_air):
	u = np.array([2, 0.6, -0.8, 2.75], dtype=np.float64)
	F, G = cartesian_fluxes(u, nondimensional_air)
	assert F.shape == u.shape
	assert G.shape == u.shape

def test_cartesian_flux_multiple_conservative_state_vectors(nondimensional_air):
	u = np.array([[1, 0, 0, 2.5], [2, 0, 0, 2.75], [2, 0.6, -0.8, 2.75]], dtype=np.float64)
	F, G = cartesian_fluxes(u, nondimensional_air)
	assert F.shape == u.shape
	assert G.shape == u.shape

@pytest.mark.parametrize("u", [STATES[0], STATES], ids=["single-state", "multiple-states"])
@pytest.mark.parametrize("unit_normal", [NORMALS[0], NORMALS], ids=["single-normal", "multiple-normals"])
def test_normal_flux_returns_correct_shapes(nondimensional_air, u, unit_normal):
	expected = np.broadcast_shapes(u.shape[:-1], unit_normal.shape[:-1]) + (4,)
	assert normal_flux(u, unit_normal, nondimensional_air).shape == expected

def test_correct_normal_flux_computed(nondimensional_air):
	Fn = normal_flux(STATES, NORMALS, nondimensional_air)
	np.testing.assert_allclose(Fn, [[0, 1.6, 1.2, 0], [-0.28, 0.516, 0.912, -0.525]], rtol=0, atol=1e-12)

def test_inviscid_flux_computation(u_star, nondimensional_air):
	F_star, G_star = cartesian_fluxes(u_star, nondimensional_air)
	np.testing.assert_allclose(F_star, [0.6, 1.18, -0.24, 1.125], rtol=0, atol=1e-12)
	np.testing.assert_allclose(G_star, [-0.8, -0.24, 1.32, -1.5], rtol=0, atol=1e-12)

	np.testing.assert_allclose(normal_flux(u_star, np.array([0.8, 0.6]), nondimensional_air), [0, 0.8, 0.6, 0], rtol=0, atol=1e-12)
	np.testing.assert_allclose(normal_flux(u_star, np.array([0.6, 0.8]), nondimensional_air), [-0.28, 0.516, 0.912, -0.525], rtol=0, atol=1e-12)

@pytest.mark.parametrize("unit_normal", [np.zeros(2), np.array([1, 1]), np.array([2, 0])])
def test_reject_normal_vectors_with_non_unit_magnitude(u_star, nondimensional_air, unit_normal):
	with pytest.raises(ValueError, match=r"Normal vector magnitude is not one: \[0\]"):
		normal_flux(u_star, unit_normal, nondimensional_air)

def test_reject_normal_vectors_reports_correct_faces(u_star, nondimensional_air):
	unit_normal = np.array([[1, 0], [2, 0], [0, 1], [0, 0]], dtype=np.float64)
	with pytest.raises(ValueError, match=r"Normal vector magnitude is not one: \[1 3\]"):
		normal_flux(u_star, unit_normal, nondimensional_air)

@pytest.mark.parametrize("unit_normal", [np.array([np.nan, 1]), np.array([-1, np.inf]), np.array([0, -np.inf])])
def test_reject_non_finite_normal_vector_components(u_star, nondimensional_air, unit_normal):
	with pytest.raises(ValueError, match=r"Non-finite unit normal components: \[0\]"):
		normal_flux(u_star, unit_normal, nondimensional_air)

@pytest.mark.parametrize("unit_normal", [np.array(1.0), np.array([1, 0, 0]), np.array([1, -1, 0.5])])
def test_reject_normal_vectors_incorrect_shape(u_star, nondimensional_air, unit_normal):
	with pytest.raises(ValueError, match=r"Invalid unit normal array shape"):
		normal_flux(u_star, unit_normal, nondimensional_air)

def test_normal_flux_consistent_with_cartesian_fluxes(u_star, nondimensional_air):
	F, G = cartesian_fluxes(u_star, nondimensional_air)
	np.testing.assert_allclose(normal_flux(u_star, np.array([1, 0]), nondimensional_air), F, rtol=0, atol=1e-12)
	np.testing.assert_allclose(normal_flux(u_star, np.array([0, 1]), nondimensional_air), G, rtol=0, atol=1e-12)

def test_normal_flux_reversal_identity(u_star, nondimensional_air):
	np.testing.assert_allclose(
		normal_flux(u_star, np.array([0.6, 0.8]), nondimensional_air),
		-normal_flux(u_star, np.array([-0.6, -0.8]), nondimensional_air),
		rtol=0,
		atol=1e-12
	)

def test_normal_flux_projection_identity(u_star, nondimensional_air):
	F, G = cartesian_fluxes(u_star, nondimensional_air)
	np.testing.assert_allclose(normal_flux(u_star, np.array([0.6, 0.8]), nondimensional_air), 0.6 * F + 0.8 * G, rtol=0, atol=1e-12)

@pytest.mark.parametrize("alpha", [0, 30, 60, 90])
def test_freestream_preservation_identity(alpha, nondimensional_air, inviscid_mesh, inviscid_mesh_faces):
	# Compute freestream conservative state
	u_star = Freestream(0.2, alpha, deg=True).conservative_state(nondimensional_air)

	unit_normal = np.array([face.unit_normal for face in inviscid_mesh_faces.values()], dtype=np.float64)
	lengths = np.array([face.length for face in inviscid_mesh_faces.values()], dtype=np.float64)
	contributions = normal_flux(u_star, unit_normal, nondimensional_air) * lengths[:, None]

	owners = np.array([face.owner for face in inviscid_mesh_faces.values()], dtype=np.int64)
	neighbors = np.array([-1 if face.neighbor is None else face.neighbor for face in inviscid_mesh_faces.values()], dtype=np.int64)
	interior_mask = neighbors != -1

	residuals = np.zeros((inviscid_mesh.fluid.shape[0], 4), dtype=np.float64)
	np.add.at(residuals, owners, contributions)
	np.subtract.at(residuals, neighbors[interior_mask], contributions[interior_mask])

	residuals = np.linalg.norm(residuals, axis=1)
	np.testing.assert_allclose(residuals, 0, rtol=0, atol=1e-12)