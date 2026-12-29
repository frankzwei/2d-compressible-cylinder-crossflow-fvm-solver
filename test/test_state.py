from cylinder_crossflow.gas import IdealGas
from cylinder_crossflow.state import Freestream, initialize_state

import numpy as np
import pytest

@pytest.fixture
def air():
	return IdealGas()

@pytest.fixture
def nondimensional_air():
	return IdealGas(1.4, 1 / 1.4)

@pytest.fixture
def freestream():
	return Freestream(0.2, 0)

def test_correct_conservative_state_non_dimensional_gas(nondimensional_air):
	u_star = Freestream(0.2, 30, deg=True).conservative_state(nondimensional_air)
	properties = nondimensional_air.evaluate(u_star)
	assert np.isclose(properties.pressure, 0.714285714285714, rtol=0, atol=1e-12)
	assert np.isclose(properties.temperature, 1, rtol=0, atol=1e-12)
	assert np.isclose(properties.sound_speed, 1, rtol=0, atol=1e-12)
	assert np.isclose(properties.internal_energy, 1.785714285714286, rtol=0, atol=1e-12)
	assert np.isclose(properties.total_enthalpy, 2.52, rtol=0, atol=1e-12)

def test_correct_conservative_state_non_dimensional_gas_custom_gamma():
	nondimensional_air = IdealGas(5 / 3, 0.6)
	u_star = Freestream(0.5, 0, deg=True).conservative_state(nondimensional_air)
	properties = nondimensional_air.evaluate(u_star)
	assert np.isclose(properties.pressure, 0.6, rtol=0, atol=1e-12)
	assert np.isclose(properties.temperature, 1, rtol=0, atol=1e-12)
	assert np.isclose(properties.sound_speed, 1, rtol=0, atol=1e-12)
	assert np.isclose(properties.internal_energy, 0.9, rtol=0, atol=1e-12)
	assert np.isclose(properties.total_enthalpy, 1.625, rtol=0, atol=1e-12)

def test_correct_momentum_components_are_computed(air):
	assert np.isclose(Freestream(0.2, 0).conservative_state(air)[1], 0.2, rtol=0, atol=1e-12)
	assert np.isclose(Freestream(0.2, 0.5 * np.pi).conservative_state(air)[2], 0.2, rtol=0, atol=1e-12)

	u_star = Freestream(0.2, np.pi / 6).conservative_state(air)
	assert np.isclose(u_star[1], 0.2 * np.cos(np.pi / 6), rtol=0, atol=1e-12)
	assert np.isclose(u_star[2], 0.1, rtol=0, atol=1e-12)

def test_freestream_rejects_invalid_mach_numbers():
	with pytest.raises(ValueError, match=r"Mach number must be greater than or equal to 0: -1"):
		Freestream(-1, 0)

	with pytest.raises(ValueError, match=r"Mach number must be finite"):
		Freestream(np.nan, 0)

	with pytest.raises(ValueError, match=r"Mach number must be finite"):
		Freestream(np.inf, 0)

	with pytest.raises(ValueError, match=r"Mach number must be finite"):
		Freestream(-np.inf, 0)

@pytest.mark.parametrize("bad_alpha", [np.nan, np.inf, -np.inf])
def test_freestream_rejects_invalid_angles(bad_alpha):
	with pytest.raises(ValueError, match=r"Angle must be finite"):
		Freestream(0.2, bad_alpha)

@pytest.mark.parametrize("mach_number", [0.2, 0])
def test_total_energy_rotationally_invariant(air, mach_number):
	u1 = Freestream(mach_number, 40, deg=True).conservative_state(air)
	u2 = Freestream(mach_number, -40, deg=True).conservative_state(air)

	assert np.isclose(u1[3], u2[3], rtol=0, atol=1e-12)
	assert np.isclose(u1[3], 1 / (air.gamma * (air.gamma - 1)) + 0.5 * mach_number ** 2, rtol=0, atol=1e-12)

def test_freestream_angle_deg_and_radians_gives_same_total_energy(air):
	assert np.isclose(Freestream(0.2, 30, deg=True).conservative_state(air)[3], Freestream(0.2, np.pi / 6).conservative_state(air)[3], rtol=0, atol=1e-12)

def test_zero_mach_gives_zero_momentum(air):
	u_star = Freestream(0, 0).conservative_state(air)
	assert np.isclose(u_star[1], 0, rtol=0, atol=1e-12) and np.isclose(u_star[2], 0, rtol=0, atol=1e-12)

@pytest.mark.parametrize("n_cells", [True, 0.5, "100", np.nan, np.inf, [100, 200], np.array([0.2, 0.5])])
def test_domain_initialize_rejects_non_integer_cell_count(air, freestream, n_cells):
	with pytest.raises(TypeError, match=r"Number of cells must be an integer"):
		initialize_state(n_cells, freestream.conservative_state(air))

@pytest.mark.parametrize("n_cells", [0, -1])
def test_domain_initialize_rejects_negative_cell_count(air, freestream, n_cells):
	with pytest.raises(ValueError, match=r"Number of cells must be a positive integer"):
		initialize_state(n_cells, freestream.conservative_state(air))

def test_domain_initialize_rejects_incorrect_conservative_vector_shape():
	with pytest.raises(ValueError, match=r"Expected shape \(4,\) for conservative state vector"):
		initialize_state(100, np.array([1, 2, 3, 4, 5], dtype=np.float64))

def test_domain_initialize_correct_shape(air, freestream):
	assert initialize_state(1000, freestream.conservative_state(air)).shape == (1000, 4)

def test_modifying_cell_leaves_other_cells_unchanged(air, freestream):
	original = initialize_state(100, freestream.conservative_state(air))
	duplicate = original.copy()

	# Modify original array, check if remaining cells match with copied array
	original[0, :] = 0
	assert np.all(original[1:, :] == duplicate[1:, :])