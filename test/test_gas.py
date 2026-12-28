import numpy as np
import pytest

from cylinder_crossflow.gas import IdealGas


@pytest.fixture
def air():
	return IdealGas()

def test_accepts_single_valid_state(air):
	assert np.isclose(air.evaluate(np.array([1, 0, 0, 2.5], dtype=np.float64)).pressure, 1, rtol=0, atol=1e-12)
	assert np.isclose(air.evaluate(np.array([2, 0, 0, 2.75], dtype=np.float64)).pressure, 1.1, rtol=0, atol=1e-12)
	assert np.isclose(air.evaluate(np.array([2, 0.6, -0.8, 2.75], dtype=np.float64)).pressure, 1, rtol=0, atol=1e-12)
	assert np.isclose(air.evaluate(np.array([2, -0.6, 0.8, 2.75], dtype=np.float64)).pressure, 1, rtol=0, atol=1e-12)

def test_accepts_multiple_valid_states(air):
	properties = air.evaluate(np.array([[1, 0, 0, 2.5], [2, 0, 0, 2.75], [2, 0.6, -0.8, 2.75]], dtype=np.float64))
	assert np.all(np.isclose(properties.pressure, [1, 1.1, 1], rtol=0, atol=1e-12))

def test_rejects_density_underflow_single_state(air):
	with pytest.raises(ValueError) as e:
		air.evaluate(np.array([-1, 0, 0, -2.5], dtype=np.float64))

	assert "Non-positive density at cell(s)" in str(e.value)

def test_rejects_density_underflow_multiple_states(air):
	with pytest.raises(ValueError) as e:
		air.evaluate(np.array([[-1, 0, 0, -2.5], [5, 5, 5, -100], [0, 1, 1, 0]], dtype=np.float64))

	assert "Non-positive density at cell(s)" in str(e.value)

def test_rejects_gamma_underflow():
	with pytest.raises(ValueError, match=r"Specific heat ratio must be greater than 1"):
		IdealGas(1)

	with pytest.raises(ValueError, match=r"Specific heat ratio must be greater than 1"):
		IdealGas(-1)

def test_rejects_nan_gamma():
	with pytest.raises(ValueError, match=r"Specific heat ratio must be positive and finite"):
		IdealGas(np.nan)

	with pytest.raises(ValueError, match=r"Specific heat ratio must be positive and finite"):
		IdealGas(np.inf)

@pytest.mark.parametrize("gamma", [True, "1.4", [1.4], np.array([0, 0.1, 2], dtype=np.float64)])
def test_rejects_non_scalar_gamma(gamma):
	with pytest.raises(TypeError, match=r"Specific heat ratio must be a scalar real number"):
		IdealGas(gamma)

def test_rejects_invalid_scalar_gas_constants():
	with pytest.raises(ValueError, match=r"Specific gas constant must be greater than 0"):
		IdealGas(R=0)

	with pytest.raises(ValueError, match=r"Specific gas constant must be greater than 0"):
		IdealGas(R=-5)

	with pytest.raises(ValueError, match=r"Specific gas constant must be positive and finite"):
		IdealGas(R=np.nan)

	with pytest.raises(ValueError, match=r"Specific gas constant must be positive and finite"):
		IdealGas(R=np.inf)

@pytest.mark.parametrize("gas_constant", [True, "287.05", [287.05], np.array([287.05, -12], dtype=np.float64)])
def test_rejects_invalid_gas_constant(gas_constant):
	with pytest.raises(TypeError, match=r"Specific gas constant must be a scalar real number"):
		IdealGas(R=gas_constant)

def test_rejects_pressure_underflow_single_state(air):
	with pytest.raises(ValueError) as e:
		air.evaluate(np.array([0.5, 100, 100, 0], dtype=np.float64))

	assert "Non-positive pressure at cell(s)" in str(e.value)

def test_pressure_rejects_invalid_vector_shape(air):
	with pytest.raises(ValueError, match=r"Invalid conserved quantity vector shape"):
		air.evaluate(np.array([1, 0, 0, 2.5, 7], dtype=np.float64))

	with pytest.raises(ValueError, match=r"Invalid conserved quantity vector shape"):
		air.evaluate(np.array([[1, 2, 3, 4, 5], [1, 2, 3, 4, 5]], dtype=np.float64))

def test_rejects_pressure_underflow_multiple_states(air):
	with pytest.raises(ValueError, match=r"Non-positive pressure at cell\(s\)"):
		air.evaluate(np.array([[0.5, 100, 100, 0], [1, 500, 200, 2.5], [2, 0.6, -0.8, 2.75]], dtype=np.float64))

def test_rejects_nan_single_state(air):
	with pytest.raises(ValueError, match=r"Non-finite quantities detected at cell\(s\): \[0\]"):
		air.evaluate(np.array([1, 0, np.nan, 2.5], dtype=np.float64))

def test_rejects_nan_multiple_states(air):
	with pytest.raises(ValueError, match=r"Non-finite quantities detected at cell\(s\): \[0 1\]"):
		air.evaluate(np.array([[1, 0, np.nan, 2.5], [2, np.nan, 0, 2.75], [2, 0.6, -0.8, 2.75]], dtype=np.float64))

@pytest.mark.parametrize("component", range(4))
@pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf])
def test_non_finite_input_reports_correct_cells(component, bad_value):
	air = IdealGas()
	u = np.tile([1, -0.2, 0, 2.5], (4, 1))
	u[[1, 3], component] = bad_value

	with pytest.raises(ValueError, match=r"Non-finite quantities detected at cell\(s\): \[1 3\]"):
		air.evaluate(u)

def test_multiple_non_finite_values_in_single_cell(air):
	u = np.array([1, np.nan, np.inf, 2.5])
	with pytest.raises(ValueError, match=r"Non-finite quantities detected at cell\(s\): \[0\]"):
		air.evaluate(u)

def test_properties_evaluation(air):
	properties = air.evaluate(np.array([1.2, 36, 48, 259845], dtype=np.float64))
	assert np.isclose(properties.pressure, 103338, rtol=1e-10, atol=1e-12)
	assert np.isclose(properties.temperature, 300, rtol=1e-10, atol=1e-12)
	assert np.isclose(properties.sound_speed, 347.2189511, rtol=1e-10, atol=1e-12)
	assert np.isclose(properties.internal_energy, 215287.5, rtol=1e-10, atol=1e-12)
	assert np.isclose(properties.total_enthalpy, 302652.5, rtol=1e-10, atol=1e-12)