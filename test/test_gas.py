import numpy as np
import pytest

from cylinder_crossflow.gas import IdealGas


@pytest.fixture
def air():
	return IdealGas()

def test_accepts_single_valid_state(air):
	assert np.isclose(air.pressure(np.array([1, 0, 0, 2.5], dtype=np.float64)), 1, rtol=0, atol=1e-12)
	assert np.isclose(air.pressure(np.array([2, 0, 0, 2.75], dtype=np.float64)), 1.1, rtol=0, atol=1e-12)
	assert np.isclose(air.pressure(np.array([2, 0.6, -0.8, 2.75], dtype=np.float64)), 1, rtol=0, atol=1e-12)
	assert np.isclose(air.pressure(np.array([2, -0.6, 0.8, 2.75], dtype=np.float64)), 1, rtol=0, atol=1e-12)

def test_accepts_multiple_valid_states(air):
	pressures = air.pressure(np.array([[1, 0, 0, 2.5], [2, 0, 0, 2.75], [2, 0.6, -0.8, 2.75]], dtype=np.float64))
	assert np.all(np.isclose(pressures, [1, 1.1, 1], rtol=0, atol=1e-12))

def test_rejects_density_underflow_single_state(air):
	with pytest.raises(ValueError) as e:
		air.pressure(np.array([-1, 0, 0, -2.5], dtype=np.float64))

	assert "Non-positive density at cell(s)" in str(e.value)

def test_rejects_density_underflow_multiple_states(air):
	with pytest.raises(ValueError) as e:
		air.pressure(np.array([[-1, 0, 0, -2.5], [5, 5, 5, -100], [0, 1, 1, 0]], dtype=np.float64))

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

def test_rejects_pressure_underflow_single_state(air):
	with pytest.raises(ValueError) as e:
		air.pressure(np.array([0.5, 100, 100, 0], dtype=np.float64))

	assert "Non-positive pressure(s) computed" in str(e.value)

def test_pressure_rejects_invalid_vector_shape(air):
	with pytest.raises(TypeError, match=r"Invalid conserved quantity vector shape"):
		air.pressure(np.array([1, 0, 0, 2.5, 7], dtype=np.float64))

	with pytest.raises(TypeError, match=r"Invalid conserved quantity vector shape"):
		air.pressure(np.array([[1, 2, 3, 4, 5], [1, 2, 3, 4, 5]], dtype=np.float64))

def test_rejects_pressure_underflow_multiple_states(air):
	with pytest.raises(ValueError) as e:
		air.pressure(np.array([[0.5, 100, 100, 0], [1, 500, 200, 2.5], [2, 0.6, -0.8, 2.75]], dtype=np.float64))

	assert "Non-positive pressure(s) computed" in str(e.value)

def test_rejects_nan_single_state(air):
	with pytest.raises(ValueError) as e:
		air.pressure(np.array([1, 0, np.nan, 2.5], dtype=np.float64))

	assert "Non-finite quantities at cell(s)" in str(e.value)

def test_rejects_nan_multiple_states(air):
	with pytest.raises(ValueError) as e:
		air.pressure(np.array([[1, 0, np.nan, 2.5], [2, np.nan, 0, 2.75], [2, 0.6, -0.8, 2.75]], dtype=np.float64))

	assert "Non-finite quantities at cell(s)" in str(e.value)