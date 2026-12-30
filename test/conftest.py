from importlib import resources

import numpy as np
import pytest

from cylinder_crossflow.gas import IdealGas
from cylinder_crossflow.grid import Face, Mesh, build_faces, read_mesh
from cylinder_crossflow.state import Freestream


@pytest.fixture
def air():
	return IdealGas()

@pytest.fixture
def nondimensional_air():
	return IdealGas(1.4, 1 / 1.4)

@pytest.fixture
def u_star():
	return np.array([2, 0.6, -0.8, 2.75], dtype=np.float64)

@pytest.fixture
def freestream():
	return Freestream(0.2, 0)

@pytest.fixture(scope="module")
def inviscid_mesh() -> Mesh:
	resource_file = resources.files("test").joinpath("resources", "inviscid.msh")
	with resources.as_file(resource_file) as file:
		return read_mesh(file)

@pytest.fixture(scope="module")
def inviscid_mesh_faces(inviscid_mesh) -> dict[tuple[int, int], Face]:
	return build_faces(inviscid_mesh)