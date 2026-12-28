from dataclasses import InitVar, dataclass, field
from itertools import islice
from numpy.typing import NDArray
from pathlib import Path

import gmsh
import numpy as np


# All fluid surfaces should be meshed with quadrilateral elements and all wall boundaries must contain line elements. Only
# first order elements are permitted
EXPECTED_REGIONS = {"wall": (1, 2), "farfield": (1, 2), "fluid": (2, 4)}

@dataclass
class Face:
	node_xy: InitVar[NDArray[np.float64]]

	nodes: tuple[int, int]		 # Directed pair of nodes corresponding to the owner cell, direction dictated by counterclockwise traversal
	owner: int					 # Index of the owner cell
	neighbor: int | None = None	 # Index of the second cell touching the face
	boundary: str | None = None  # Either `wall`, `farfield`, or `None` for an interior face

	# Face geometry metrics
	midpoint: NDArray[np.float64] = field(init=False)
	length: float = field(init=False)
	unit_normal: NDArray[np.float64] = field(init=False)

	def __post_init__(self, node_xy: NDArray[np.float64]) -> None:
		edge_vec = node_xy[self.nodes[1]] - node_xy[self.nodes[0]]

		self.length = np.linalg.norm(edge_vec)
		if self.length <= 0:
			raise ValueError(
				f"Computed non-positive face length for nodes: {_undirected_edge_key(self.nodes[0], self.nodes[1])} "
				f"in parent cell {self.owner}"
			)

		self.unit_normal = np.array([edge_vec[1], -edge_vec[0]], dtype=np.float64) / self.length
		if not np.isclose(np.linalg.norm(self.unit_normal), 1, rtol=0, atol=1e-12):
			raise ValueError(
				f"Outward unit normal vector does not have unit length for face with nodes: "
				f"{_undirected_edge_key(self.nodes[0], self.nodes[1])} in parent cell {self.owner}"
			)

		self.midpoint = node_xy[self.nodes[0]] + 0.5 * edge_vec

@dataclass
class Mesh:
	fluid: NDArray[np.int64]	  # (_, 4) array of four node indices defining each fluid cell
	wall: NDArray[np.int64]		  # (_, 2) array of two node indices defining each cylinder wall
	farfield: NDArray[np.int64]	  # (_, 2) array of two node indices defining each far-field edge
	node_xy: NDArray[np.float64]  # (_, 2) array containing XY coordinates of each node

def _undirected_edge_key(i: int, j: int) -> tuple[int, int]:
	return min(i, j), max(i, j)

def _shoelace_terms(x: NDArray[np.float64], y: NDArray[np.float64]) -> NDArray[np.float64]:
	return x * np.roll(y, -1) - np.roll(x, -1) * y

def read_mesh(filename: str | Path) -> Mesh:
	if not (path := Path(filename).expanduser().resolve()).is_file():
		raise FileNotFoundError(f"Missing Gmsh file {path}")

	gmsh.initialize()
	gmsh.clear()
	try:
		gmsh.open(str(path))

		# Retrieve all nodes in the mesh
		node_tags, xyz_coords, _ = gmsh.model.mesh.get_nodes()
		xy_coords = np.reshape(xyz_coords, (-1, 3))[:, :2].copy()
		tag_to_index: dict[int, int] = {int(tag): i for i, tag in enumerate(node_tags)}  # Convert node tags to their array index

		regions: dict[str, NDArray[np.int64]] = {}
		for dim, group_tag in gmsh.model.get_physical_groups():
			name: str = gmsh.model.get_physical_name(dim, group_tag)  # Name of the physical group
			tags = gmsh.model.get_entities_for_physical_group(dim, group_tag)  # All entity tags (cells and curves) associated with the physical group

			# List of 2D connectivity arrays. Each list entry corresponds to a unique element type (e.g., Quadrilateral). Each numpy
			# array corresponds to the nodes of that element in counterclockwise order
			elements: list[NDArray[np.int64]] = []
			for entity_tag in tags:
				_, elem_tags, elem_node_tags = gmsh.model.mesh.get_elements(dim, entity_tag)
				if len(elem_tags) == 0:
					raise ValueError(f"Entity {entity_tag} in physical group {name} contains no elements")

				for element_tags, connectivity in zip(elem_tags, elem_node_tags):
					# Vector of nodes for each element in counterclockwise order. Number of columns matches number
					# of nodes. For example, a quadrilateral element will have shape (N, 4) for N quadrilateral elements
					elem_indices: NDArray[np.int64] = np.fromiter(
						(tag_to_index[int(tag)] for tag in connectivity),
						dtype=np.int64,
						count=len(connectivity)
					).reshape(len(element_tags), -1)
					if (dim, elem_indices.shape[1]) != EXPECTED_REGIONS[name]:
						raise ValueError(
							f"Unexpected element configuration for physical group {name}, must "
							f"have (dim, nodes)={EXPECTED_REGIONS[name]}"
						)

					elements.append(elem_indices)

			if not elements:
				raise ValueError(f"The physical group {name} contains no elements")

			regions[name] = np.vstack(elements)

		# Validate input mesh to ensure all regions exist in the model
		missing = EXPECTED_REGIONS.keys() - regions.keys()
		if missing:
			raise ValueError(f"Missing physical groups: {missing}")

		return Mesh(**regions, node_xy=xy_coords)
	finally:
		gmsh.finalize()

def build_faces(mesh: Mesh) -> dict[tuple[int, int], Face]:
	# Store all faces with their relevant nodes as the key. Each node pair is unordered, meaning the traversal direction
	# has been removed
	faces: dict[tuple[int, int], Face] = {}
	for cell_id, cell in enumerate(mesh.fluid):
		n1, n2, n3, n4 = map(int, cell)

		# Cell nodes are ordered in counterclockwise direction
		for i, j in ((n1, n2), (n2, n3), (n3, n4), (n4, n1)):
			key = _undirected_edge_key(i, j)
			if key not in faces:
				faces[key] = Face(nodes=(i, j), owner=cell_id, node_xy=mesh.node_xy)
				continue

			# Get the pre-existing face, it must already have a directed node entry and owning cell
			face = faces[key]

			# If a neighbor has already been set, then this cell face touches multiple neighboring cells
			if face.neighbor is not None:
				raise ValueError(f"Edge {key} along cell {cell_id} has more than one neighboring cell")

			# The face cannot be neighbors with itself and must have an edge directivity in the opposite direction
			if face.owner == cell_id or face.nodes != (j, i):
				raise ValueError(f"Invalid shared edge orientation for {key}")

			face.neighbor = cell_id

	for name, edges in (("wall", mesh.wall), ("farfield", mesh.farfield)):
		# Edges is an N x 2 array containing the directed nodes for each edge in the wall or farfield boundary
		# Loop through each edge, retrieve its starting and terminating node, and assign the bounedary value to
		# the associated face
		for i, j in edges:
			key = _undirected_edge_key(i, j)

			# Check whether the face is stored. If no face is present, then an error occurred previously and the
			# boundary does not exist as a face in the mesh
			face = faces.get(key)
			if face is None:
				raise ValueError(f"Unregistered face {key} in boundary {name}")

			# If another cell neighbors this face, the face cannot be a boundary face
			if face.neighbor is not None:
				raise ValueError(f"An interior face {key} would've been marked as {name}")

			# Each face can only map to a single boundary
			if face.boundary is not None:
				raise ValueError(f"Duplicate boundary assignment for face {key} in boundary {name}")

			face.boundary = name

	for face in faces.values():
		if face.neighbor is None and face.boundary is None:
			raise ValueError(f"Missing boundary assignment for face {face.nodes}")

	return faces

def cell_areas(mesh: Mesh) -> NDArray[np.float64]:
	areas = np.empty(mesh.fluid.shape[0], dtype=np.float64)
	for cell_id, cell in enumerate(mesh.fluid):
		# Get the XY coordinates of all nodes in the cell, ordered in counterclockwise direction
		xy_coords = mesh.node_xy[cell, :]
		x = xy_coords[:, 0]
		y = xy_coords[:, 1]

		# Shoelace formula to compute area
		twice_area = np.sum(_shoelace_terms(x, y))
		if twice_area == 0:
			raise ValueError(f"Cell {cell_id} computed zero area, regenerate the mesh and eliminate this degenerate cell")

		if twice_area < 0:
			raise ValueError(f"Cell {cell_id} nodes are ordered clockwise. All nodes for this solver must adhere to counterclockwise order")

		areas[cell_id] = 0.5 * twice_area

	return areas

def cell_centroids(mesh: Mesh, areas: NDArray[np.float64]) -> NDArray[np.float64]:
	centroids = np.empty((areas.shape[0], 2), dtype=np.float64)
	for cell_id, (cell, area) in enumerate(zip(mesh.fluid, areas)):
		xy_coords = mesh.node_xy[cell, :]

		# Compute centroid coordinates, transpose XY node coordinates such that it is (2 x N) and matrix multiply
		# against the terms used in the shoelace determinant, which is size (N,)
		centroids[cell_id, :] = (xy_coords + np.roll(xy_coords, -1, axis=0)).T @ _shoelace_terms(xy_coords[:, 0], xy_coords[:, 1]) / (6 * area)

	return centroids

def validate_geometry(mesh: Mesh, faces: dict[tuple[int, int], Face], centroids: NDArray[np.float64]) -> None:
	closure_residuals = np.zeros((mesh.fluid.shape[0], 2), dtype=np.float64)
	for face_id, face in enumerate(faces.values()):
		xy_coords = mesh.node_xy[list(face.nodes), :]
		start_length = np.linalg.norm(face.midpoint - xy_coords[0, :])
		end_length = np.linalg.norm(xy_coords[1, :] - face.midpoint)
		if (not np.isclose(start_length, end_length, rtol=0, atol=1e-12) or
		    not np.isclose(start_length, 0.5 * face.length, rtol=0, atol=1e-12) or
			not np.isclose(end_length, 0.5 * face.length, rtol=0, atol=1e-12)
		):
			raise ValueError(f"Face {face_id} has a computed midpoint coordinate {face.midpoint} that is not equidistant to both endpoints")

		edge_vec = xy_coords[1, :] - xy_coords[0, :]
		if not np.isclose(np.dot(edge_vec, face.unit_normal), 0, rtol=0, atol=1e-12):
			raise ValueError(f"Face {face_id} has non-orthogonal unit normal vector to the face vector")

		# Validate owner orientation. The unit vector should point in the same direction as the vector from the owner cell to the face midpoint
		owner_vec = face.midpoint - centroids[face.owner]
		if np.dot(owner_vec, face.unit_normal) <= 0:
			raise ValueError(f"Face {face_id} contains a unit normal vector that is not oriented outwards of the owning cell")

		# Validate neighbor orientation. The unit vector should point in the opposite direction as the vector from the neighboring cell to the face midpoint
		if face.neighbor is not None:
			neighbor_vec = face.midpoint - centroids[face.neighbor]
			if np.dot(neighbor_vec, face.unit_normal) >= 0:
				raise ValueError(f"Face {face_id} contains a unit normal vector that is not oriented towards the neighboring cell")

		# Update cell closure residuals
		contribution = face.length * face.unit_normal
		closure_residuals[face.owner, :] += contribution
		if face.neighbor is not None:
			closure_residuals[face.neighbor, :] -= contribution

	closure_residuals = np.linalg.norm(closure_residuals, axis=1)
	if not np.isclose(closure_residuals.max(), 0, rtol=0, atol=1e-12):
		index = np.argmax(closure_residuals)
		raise ValueError(f"Cell {index} failed the cell closure identity: {closure_residuals[index]}")

	print(f"\nMesh was successfully validated!\n")

if __name__ == "__main__":
	mesh: Mesh = read_mesh("inviscid.msh")
	faces: dict[tuple[int, int], Face] = build_faces(mesh)
	areas: NDArray[np.float64] = cell_areas(mesh)
	centroids: NDArray[np.float64] = cell_centroids(mesh, areas)
	validate_geometry(mesh, faces, centroids)