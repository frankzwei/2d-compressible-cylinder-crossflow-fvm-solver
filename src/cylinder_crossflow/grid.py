from dataclasses import dataclass
from numpy.typing import NDArray
from pathlib import Path

import gmsh
import numpy as np


# All fluid surfaces should be meshed with quadrilateral elements and all wall boundaries must contain line elements. Only
# first order elements are permitted
EXPECTED_REGIONS = {"wall": (1, 2), "farfield": (1, 2), "fluid": (2, 4)}

@dataclass
class Face:
	nodes: tuple[int, int]		 # Pair of nodes corresponding to the owner cell, direction dictated by counterclockwise traversal
	owner: int					 # Index of the owner cell
	neighbor: int | None = None	 # Index of the second cell touching the face
	boundary: str | None = None  # Either `wall`, `farfield`, or `None` for an interior face

@dataclass
class Mesh:
	fluid: NDArray[np.int64]			 # (_, 4) array of four node indices defining each fluid cell
	wall: NDArray[np.int64]				 # (_, 2) array of two node indices defining each cylinder wall
	farfield: NDArray[np.int64]			 # (_, 2) array of two node indices defining each far-field edge
	node_xy_coords: NDArray[np.float64]  # (_, 2) array containing XY coordinates of each node

def _undirected_edge_key(i: int, j: int) -> tuple[int, int]:
	return min(i, j), max(i, j)

def read_mesh(filename: str | Path) -> Mesh:
	if not (path := Path(filename).expanduser().resolve()).is_file():
		raise FileNotFoundError(f"Missing Gmsh file {path}")

	gmsh.initialize()
	gmsh.clear()
	try:
		gmsh.open(str(path))
		dim_tags: list[tuple[int, int]] = gmsh.model.get_physical_groups()
		group_names: list[str] = [gmsh.model.get_physical_name(dim, tag) for dim, tag in dim_tags]

		# Retrieve all nodes in the mesh
		node_tags, xyz_coords, _ = gmsh.model.mesh.get_nodes()
		xy_coords = np.reshape(xyz_coords, (-1, 3))[:, :2].copy()
		tag_to_index: dict[int, int] = {int(tag): i for i, tag in enumerate(node_tags)}  # Convert node tags to their index in the array

		regions: dict[str, NDArray[np.int64]] = {}
		for name, (dim, group_tag) in zip(group_names, dim_tags):
			tags = gmsh.model.get_entities_for_physical_group(dim, group_tag)

			# Loop through each curve or cell tag associated with the physical group and check element properties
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

		return Mesh(**regions, node_xy_coords=xy_coords)
	finally:
		gmsh.finalize()

def build_faces(mesh: Mesh) -> dict[tuple[int, int], Face]:
	faces: dict[tuple[int, int], Face] = {}
	for cell_id, cell in enumerate(mesh.fluid):
		n1, n2, n3, n4 = map(int, cell)

		# Cell nodes are ordered in counterclockwise direction
		for i, j in ((n1, n2), (n2, n3), (n3, n4), (n4, n1)):
			key = _undirected_edge_key(i, j)
			if key not in faces:
				faces[key] = Face(nodes=(i, j), owner=cell_id)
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


if __name__ == "__main__":
	mesh: Mesh = read_mesh("inviscid.msh")
	faces: dict[tuple[int, int], Face] = build_faces(mesh)

	print(f"Nodes: {mesh.node_xy_coords.shape[0]}")
	print(f"Fluid Cells: {mesh.fluid.shape[0]}")

	# Interior faces do not have a boundary and must have a neighbor
	n_interior_faces = sum(face.boundary is None for face in faces.values())

	# Cylinder wall and farfield faces
	n_wall_faces = sum(face.boundary == "wall" for face in faces.values())
	n_farfield_faces = sum(face.boundary == "farfield" for face in faces.values())

	# Unassigned boundary faces, this should be zero if the program runs to completion
	n_unassigned = sum(face.neighbor is None and face.boundary is None for face in faces.values())

	print(f"Interior faces: {n_interior_faces}")
	print(f"Wall faces: {n_wall_faces}")
	print(f"Farfield faces: {n_farfield_faces}")
	print(f"Unassigned boundary faces: {n_unassigned}")