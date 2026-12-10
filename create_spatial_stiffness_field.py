from pathlib import Path

import numpy as np
import pyvista as pv
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

# playing around with pathlib for fun :)
SOURCE_FOLDER = Path(__file__).parent / "high_fluid/coarse_mesh/meshes"

mesh = pv.read(SOURCE_FOLDER / "mesh.vtu")

# Selection from ParaView: select points -> Extract Selection -> save.
# Keeps a vtkOriginalPointIds array pointing back into the full mesh.
sel = pv.read(SOURCE_FOLDER / "extra_stiff_regions2.vtu")
seeds = np.asarray(sel["vtkOriginalPointIds"])

# Edge graph from the real cell connectivity
edges = mesh.extract_all_edges()  # this keep original point indexing
ij = edges.lines.reshape(-1, 3)[:, 1:]  # [2, i, j] -> (i, j)
pts = mesh.points
w = np.linalg.norm(pts[ij[:, 0]] - pts[ij[:, 1]], axis=1)
n = mesh.n_points
G = coo_matrix((w, (ij[:, 0], ij[:, 1])), shape=(n, n)).tocsr()

# Geodesic distance to the nearest seed node
d = dijkstra(G, directed=False, indices=seeds, min_only=True)

# Smooth C1 ramp: 1 inside the selection, 0 beyond distance L
L = 10.0  # transition length, in your mesh units
s = np.clip(d / L, 0.0, 1.0)
blend = 1.0 - (3 * s**2 - 2 * s**3)

print(s)
print(blend)

k0, k1 = 1.0, 5  # global k, arch-branch k
k = np.exp(np.log(k0) + blend * (np.log(k1) - np.log(k0)))  # blend in log space

mesh["k_spring"] = k
mesh.save(SOURCE_FOLDER / "mesh_with_k.vtu")

np.savetxt(
    SOURCE_FOLDER / "spatial_K_multiplier.D",
    k,
    header=f"{mesh.n_points} 1",
    comments="",
    fmt="%.16f",
)
