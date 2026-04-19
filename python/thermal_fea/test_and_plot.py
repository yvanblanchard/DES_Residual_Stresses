"""
Test script for the thermal_fea Rust library + Python wrapper.

Tests each Rust-exposed function individually, then runs a short thermal
simulation and visualises the result with pyvista (3D interactive plot).

Configure the variables in the "User settings" section of main() to choose
which tests to run and whether to plot results.
"""

import time
import os
import thermal_fea as fea
import numpy as np

# ---------------------------------------------------------------------------
# Synthetic mesh helpers (used when no input files are provided)
# ---------------------------------------------------------------------------

def _make_hex_box(nx=4, ny=4, nz=4, dx=0.02, dy=0.02, dz=0.005):
    """Create a regular hex8 grid and return (nodes, elements) as numpy arrays.

    nodes:    (N, 3) float64
    elements: (M, 8) int64   -- 0-based node indices
    """
    # Node grid
    nnx, nny, nnz = nx + 1, ny + 1, nz + 1
    n_nodes = nnx * nny * nnz
    nodes = np.zeros((n_nodes, 3))
    idx = 0
    for iz in range(nnz):
        for iy in range(nny):
            for ix in range(nnx):
                nodes[idx] = [ix * dx, iy * dy, iz * dz]
                idx += 1

    # Hex elements
    n_els = nx * ny * nz
    elements = np.zeros((n_els, 8), dtype=np.int64)
    eidx = 0
    for iz in range(nz):
        for iy in range(ny):
            for ix in range(nx):
                n0 = iz * nny * nnx + iy * nnx + ix
                n1 = n0 + 1
                n2 = n0 + nnx + 1
                n3 = n0 + nnx
                n4 = n0 + nny * nnx
                n5 = n4 + 1
                n6 = n4 + nnx + 1
                n7 = n4 + nnx
                elements[eidx] = [n0, n1, n2, n3, n4, n5, n6, n7]
                eidx += 1

    return nodes, elements


def _make_hollow_cube(
    outer=0.5, wall=0.04, height=0.5,
    dx=0.02, dy=0.02, dz=0.005,
):
    """Create a hollow-cube (box with 4 walls, open top, no floor) hex8 mesh.

    Geometry matches Bhandari & Lopez-Anido ASC 2023 (Figure 1):
      - outer footprint : 0.5 m x 0.5 m
      - height          : 0.5 m  (100 layers of 5 mm)
      - wall thickness  : 0.04 m (2 beads of 20 mm)
      - element size    : dx=dy=0.02 m, dz=0.005 m

    Returns (nodes, elements) with the same conventions as _make_hex_box.
    """
    nx = int(round(outer / dx))       # 25
    ny = int(round(outer / dy))       # 25
    nz = int(round(height / dz))      # 100
    wall_els = int(round(wall / dx))  # 2

    nnx, nny, nnz = nx + 1, ny + 1, nz + 1

    # --- Node grid (vectorised) ---
    ix_arr = np.arange(nnx)
    iy_arr = np.arange(nny)
    iz_arr = np.arange(nnz)
    gx, gy, gz = np.meshgrid(ix_arr, iy_arr, iz_arr, indexing='ij')
    nodes = np.column_stack([
        gx.ravel(order='F') * dx,
        gy.ravel(order='F') * dy,
        gz.ravel(order='F') * dz,
    ])

    # --- Element connectivity for *all* hex cells (vectorised) ---
    eix = np.arange(nx)
    eiy = np.arange(ny)
    eiz = np.arange(nz)
    gix, giy, giz = np.meshgrid(eix, eiy, eiz, indexing='ij')
    gix = gix.ravel()
    giy = giy.ravel()
    giz = giz.ravel()

    # Wall mask: element is on any of the four walls
    in_x_wall = (gix < wall_els) | (gix >= nx - wall_els)
    in_y_wall = (giy < wall_els) | (giy >= ny - wall_els)
    wall_mask = in_x_wall | in_y_wall

    gix = gix[wall_mask]
    giy = giy[wall_mask]
    giz = giz[wall_mask]

    # Node index for (ix, iy, iz) in the full grid: iz*nny*nnx + iy*nnx + ix
    n0 = giz * (nny * nnx) + giy * nnx + gix
    n1 = n0 + 1
    n2 = n0 + nnx + 1
    n3 = n0 + nnx
    n4 = n0 + (nny * nnx)
    n5 = n4 + 1
    n6 = n4 + nnx + 1
    n7 = n4 + nnx
    elements = np.column_stack([n0, n1, n2, n3, n4, n5, n6, n7]).astype(np.int64)

    # --- Compact: remove unused nodes, renumber ---
    used = np.unique(elements.ravel())
    new_id = np.full(nodes.shape[0], -1, dtype=np.int64)
    new_id[used] = np.arange(len(used), dtype=np.int64)
    nodes = nodes[used]
    elements = new_id[elements]

    return nodes, elements


def _make_synthetic_toolpath(nodes, elements, bead_width=0.02, bead_thickness=0.005):
    """Write a minimal synthetic toolpath CSV and return its path."""
    z_min = nodes[:, 2].min()
    z_max = nodes[:, 2].max()
    x_min, x_max = nodes[:, 0].min(), nodes[:, 0].max()
    y_mid = (nodes[:, 1].min() + nodes[:, 1].max()) / 2.0

    n_layers = max(1, int(round((z_max - z_min) / bead_thickness)))
    speed = bead_width / 0.1  # m/s  (arbitrary)

    lines = []
    t = 0.0
    for layer in range(n_layers):
        z = z_min + bead_thickness * (layer + 0.5)
        # Move without extrusion
        lines.append(f"{t},{x_min * 1000},{y_mid * 1000},{z * 1000},0")
        t += 0.5
        # Extrude across x
        lines.append(f"{t},{x_min * 1000},{y_mid * 1000},{z * 1000},1")
        travel_time = (x_max - x_min) / speed
        t += travel_time
        lines.append(f"{t},{x_max * 1000},{y_mid * 1000},{z * 1000},1")
        t += 0.1

    path = os.path.join(os.path.dirname(__file__), "_synthetic_toolpath.csv")
    with open(path, "w") as f:
        f.write("\n".join(lines))
    return path


# ---------------------------------------------------------------------------
# Abaqus CSV writers for synthetic data (so read_mesh can parse them)
# ---------------------------------------------------------------------------

def _write_abaqus_nodes(nodes, path):
    with open(path, "w") as f:
        for i, row in enumerate(nodes):
            f.write(f"  {i + 1}, {row[0]:e}, {row[1]:e}, {row[2]:e}\n")


def _write_abaqus_elements(elements, path):
    """elements are 0-based; Abaqus expects 1-based."""
    with open(path, "w") as f:
        for i, row in enumerate(elements):
            nids = ", ".join(str(int(n) + 1) for n in row)
            f.write(f"  {i + 1}, {nids}\n")


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def _header(msg):
    print(f"\n{'=' * 60}")
    print(f"  {msg}")
    print(f"{'=' * 60}")


def test_read_mesh(node_file, elem_file):    

    _header("TEST: read_mesh")
    t0 = time.perf_counter()
    nodes, elements, volumes = fea.read_mesh(node_file, elem_file)
    dt = time.perf_counter() - t0
    print(f"  nodes    : {nodes.shape}")
    print(f"  elements : {elements.shape}")
    print(f"  volumes  : min={volumes.min():.3e}  max={volumes.max():.3e}")
    print(f"  elapsed  : {dt:.3f} s")
    assert nodes.ndim == 2 and nodes.shape[1] == 3
    assert elements.ndim == 2 and elements.shape[1] == 8
    assert np.all(volumes > 0)
    print("  PASSED")
    return nodes, elements, volumes


def test_find_layers(nodes, elements):
    import thermal_fea as fea

    _header("TEST: find_layers")
    bead_height = 0.005
    layers = fea.find_layers(nodes, elements, bead_height)
    n_layers = int(layers.max() - layers.min() + 1)
    print(f"  layer range : {layers.min()} .. {layers.max()}  ({n_layers} layers)")
    assert layers.shape[0] == elements.shape[0]
    print("  PASSED")
    return layers


def test_conduction(nodes, elements):
    import thermal_fea as fea

    _header("TEST: assemble_conduction")
    from scipy.sparse import coo_matrix

    k = 0.2
    t0 = time.perf_counter()
    rows, cols, vals, n = fea.assemble_conduction(nodes, elements, k)
    dt = time.perf_counter() - t0
    K = coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()
    print(f"  matrix size : {K.shape}")
    print(f"  nnz         : {K.nnz}")
    print(f"  symmetric   : {np.allclose(K.toarray(), K.toarray().T, atol=1e-14)}")
    print(f"  elapsed     : {dt:.3f} s")
    assert K.shape[0] == K.shape[1] == n
    print("  PASSED")
    return K


def test_convection_radiation(nodes, elements):
    import thermal_fea as fea

    _header("TEST: assemble_convection_radiation")
    from scipy.sparse import coo_matrix

    h, em, sbc = 4.0, 0.9, 5.67e-8
    t0 = time.perf_counter()
    h_data, r_data = fea.assemble_convection_radiation(nodes, elements, h, em, sbc)
    dt = time.perf_counter() - t0
    Kh = coo_matrix((h_data[2], (h_data[0], h_data[1])), shape=(h_data[3], h_data[3])).tocsr()
    Kr = coo_matrix((r_data[2], (r_data[0], r_data[1])), shape=(r_data[3], r_data[3])).tocsr()
    print(f"  Kh nnz   : {Kh.nnz}")
    print(f"  Kr nnz   : {Kr.nnz}")
    print(f"  elapsed  : {dt:.3f} s")
    assert Kh.shape == Kr.shape
    print("  PASSED")
    return Kh, Kr


def test_temperature_projection(nodes, elements):
    import thermal_fea as fea

    _header("TEST: temperature projection (round-trip)")
    n_els = elements.shape[0]
    # Uniform temperature should survive the round-trip
    t_uniform = 400.0
    elem_temps = np.full((n_els, 8), t_uniform)

    nodal_temps, nodal_cap = fea.project_to_nodes(
        nodes, elements, elem_temps, 1200.0, 1100.0
    )
    print(f"  nodal temps : min={nodal_temps.min():.4f}  max={nodal_temps.max():.4f}")
    assert np.allclose(nodal_temps, t_uniform, atol=1e-10), "Uniform field not preserved!"

    # Back to integration points
    ipt = fea.interpolate_to_integration_pts(elements, nodal_temps)
    print(f"  ipt temps   : min={ipt.min():.4f}  max={ipt.max():.4f}")
    assert np.allclose(ipt, t_uniform, atol=1e-10), "Round-trip failed!"
    print("  PASSED")
    return nodal_temps, nodal_cap


def test_activation(toolpath_file, nodes, elements):
    import thermal_fea as fea

    _header("TEST: calc_activation_times")
    t0 = time.perf_counter()
    ids, times, centers, orientations = fea.calc_activation_times(
        toolpath_file, 0.001, nodes, elements, 0.02, 0.005
    )
    dt = time.perf_counter() - t0
    print(f"  activated   : {len(ids)} / {elements.shape[0]} elements")
    print(f"  time range  : {times.min():.2f} .. {times.max():.2f} s")
    print(f"  elapsed     : {dt:.3f} s")
    assert len(ids) == len(times)
    print("  PASSED")
    return ids, times, centers


def test_merge(nodes, elements, layers):
    import thermal_fea as fea

    _header("TEST: merge_layers")
    # Only run if we have at least 2 layers
    unique_layers = np.unique(layers)
    if len(unique_layers) < 2:
        print("  SKIPPED (need >= 2 layers)")
        return

    l1 = int(unique_layers[0])
    l2 = int(unique_layers[1])
    n_els = elements.shape[0]
    elem_temps = np.full((n_els, 8), 350.0)

    t0 = time.perf_counter()
    new_nodes, new_elements, new_layers, new_temps = fea.merge_layers(
        nodes, elements, l1, l2, layers, elem_temps, 1100.0, 1200.0
    )
    dt = time.perf_counter() - t0
    print(f"  before : {n_els} elements, {nodes.shape[0]} nodes")
    print(f"  after  : {new_elements.shape[0]} elements, {new_nodes.shape[0]} nodes")
    print(f"  temps  : min={new_temps.min():.2f}  max={new_temps.max():.2f}")
    print(f"  elapsed: {dt:.3f} s")
    assert new_elements.shape[0] <= n_els
    print("  PASSED")


# ---------------------------------------------------------------------------
# Pinned-cube cooling — residual-stress validation
# ---------------------------------------------------------------------------

def test_pinned_cube_cooling(nx=4, ny=4, nz=4, dx=0.005, dy=0.005, dz=0.005,
                             t_start=350.0, delta_t=50.0):
    """One implicit mech step on a small hex cube with z=0 nodes pinned.

    Initial IP temp is below Tg=373 K so the CTE is active. The cube cools by
    `delta_t` with the build-plate face fully clamped — the contraction is
    resisted at z=0 only, producing the in-plane residual stress reported in
    Bhandari 2023.

    Returns (nodes, elements, u, sigma_ip).
    """
    from thermal_fea.driver import mech_solve

    _header(f"PINNED-CUBE COOLING ({nx}x{ny}x{nz}, dT=-{delta_t} K)")

    nodes, elements = _make_hex_box(nx=nx, ny=ny, nz=nz, dx=dx, dy=dy, dz=dz)
    n_els = elements.shape[0]

    # Bead direction = +x for every element (axis 1 in local frame)
    orientations = np.tile(np.array([[1.0, 0.0, 0.0]]), (n_els, 1))

    t_ip_old = np.full((n_els, 8), t_start)
    t_ip_new = np.full((n_els, 8), t_start - delta_t)
    sigma_ip = np.zeros((n_els, 8, 6))

    t0 = time.perf_counter()
    u, sigma_ip = mech_solve(
        nodes, elements, orientations, fea.DEFAULT_MECH_PARAMS,
        t_ip_old, t_ip_new, sigma_ip,
    )
    dt = time.perf_counter() - t0

    # Reshape u for reporting / pyvista
    u_nodal = u.reshape(-1, 3)
    z0_mask = np.abs(nodes[:, 2]) < 1e-9
    z0_disp_max = float(np.abs(u_nodal[z0_mask]).max()) if z0_mask.any() else 0.0
    u_mag = np.linalg.norm(u_nodal, axis=1)

    sxx = sigma_ip[:, :, 0]
    syy = sigma_ip[:, :, 1]
    szz = sigma_ip[:, :, 2]
    print(f"  elapsed       : {dt:.3f} s")
    print(f"  |u|_max       : {u_mag.max() * 1e6:.2f} um")
    print(f"  z=0 |u|_max   : {z0_disp_max * 1e9:.3e} nm  (should be ~0)")
    print(f"  sxx range     : {sxx.min()/1e6:+.3f} .. {sxx.max()/1e6:+.3f} MPa")
    print(f"  syy range     : {syy.min()/1e6:+.3f} .. {syy.max()/1e6:+.3f} MPa")
    print(f"  szz range     : {szz.min()/1e6:+.3f} .. {szz.max()/1e6:+.3f} MPa")

    # Sanity: pinned face must not move; in-plane stress must dominate sz
    assert z0_disp_max < 1e-12, f"z=0 nodes moved: {z0_disp_max}"
    s_ip_max = max(abs(sxx).max(), abs(syy).max())
    assert s_ip_max > abs(szz).max(), "Expected in-plane stress > sigma_zz"
    print("  PASSED")

    return nodes, elements, u_nodal, sigma_ip


def plot_pinned_cube_pyvista(nodes, elements, u_nodal, sigma_ip,
                             warp_factor=None, component=0):
    """Two-panel pyvista view: undeformed wireframe + warped mesh colored by sigma.

    component: Voigt index for the cell scalar (0=sxx, 1=syy, 2=szz, 3=syz,
    4=szx, 5=sxy).
    """
    import pyvista as pv

    _header("PYVISTA: pinned-cube residual stresses + warpage")

    n_els = elements.shape[0]
    cells = np.hstack([
        np.full((n_els, 1), 8, dtype=np.int64), elements
    ]).ravel()
    cell_types = np.full(n_els, 12, dtype=np.uint8)  # VTK_HEXAHEDRON

    grid = pv.UnstructuredGrid(cells, cell_types, nodes)

    # Per-cell IP-averaged stresses (MPa) for the requested Voigt component
    comp_names = ["sxx", "syy", "szz", "syz", "szx", "sxy"]
    sigma_cell = sigma_ip.mean(axis=1) / 1e6  # (n_els, 6) in MPa
    grid.cell_data["sigma_xx [MPa]"] = sigma_cell[:, 0]
    grid.cell_data["sigma_yy [MPa]"] = sigma_cell[:, 1]
    grid.cell_data["sigma_zz [MPa]"] = sigma_cell[:, 2]

    # Nodal displacement vector field (m) and magnitude (um)
    grid.point_data["Displacement"] = u_nodal
    grid.point_data["|u| [um]"] = np.linalg.norm(u_nodal, axis=1) * 1e6

    # Auto warp factor: target ~10% of mesh diagonal
    if warp_factor is None:
        diag = float(np.linalg.norm(nodes.max(axis=0) - nodes.min(axis=0)))
        u_max = float(np.linalg.norm(u_nodal, axis=1).max())
        warp_factor = 0.1 * diag / u_max if u_max > 0 else 1.0
    print(f"  warp factor  : {warp_factor:.1f}x")

    warped = grid.warp_by_vector("Displacement", factor=warp_factor)
    warped.set_active_scalars(f"sigma_{comp_names[component][1:]} [MPa]")

    pl = pv.Plotter(shape=(1, 2), title="Pinned-cube cooling — residual stresses")

    # Left: undeformed wireframe + |u| colormap on nodes
    pl.subplot(0, 0)
    pl.add_text("Undeformed mesh\n(coloured by |u|)", font_size=10)
    pl.add_mesh(
        grid.copy(),
        scalars="|u| [um]",
        cmap="viridis",
        show_edges=True,
        edge_color="black",
        line_width=0.5,
        scalar_bar_args={"title": "|u| [um]"},
    )

    # Right: warped mesh colored by sigma
    pl.subplot(0, 1)
    pl.add_text(
        f"Warped mesh ({warp_factor:.0f}x)\nsigma_{comp_names[component][1:]} [MPa]",
        font_size=10,
    )
    pl.add_mesh(
        warped,
        scalars=f"sigma_{comp_names[component][1:]} [MPa]",
        cmap="coolwarm",
        show_edges=True,
        edge_color="grey",
        line_width=0.5,
        scalar_bar_args={"title": f"sigma_{comp_names[component][1:]} [MPa]"},
    )

    pl.link_views()
    pl.show()


def test_hollow_cube_cooling(nz=100, delta_t=50.0):
    """Residual-stress test on a hollow cube (Bhandari 2023 geometry).

    Builds the 0.5 m x 0.5 m box with 0.04 m thick walls from the paper.
    A uniform cool-down of `delta_t` K below T_glass is applied, with z=0
    nodes fully clamped.

    The `nz` parameter controls the number of layers (default 100 = full
    0.5 m height from the paper).  Use a smaller value for faster testing.

    Process parameters (from Bhandari & Lopez-Anido ASC 2023, Table I):
      Bead width      : 20 mm
      Bead thickness  : 5  mm
      T_extrusion     : 513 K
      T_ambient       : 298 K

    Material — thermal (Table II):
      density         : 1100 kg/m^3
      k               : 0.200 W/(m·K)
      cp              : 1200 J/(kg·K)
      T_glass         : 373 K

    Material — mechanical (Table IV):
      E1=4900, E2=E3=2500 MPa;  G12=G23=G31=900 MPa
      nu12=0.18, nu23=nu31=0.36
      alpha1=25e-6, alpha2=40e-6, alpha3=80e-6 /K

    Returns (nodes, elements, u_nodal, sigma_ip).
    """
    from thermal_fea.driver import mech_solve

    dx, dy, dz = 0.02, 0.02, 0.005
    outer = 0.5
    wall = 0.04
    height = nz * dz

    _header(f"HOLLOW-CUBE COOLING (Bhandari 2023, {nz} layers, dT=-{delta_t} K)")

    nodes, elements = _make_hollow_cube(
        outer=outer, wall=wall, height=height, dx=dx, dy=dy, dz=dz,
    )

    n_els = elements.shape[0]
    print(f"  mesh: {nodes.shape[0]} nodes, {n_els} elements")
    print(f"  box : {outer}m x {outer}m x {height}m, wall={wall}m")

    # Bead direction: layer-wise toolpath going around the perimeter.
    # y-walls (perpendicular to y): bead runs along x → [1,0,0]
    # x-walls (perpendicular to x): bead runs along y → [0,1,0]
    # Corner elements belong to both walls; y-wall convention wins (arbitrary).
    centroids = np.mean(nodes[elements], axis=1)
    on_y_wall = (centroids[:, 1] < wall) | (centroids[:, 1] > outer - wall)
    orientations = np.tile(np.array([[0.0, 1.0, 0.0]]), (n_els, 1))  # default: x-wall
    orientations[on_y_wall] = [1.0, 0.0, 0.0]  # y-wall (+ corners)

    t_start = 350.0  # below T_glass so CTE is active
    t_ip_old = np.full((n_els, 8), t_start)
    t_ip_new = np.full((n_els, 8), t_start - delta_t)
    sigma_ip = np.zeros((n_els, 8, 6))

    t0 = time.perf_counter()
    u, sigma_ip = mech_solve(
        nodes, elements, orientations, fea.DEFAULT_MECH_PARAMS,
        t_ip_old, t_ip_new, sigma_ip,
    )
    dt = time.perf_counter() - t0

    u_nodal = u.reshape(-1, 3)
    z0_mask = np.abs(nodes[:, 2]) < 1e-9
    z0_disp_max = float(np.abs(u_nodal[z0_mask]).max()) if z0_mask.any() else 0.0
    u_mag = np.linalg.norm(u_nodal, axis=1)

    sxx = sigma_ip[:, :, 0]
    syy = sigma_ip[:, :, 1]
    szz = sigma_ip[:, :, 2]
    print(f"  elapsed       : {dt:.3f} s")
    print(f"  |u|_max       : {u_mag.max() * 1e6:.2f} um")
    print(f"  z=0 |u|_max   : {z0_disp_max * 1e9:.3e} nm  (should be ~0)")
    print(f"  sxx range     : {sxx.min()/1e6:+.3f} .. {sxx.max()/1e6:+.3f} MPa")
    print(f"  syy range     : {syy.min()/1e6:+.3f} .. {syy.max()/1e6:+.3f} MPa")
    print(f"  szz range     : {szz.min()/1e6:+.3f} .. {szz.max()/1e6:+.3f} MPa")

    # Sanity checks
    assert z0_disp_max < 1e-12, f"z=0 nodes moved: {z0_disp_max}"
    s_ip_max = max(abs(sxx).max(), abs(syy).max())
    assert s_ip_max > abs(szz).max(), "Expected in-plane stress > sigma_zz"
    print("  PASSED")

    return nodes, elements, u_nodal, sigma_ip


def plot_hollow_cube_pyvista(nodes, elements, u_nodal, sigma_ip,
                             warp_factor=None, component=0):
    """Two-panel pyvista view for the hollow-cube test case."""
    import pyvista as pv

    _header("PYVISTA: hollow-cube (Bhandari 2023) residual stresses")

    n_els = elements.shape[0]
    cells = np.hstack([
        np.full((n_els, 1), 8, dtype=np.int64), elements
    ]).ravel()
    cell_types = np.full(n_els, 12, dtype=np.uint8)

    grid = pv.UnstructuredGrid(cells, cell_types, nodes)

    comp_names = ["sxx", "syy", "szz", "syz", "szx", "sxy"]
    sigma_cell = sigma_ip.mean(axis=1) / 1e6
    grid.cell_data["sigma_xx [MPa]"] = sigma_cell[:, 0]
    grid.cell_data["sigma_yy [MPa]"] = sigma_cell[:, 1]
    grid.cell_data["sigma_zz [MPa]"] = sigma_cell[:, 2]

    grid.point_data["Displacement"] = u_nodal
    grid.point_data["|u| [um]"] = np.linalg.norm(u_nodal, axis=1) * 1e6

    if warp_factor is None:
        diag = float(np.linalg.norm(nodes.max(axis=0) - nodes.min(axis=0)))
        u_max = float(np.linalg.norm(u_nodal, axis=1).max())
        warp_factor = 0.1 * diag / u_max if u_max > 0 else 1.0
    print(f"  warp factor  : {warp_factor:.1f}x")

    warped = grid.warp_by_vector("Displacement", factor=warp_factor)
    warped.set_active_scalars(f"sigma_{comp_names[component][1:]} [MPa]")

    pl = pv.Plotter(shape=(1, 2),
                     title="Hollow-cube (Bhandari 2023) — residual stresses")

    pl.subplot(0, 0)
    pl.add_text("Undeformed mesh\n(coloured by |u|)", font_size=10)
    pl.add_mesh(
        grid.copy(), scalars="|u| [um]", cmap="viridis",
        show_edges=True, edge_color="black", line_width=0.5,
        scalar_bar_args={"title": "|u| [um]"},
    )

    pl.subplot(0, 1)
    pl.add_text(
        f"Warped mesh ({warp_factor:.0f}x)\nsigma_{comp_names[component][1:]} [MPa]",
        font_size=10,
    )
    pl.add_mesh(
        warped,
        scalars=f"sigma_{comp_names[component][1:]} [MPa]",
        cmap="coolwarm", show_edges=True, edge_color="grey", line_width=0.5,
        scalar_bar_args={"title": f"sigma_{comp_names[component][1:]} [MPa]"},
    )

    pl.link_views()
    pl.show()


def test_vtk_output(nodes, elements, nodal_temps):
    import thermal_fea as fea

    _header("TEST: write_vtk")
    out_dir = os.path.join(os.path.dirname(__file__), "..", "..", "test_output")
    os.makedirs(out_dir, exist_ok=True)
    prefix = os.path.join(out_dir, "test_vtk_")
    fea.write_vtk(prefix, 0, nodes, elements, nodal_temps)
    vtk_path = prefix + "0.vtk"
    assert os.path.isfile(vtk_path), f"VTK file not created: {vtk_path}"
    size_kb = os.path.getsize(vtk_path) / 1024
    print(f"  file    : {vtk_path}")
    print(f"  size    : {size_kb:.1f} KB")
    print("  PASSED")
    return vtk_path


# ---------------------------------------------------------------------------
# Mini thermal simulation (a few ODE steps) + pyvista 3D plot
# ---------------------------------------------------------------------------

def run_mini_simulation(nodes, elements, layers):
    """Run a short thermal solve on the full mesh and return nodal temperatures."""
    import thermal_fea as fea
    from scipy.integrate import solve_ivp
    from scipy.sparse import coo_matrix

    _header("MINI SIMULATION: 3-step thermal solve on full mesh")

    n_els = elements.shape[0]
    #n_nodes = nodes.shape[0]

    # Material
    k_val = 0.2
    density = 1100.0
    cp = 1200.0
    h_conv = 4.0
    emissivity = 0.9
    sbc = 5.67e-8
    t_ext = 240.0 + 273.15
    t_amb = 25.0 + 273.15

    # Initial temperature: extrusion everywhere
    elem_temps = np.full((n_els, 8), t_ext)

    # Assemble matrices
    print("  Assembling matrices...")
    t0 = time.perf_counter()
    Kg = coo_matrix(
        *_unpack_triples(fea.assemble_conduction(nodes, elements, k_val))
    ).tocsr()
    h_data, r_data = fea.assemble_convection_radiation(nodes, elements, h_conv, emissivity, sbc)
    Kh = coo_matrix(*_unpack_triples(h_data)).tocsr()
    Kr = coo_matrix(*_unpack_triples(r_data)).tocsr()
    dt_assemble = time.perf_counter() - t0
    print(f"  Assembly time: {dt_assemble:.3f} s")

    # Project to nodes
    nodal_temps, nodal_cap = fea.project_to_nodes(
        nodes, elements, elem_temps, cp, density
    )

    # ODE: 3 time steps of 2s each
    results = [nodal_temps.copy()]
    t_current = 0.0

    for step in range(3):
        t_end = t_current + 2.0

        def rhs(t, T):
            return (-Kg.dot(T)
                    - Kh.dot(T - t_amb)
                    - Kr.dot(T ** 4 - t_amb ** 4)) / nodal_cap

        print(f"  Solving step {step + 1}/3  t=[{t_current:.1f}, {t_end:.1f}] s ...")
        t0 = time.perf_counter()
        sol = solve_ivp(rhs, [t_current, t_end], nodal_temps,
                        method='RK23', rtol=1e-3, atol=1e-6)
        dt_solve = time.perf_counter() - t0
        nodal_temps = sol.y[:, -1]
        results.append(nodal_temps.copy())
        t_min = nodal_temps.min() - 273.15
        t_max = nodal_temps.max() - 273.15
        print(f"    Solve time: {dt_solve:.3f} s  |  T range: {t_min:.1f} .. {t_max:.1f} C")
        t_current = t_end

    return results


def _unpack_triples(data):
    """Convert (rows, cols, vals, n) -> ((vals, (rows, cols)), shape)."""
    rows, cols, vals, n = data
    return (vals, (rows, cols)), (n, n)


def plot_results_pyvista(nodes, elements, temp_snapshots):
    """3D interactive plot of temperature field using pyvista."""
    import pyvista as pv

    _header("3D VISUALIZATION (pyvista)")

    n_snapshots = len(temp_snapshots)
    n_els = elements.shape[0]

    # Build pyvista UnstructuredGrid
    # VTK hex8 cell type = 12
    # Cell array format: [8, n0, n1, ..., n7, 8, n0, ...]
    cells = np.hstack([
        np.hstack([np.full((n_els, 1), 8, dtype=np.int64), elements])
    ]).ravel()
    cell_types = np.full(n_els, 12, dtype=np.uint8)  # VTK_HEXAHEDRON
    grid = pv.UnstructuredGrid(cells, cell_types, nodes)

    # Convert temperatures to Celsius for display
    for i, temps in enumerate(temp_snapshots):
        grid.point_data[f"T_step{i} [C]"] = temps - 273.15

    # --- Multi-panel plot: initial + final ---
    pl = pv.Plotter(shape=(1, 2), title="Thermal FEA Results")

    # Left: initial state
    pl.subplot(0, 0)
    pl.add_text("Initial (t=0s)", font_size=12)
    pl.add_mesh(
        grid.copy(),
        scalars="T_step0 [C]",
        cmap="coolwarm",
        show_edges=True,
        edge_color="grey",
        line_width=0.5,
        scalar_bar_args={"title": "Temperature [C]"},
    )

    # Right: final state
    pl.subplot(0, 1)
    final_key = f"T_step{n_snapshots - 1} [C]"
    pl.add_text(f"After {(n_snapshots-1)*2}s cooling", font_size=12)
    pl.add_mesh(
        grid.copy(),
        scalars=final_key,
        cmap="coolwarm",
        show_edges=True,
        edge_color="grey",
        line_width=0.5,
        scalar_bar_args={"title": "Temperature [C]"},
    )

    pl.link_views()
    pl.show()

    # --- Single interactive plot with slider for time steps ---
    if n_snapshots > 2:
        pl2 = pv.Plotter(title="Thermal FEA - Time Evolution")
        _ = pl2.add_mesh(
            grid,
            scalars="T_step0 [C]",
            cmap="coolwarm",
            show_edges=True,
            edge_color="grey",
            line_width=0.5,
            scalar_bar_args={"title": "Temperature [C]"},
        )

        def set_step(value):
            idx = int(round(value))
            key = f"T_step{idx} [C]"
            grid.set_active_scalars(key)

        pl2.add_slider_widget(
            set_step,
            rng=[0, n_snapshots - 1],
            value=0,
            title="Time step",
            pointa=(0.25, 0.92),
            pointb=(0.75, 0.92),
            style="modern",
        )
        pl2.show()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    # -----------------------------------------------------------------------
    # User settings — edit these variables to control what runs
    # -----------------------------------------------------------------------
    node_file = None          # path to Abaqus node file (None = synthetic)
    elem_file = None          # path to Abaqus element file (None = synthetic)
    toolpath_file = None      # path to toolpath event series file
    no_plot = False           # True to skip all pyvista 3D plots
    mech_only = False         # True to run only the pinned-cube test
    hollow_cube_only = True  # True to run only the hollow-cube test
    hollow_cube_nz = 100      # number of layers (100 = full 0.5 m cube)
    # -----------------------------------------------------------------------

    if hollow_cube_only:
        hc_n, hc_e, hc_u, hc_s = test_hollow_cube_cooling(nz=hollow_cube_nz)
        if not no_plot:
            try:
                import pyvista  # noqa: F401
            except ImportError:
                print("\npyvista not installed. Install with:  pip install pyvista")
                return
            plot_hollow_cube_pyvista(hc_n, hc_e, hc_u, hc_s)
        return

    if mech_only:
        m_nodes, m_els, m_u, m_sig = test_pinned_cube_cooling()
        if not no_plot:
            try:
                import pyvista  # noqa: F401
            except ImportError:
                print("\npyvista not installed. Install with:  pip install pyvista")
                return
            plot_pinned_cube_pyvista(m_nodes, m_els, m_u, m_sig)
        return

    use_real = node_file and elem_file
    tmp_dir = None

    if use_real:
        pass  # node_file, elem_file, toolpath_file already set above
    else:
        # Generate synthetic data and write temp Abaqus files
        import tempfile
        tmp_dir = tempfile.mkdtemp(prefix="thermal_fea_test_")
        print(f"No input files given -- using synthetic 4x4x4 hex mesh in {tmp_dir}")
        synth_nodes, synth_elements = _make_hex_box(nx=4, ny=4, nz=4)
        node_file = os.path.join(tmp_dir, "nodes.txt")
        elem_file = os.path.join(tmp_dir, "elements.txt")
        _write_abaqus_nodes(synth_nodes, node_file)
        _write_abaqus_elements(synth_elements, elem_file)
        toolpath_file = _make_synthetic_toolpath(synth_nodes, synth_elements)

    # ---- Run all tests ----
    nodes, elements, volumes = test_read_mesh(node_file, elem_file)
    layers = test_find_layers(nodes, elements)
    test_conduction(nodes, elements)
    test_convection_radiation(nodes, elements)
    nodal_temps, nodal_cap = test_temperature_projection(nodes, elements)

    if toolpath_file and os.path.isfile(toolpath_file):
        test_activation(toolpath_file, nodes, elements)

    test_merge(nodes, elements, layers)
    test_vtk_output(nodes, elements, nodal_temps)

    # ---- Mini simulation + plot ----
    snapshots = run_mini_simulation(nodes, elements, layers)

    # ---- Pinned-cube residual-stress test ----
    m_nodes, m_els, m_u, m_sig = test_pinned_cube_cooling()

    # ---- Hollow-cube (Bhandari 2023) residual-stress test ----
    hc_n, hc_e, hc_u, hc_s = test_hollow_cube_cooling(nz=hollow_cube_nz)

    _header("ALL TESTS PASSED")

    if not no_plot:
        try:
            import pyvista  # noqa: F401
        except ImportError:
            print("\npyvista not installed. Install with:  pip install pyvista")
            print("Skipping 3D plot.")
            return
        plot_results_pyvista(nodes, elements, snapshots)
        plot_pinned_cube_pyvista(m_nodes, m_els, m_u, m_sig)
        plot_hollow_cube_pyvista(hc_n, hc_e, hc_u, hc_s)

    # Cleanup synthetic temp files
    if tmp_dir:
        import shutil
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
