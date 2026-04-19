"""
Python driver replicating new_driver_4.m.

Usage:
    python -m thermal_fea.driver \
        --nodes input_files/input_nodes.txt \
        --elements input_files/input_elements.txt \
        --toolpath input_files/box_event_series.txt \
        --output output_files/thermal_data_out_
"""

import argparse
import numpy as np
from scipy.integrate import solve_ivp
from scipy.sparse import coo_matrix

import thermal_fea as fea


def build_sparse(triples_tuple):
    """Convert (rows, cols, vals, n) tuple to scipy CSR matrix."""
    rows, cols, vals, n = triples_tuple
    return coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()


def mech_solve(reduced_nodes, reduced_elements, reduced_orientations,
               mech_params, t_ip_old, t_ip_new, sigma_ip, z_tol=1e-9):
    """One implicit residual-stress step on the active mesh.

    BCs: all 3 DOFs pinned at every node with z ≈ 0 (build plate).
    Returns (u_full, sigma_ip_new).
    """
    n_nodes = reduced_nodes.shape[0]
    ndof = 3 * n_nodes

    k_rows, k_cols, k_vals, k_n = fea.assemble_stiffness(
        reduced_nodes, reduced_elements, reduced_orientations, mech_params,
        t_ip_new,
    )
    F_th = fea.assemble_thermal_load(
        reduced_nodes, reduced_elements, reduced_orientations, mech_params,
        t_ip_old, t_ip_new,
    )
    F_sg = fea.assemble_residual_load(reduced_nodes, reduced_elements, sigma_ip)
    F = F_th + F_sg

    pinned_nodes = np.where(np.abs(reduced_nodes[:, 2]) < z_tol)[0]
    fixed_dofs = np.concatenate([3 * pinned_nodes,
                                 3 * pinned_nodes + 1,
                                 3 * pinned_nodes + 2])
    free_mask = np.ones(ndof, dtype=bool)
    free_mask[fixed_dofs] = False
    free_dofs = np.where(free_mask)[0].astype(np.int64)

    u = np.zeros(ndof)
    if free_dofs.size > 0:
        # Solve K_ff u_f = F_f directly in Rust via faer supernodal sparse
        # Cholesky. K is SPD after the build-plate BC; faer sums duplicate
        # COO entries during CSC construction so we pass the raw triples.
        u[free_dofs] = fea.cholesky_solve(
            k_rows, k_cols, k_vals, int(k_n), free_dofs, F[free_dofs],
        )

    sigma_ip_new, _h_ip_new = fea.update_stresses(
        reduced_nodes, reduced_elements, reduced_orientations, mech_params,
        u, t_ip_old, t_ip_new, sigma_ip,
    )
    return u, sigma_ip_new


def run(nodes_file, elements_file, toolpath_file, output_prefix, scale=0.001):
    # --- Material parameters ---
    k = 0.2               # thermal conductivity [W/(m·K)]
    density = 1100.0       # [kg/m³]
    cp = 1200.0            # specific heat [J/(kg·K)]
    h_conv = 4.0           # convection coefficient [W/(m²·K)]
    emissivity = 0.9
    sbc = 5.67e-8          # Stefan-Boltzmann constant
    t_extrusion = 240.0 + 273.15  # [K]
    t_ambient = 25.0 + 273.15     # [K]

    bead_width = 0.02      # [m]
    bead_thickness = 0.005 # [m]
    thermal_analysis_time = 2.0  # [s] minimum interval between solves

    # --- Read mesh ---
    print("Reading mesh...")
    nodes, elements, volumes = fea.read_mesh(nodes_file, elements_file)
    print(f"  {nodes.shape[0]} nodes, {elements.shape[0]} elements")

    # --- Activation times ---
    print("Calculating activation times...")
    act_ids, act_times, centers, orientations = fea.calc_activation_times(
        toolpath_file, scale, nodes, elements, bead_width, bead_thickness
    )
    print(f"  {len(act_ids)} elements activated")

    # --- Layer classification ---
    layer_ids_full = fea.find_layers(nodes, elements, bead_thickness)

    # --- Time-stepping ---
    # State variables for the reduced (active) mesh
    reduced_nodes = np.zeros((0, 3))
    reduced_elements = np.zeros((0, 8), dtype=np.int64)
    element_temperatures = np.zeros((0, 8))
    layernos = np.zeros(0, dtype=np.int64)

    # Mechanical state (parallel rows to reduced_elements)
    reduced_orientations = np.zeros((0, 3))
    sigma_ip = np.zeros((0, 8, 6))
    mech_params = fea.DEFAULT_MECH_PARAMS

    initial_time = act_times[0]
    previous_activation_loc = 0
    previous_merged_layer = 1
    layers_combined = 0
    step_count = 0

    n_activated = len(act_ids)

    for i in range(n_activated - 1):
        current_time = act_times[i + 1]
        current_element = int(act_ids[i])
        current_layer = int(layer_ids_full[current_element])

        # --- Merge condition ---
        if current_layer - previous_merged_layer > 4:
            numels_before = reduced_elements.shape[0]
            previous_merged_layer += 1

            # Snapshot pre-merge mesh for mech-state projection
            old_nodes_pm = reduced_nodes
            old_elements_pm = reduced_elements
            old_layers_pm = layernos

            reduced_nodes, reduced_elements, layernos, element_temperatures = fea.merge_layers(
                reduced_nodes, reduced_elements,
                previous_merged_layer, previous_merged_layer + 1,
                layernos, element_temperatures, density, cp
            )
            sigma_ip, reduced_orientations = fea.merge_mech_state(
                old_nodes_pm, old_elements_pm, old_layers_pm,
                previous_merged_layer, previous_merged_layer + 1,
                sigma_ip, reduced_orientations,
                reduced_nodes, reduced_elements,
            )
            numels_after = reduced_elements.shape[0]
            layers_combined += 1
            if layers_combined >= 4:
                layers_combined = 0
                previous_merged_layer = current_layer

            # Write merge output
            nodal_temps, _ = fea.project_to_nodes(
                reduced_nodes, reduced_elements, element_temperatures, cp, density
            )
            step_no = int(round(current_time * 10)) - 1
            fea.write_vtk(output_prefix + "merge_", step_no, reduced_nodes, reduced_elements, nodal_temps)
            print(f"  Merged layers {previous_merged_layer}/{previous_merged_layer+1}: "
                  f"{numels_before} -> {numels_after} elements")

        # --- Add new element temperature (extrusion temp) ---
        new_temp_row = np.full((1, 8), t_extrusion)
        element_temperatures = np.vstack([element_temperatures, new_temp_row]) if element_temperatures.size > 0 else new_temp_row
        layernos = np.append(layernos, current_layer)

        # Append mechanical state for the freshly-deposited element. Orientation
        # is the bead direction frozen at deposition; σ starts at zero.
        new_orient = orientations[current_element].reshape(1, 3)
        reduced_orientations = (np.vstack([reduced_orientations, new_orient])
                                if reduced_orientations.size > 0 else new_orient)
        sigma_ip = (np.concatenate([sigma_ip, np.zeros((1, 8, 6))], axis=0)
                    if sigma_ip.size > 0 else np.zeros((1, 8, 6)))

        # --- Thermal solve interval ---
        if (current_time - initial_time) > thermal_analysis_time:
            # Get new element indices
            new_element_nos = act_ids[previous_activation_loc + 1: i + 1].astype(int)

            # Build reduced mesh from existing + new elements
            if reduced_elements.size > 0:
                existing_node_ids = reduced_elements.ravel()
                existing_coords = reduced_nodes[existing_node_ids]
            else:
                existing_coords = np.zeros((0, 3))

            new_el_raw = elements[new_element_nos]
            new_coords = nodes[new_el_raw.ravel()]

            combined_coords = np.vstack([existing_coords, new_coords]) if existing_coords.size > 0 else new_coords

            # Unique nodes (tolerance-based)
            reduced_nodes, inverse = _unique_rows_tol(combined_coords)
            _ = (existing_coords.shape[0] // 8 if existing_coords.size > 0 else 0) + new_el_raw.shape[0]
            reduced_elements = inverse.reshape(-1, 8)

            # Keep parallel mech arrays aligned with the remeshed elements,
            # mirroring the element_temperatures[:N] slicing below.
            n_act = reduced_elements.shape[0]
            sigma_ip = sigma_ip[:n_act]
            reduced_orientations = reduced_orientations[:n_act]

            # Assemble global matrices
            kg_sparse = build_sparse(fea.assemble_conduction(reduced_nodes, reduced_elements, k))
            h_data, r_data = fea.assemble_convection_radiation(
                reduced_nodes, reduced_elements, h_conv, emissivity, sbc
            )
            kh_sparse = build_sparse(h_data)
            kr_sparse = build_sparse(r_data)

            # Project to nodes
            old_nodal_temps, nodal_cap = fea.project_to_nodes(
                reduced_nodes, reduced_elements, element_temperatures[:reduced_elements.shape[0]],
                cp, density
            )

            # ODE solve: dT/dt = (-Kg*T - Kh*(T-Ta) - Kr*(T^4-Ta^4)) / C
            def rhs(t, T):
                dTdt = (-kg_sparse.dot(T)
                        - kh_sparse.dot(T - t_ambient)
                        - kr_sparse.dot(T**4 - t_ambient**4))
                return dTdt / nodal_cap

            sol = solve_ivp(rhs, [initial_time, current_time], old_nodal_temps,
                            method='RK23', rtol=1e-3, atol=1e-6)

            # Snapshot pre-solve IP temperatures for the mechanical step.
            t_ip_old = element_temperatures[:reduced_elements.shape[0]].copy()

            # Interpolate back to integration points
            new_nodal = sol.y[:, -1]
            element_temperatures = fea.interpolate_to_integration_pts(reduced_elements, new_nodal)
            t_ip_new = element_temperatures

            # --- Mechanical step (sequentially coupled, implicit) ---
            u_mech, sigma_ip = mech_solve(
                reduced_nodes, reduced_elements, reduced_orientations,
                mech_params, t_ip_old, t_ip_new, sigma_ip,
            )

            # Write output
            step_no = int(round(current_time * 10))
            fea.write_vtk(output_prefix, step_no, reduced_nodes, reduced_elements, old_nodal_temps)
            fea.write_vtk_mech(output_prefix + "mech_", step_no,
                               reduced_nodes, reduced_elements, u_mech, sigma_ip)
            step_count += 1
            sigma_xx_max = float(np.max(np.abs(sigma_ip[:, :, 0]))) if sigma_ip.size > 0 else 0.0
            print(f"  Step {step_count}: {i+1}/{n_activated} elements deposited, "
                  f"t={current_time:.1f}s, |sxx|_max={sigma_xx_max/1e6:.2f} MPa")

            initial_time = current_time
            previous_activation_loc = i

    print(f"Done. {step_count} thermal steps written.")


def _unique_rows_tol(coords, tol=1e-10):
    """Find unique rows with tolerance, return (unique_coords, inverse_mapping)."""
    if coords.shape[0] == 0:
        return coords, np.array([], dtype=np.int64)
    rounded = np.round(coords / tol) * tol
    _, idx, inv = np.unique(rounded, axis=0, return_index=True, return_inverse=True)
    return coords[idx], inv.astype(np.int64)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Thermal FEA for additive manufacturing")
    parser.add_argument("--nodes", required=True, help="Node coordinates file")
    parser.add_argument("--elements", required=True, help="Element connectivity file")
    parser.add_argument("--toolpath", required=True, help="Toolpath event series file")
    parser.add_argument("--output", default="output_files/thermal_", help="Output file prefix")
    parser.add_argument("--scale", type=float, default=0.001, help="Toolpath unit scale (mm->m)")
    args = parser.parse_args()

    run(args.nodes, args.elements, args.toolpath, args.output, args.scale)
