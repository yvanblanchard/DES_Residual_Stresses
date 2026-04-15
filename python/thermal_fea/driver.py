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
            reduced_nodes, reduced_elements, layernos, element_temperatures = fea.merge_layers(
                reduced_nodes, reduced_elements,
                previous_merged_layer, previous_merged_layer + 1,
                layernos, element_temperatures, density, cp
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
            total_el_count = (existing_coords.shape[0] // 8 if existing_coords.size > 0 else 0) + new_el_raw.shape[0]
            reduced_elements = inverse.reshape(-1, 8)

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

            # Interpolate back to integration points
            new_nodal = sol.y[:, -1]
            element_temperatures = fea.interpolate_to_integration_pts(reduced_elements, new_nodal)

            # Write output
            step_no = int(round(current_time * 10))
            fea.write_vtk(output_prefix, step_no, reduced_nodes, reduced_elements, old_nodal_temps)
            step_count += 1
            print(f"  Step {step_count}: {i+1}/{n_activated} elements deposited, t={current_time:.1f}s")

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
