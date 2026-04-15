"""Thermal FEA library for additive manufacturing simulation.

Core computations are in Rust (via _thermal_fea), orchestration in Python.
"""

from thermal_fea._thermal_fea import (
    read_mesh,
    find_layers,
    calc_activation_times,
    assemble_conduction,
    assemble_convection_radiation,
    project_to_nodes,
    interpolate_to_integration_pts,
    merge_layers_py as merge_layers,
    write_vtk_py as write_vtk,
)

__all__ = [
    "read_mesh",
    "find_layers",
    "calc_activation_times",
    "assemble_conduction",
    "assemble_convection_radiation",
    "project_to_nodes",
    "interpolate_to_integration_pts",
    "merge_layers",
    "write_vtk",
]
