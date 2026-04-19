pub mod types;
pub mod quadrature;
pub mod mesh;
pub mod conduction;
pub mod convection;
pub mod temperature;
pub mod activation;
pub mod merge;
pub mod neighbors;
pub mod io;
pub mod des_material;
pub mod des_stiffness;
pub mod des_thermal_load;
pub mod des_residual_load;
pub mod des_stress;
pub mod des_crystallinity;
pub mod des_viscoelastic;
pub mod des_mech_merge;
pub mod des_solver;
mod pybridge;

use pyo3::prelude::*;

#[pymodule]
fn _thermal_fea(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // Enable rayon-based parallelism for faer sparse Cholesky. Idempotent.
    faer::set_global_parallelism(faer::Par::rayon(0));
    m.add_function(wrap_pyfunction!(pybridge::read_mesh, m)?)?;
    m.add_function(wrap_pyfunction!(pybridge::find_layers, m)?)?;
    m.add_function(wrap_pyfunction!(pybridge::calc_activation_times, m)?)?;
    m.add_function(wrap_pyfunction!(pybridge::assemble_conduction, m)?)?;
    m.add_function(wrap_pyfunction!(pybridge::assemble_convection_radiation, m)?)?;
    m.add_function(wrap_pyfunction!(pybridge::project_to_nodes, m)?)?;
    m.add_function(wrap_pyfunction!(pybridge::interpolate_to_integration_pts, m)?)?;
    m.add_function(wrap_pyfunction!(pybridge::merge_layers_py, m)?)?;
    m.add_function(wrap_pyfunction!(pybridge::write_vtk_py, m)?)?;
    m.add_function(wrap_pyfunction!(pybridge::assemble_stiffness, m)?)?;
    m.add_function(wrap_pyfunction!(pybridge::assemble_thermal_load, m)?)?;
    m.add_function(wrap_pyfunction!(pybridge::assemble_residual_load, m)?)?;
    m.add_function(wrap_pyfunction!(pybridge::update_stresses, m)?)?;
    m.add_function(wrap_pyfunction!(pybridge::merge_mech_state_py, m)?)?;
    m.add_function(wrap_pyfunction!(pybridge::write_vtk_mech_py, m)?)?;
    m.add_function(wrap_pyfunction!(pybridge::evolve_crystallinity_py, m)?)?;
    m.add_function(wrap_pyfunction!(pybridge::cholesky_solve, m)?)?;
    Ok(())
}
