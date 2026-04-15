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
mod pybridge;

use pyo3::prelude::*;

#[pymodule]
fn _thermal_fea(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(pybridge::read_mesh, m)?)?;
    m.add_function(wrap_pyfunction!(pybridge::find_layers, m)?)?;
    m.add_function(wrap_pyfunction!(pybridge::calc_activation_times, m)?)?;
    m.add_function(wrap_pyfunction!(pybridge::assemble_conduction, m)?)?;
    m.add_function(wrap_pyfunction!(pybridge::assemble_convection_radiation, m)?)?;
    m.add_function(wrap_pyfunction!(pybridge::project_to_nodes, m)?)?;
    m.add_function(wrap_pyfunction!(pybridge::interpolate_to_integration_pts, m)?)?;
    m.add_function(wrap_pyfunction!(pybridge::merge_layers_py, m)?)?;
    m.add_function(wrap_pyfunction!(pybridge::write_vtk_py, m)?)?;
    Ok(())
}
