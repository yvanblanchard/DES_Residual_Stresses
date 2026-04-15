use numpy::{PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, IntoPyArray};
use pyo3::prelude::*;
use pyo3::types::PyTuple;
use ndarray::{Array1, Array2};

use crate::{mesh, conduction, convection, temperature, activation, merge, io};

/// Read an Abaqus-format mesh. Returns (nodes, elements, volumes).
#[pyfunction]
pub fn read_mesh<'py>(
    py: Python<'py>,
    node_file: &str,
    element_file: &str,
) -> PyResult<Bound<'py, PyTuple>> {
    let m = mesh::read_mesh(node_file, element_file);
    // Convert usize elements to i64 for numpy compatibility
    let n_els = m.elements.nrows();
    let mut elements_i64 = Array2::<i64>::zeros((n_els, 8));
    for i in 0..n_els {
        for j in 0..8 {
            elements_i64[[i, j]] = m.elements[[i, j]] as i64;
        }
    }
    let nodes = m.nodes.into_pyarray(py);
    let elements = elements_i64.into_pyarray(py);
    let volumes = m.element_volumes.into_pyarray(py);
    Ok(PyTuple::new(py, &[nodes.into_any(), elements.into_any(), volumes.into_any()])?)
}

/// Classify elements into layers. Returns layer_ids array.
#[pyfunction]
pub fn find_layers<'py>(
    py: Python<'py>,
    nodes: PyReadonlyArray2<f64>,
    elements: PyReadonlyArray2<i64>,
    bead_height: f64,
) -> PyResult<Bound<'py, PyArray1<i64>>> {
    let nodes_arr = nodes.as_array().to_owned();
    let elements_usize = to_usize_array2(&elements.as_array().to_owned());
    let layers = mesh::find_elements_layer(&nodes_arr, &elements_usize, bead_height);
    let layers_i64: Array1<i64> = Array1::from_iter(layers.into_iter().map(|x| x as i64));
    Ok(layers_i64.into_pyarray(py))
}

/// Calculate element activation times from toolpath.
/// Returns (element_ids, activation_times, centers, orientations).
#[pyfunction]
pub fn calc_activation_times<'py>(
    py: Python<'py>,
    toolpath_file: &str,
    scale_factor: f64,
    nodes: PyReadonlyArray2<f64>,
    elements: PyReadonlyArray2<i64>,
    bead_width: f64,
    bead_thickness: f64,
) -> PyResult<Bound<'py, PyTuple>> {
    let nodes_arr = nodes.as_array().to_owned();
    let elements_usize = to_usize_array2(&elements.as_array().to_owned());
    let data = activation::calculate_activation_times(
        toolpath_file, scale_factor, &nodes_arr, &elements_usize, bead_width, bead_thickness,
    );
    let n = data.entries.len();
    let mut ids = Array1::<i64>::zeros(n);
    let mut times = Array1::<f64>::zeros(n);
    for (i, &(id, t)) in data.entries.iter().enumerate() {
        ids[i] = id as i64;
        times[i] = t;
    }
    Ok(PyTuple::new(py, &[
        ids.into_pyarray(py).into_any(),
        times.into_pyarray(py).into_any(),
        data.centers.into_pyarray(py).into_any(),
        data.orientations.into_pyarray(py).into_any(),
    ])?)
}

/// Assemble global conduction matrix. Returns (rows, cols, vals, n_nodes).
#[pyfunction]
pub fn assemble_conduction<'py>(
    py: Python<'py>,
    nodes: PyReadonlyArray2<f64>,
    elements: PyReadonlyArray2<i64>,
    conductivity: f64,
) -> PyResult<Bound<'py, PyTuple>> {
    let nodes_arr = nodes.as_array().to_owned();
    let elements_usize = to_usize_array2(&elements.as_array().to_owned());
    let triples = conduction::generate_conduction_matrices(&nodes_arr, &elements_usize, conductivity);
    sparse_to_py(py, &triples)
}

/// Assemble convection and radiation matrices.
/// Returns ((h_rows, h_cols, h_vals, n), (r_rows, r_cols, r_vals, n)).
#[pyfunction]
pub fn assemble_convection_radiation<'py>(
    py: Python<'py>,
    nodes: PyReadonlyArray2<f64>,
    elements: PyReadonlyArray2<i64>,
    h: f64,
    emissivity: f64,
    sbc: f64,
) -> PyResult<Bound<'py, PyTuple>> {
    let nodes_arr = nodes.as_array().to_owned();
    let elements_usize = to_usize_array2(&elements.as_array().to_owned());
    let (ht, rt) = convection::generate_convection_radiation_matrices(
        &nodes_arr, &elements_usize, h, emissivity, sbc,
    );
    let h_tuple = sparse_to_py(py, &ht)?;
    let r_tuple = sparse_to_py(py, &rt)?;
    Ok(PyTuple::new(py, &[h_tuple.into_any(), r_tuple.into_any()])?)
}

/// Project element integration point temperatures to nodal temperatures.
/// Returns (nodal_temps, nodal_heat_capacities).
#[pyfunction]
pub fn project_to_nodes<'py>(
    py: Python<'py>,
    nodes: PyReadonlyArray2<f64>,
    elements: PyReadonlyArray2<i64>,
    element_temps: PyReadonlyArray2<f64>,
    specific_heat: f64,
    density: f64,
) -> PyResult<Bound<'py, PyTuple>> {
    let nodes_arr = nodes.as_array().to_owned();
    let elements_usize = to_usize_array2(&elements.as_array().to_owned());
    let temps_arr = element_temps.as_array().to_owned();
    let (nt, nc) = temperature::nodal_from_integration_points(
        &nodes_arr, &elements_usize, &temps_arr, specific_heat, density,
    );
    Ok(PyTuple::new(py, &[
        nt.into_pyarray(py).into_any(),
        nc.into_pyarray(py).into_any(),
    ])?)
}

/// Interpolate nodal temperatures to integration points. Returns (M x 8) array.
#[pyfunction]
pub fn interpolate_to_integration_pts<'py>(
    py: Python<'py>,
    elements: PyReadonlyArray2<i64>,
    nodal_temps: PyReadonlyArray1<f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let elements_usize = to_usize_array2(&elements.as_array().to_owned());
    let nt = nodal_temps.as_array().to_owned();
    let result = temperature::integration_points_from_nodal(&elements_usize, &nt);
    Ok(result.into_pyarray(py))
}

/// Merge two adjacent layers. Returns (new_nodes, new_elements, new_layer_ids, new_element_temps).
#[pyfunction]
pub fn merge_layers_py<'py>(
    py: Python<'py>,
    nodes: PyReadonlyArray2<f64>,
    elements: PyReadonlyArray2<i64>,
    l1: usize,
    l2: usize,
    layer_ids: PyReadonlyArray1<i64>,
    element_temps: PyReadonlyArray2<f64>,
    density: f64,
    specific_heat: f64,
) -> PyResult<Bound<'py, PyTuple>> {
    let nodes_arr = nodes.as_array().to_owned();
    let elements_usize = to_usize_array2(&elements.as_array().to_owned());
    let layers: Vec<usize> = layer_ids.as_array().iter().map(|&x| x as usize).collect();
    let temps_arr = element_temps.as_array().to_owned();

    let result = merge::merge_layers(
        &nodes_arr, &elements_usize, l1, l2, &layers, &temps_arr, density, specific_heat,
    );

    let n_els = result.elements.nrows();
    let mut elements_i64 = Array2::<i64>::zeros((n_els, 8));
    for i in 0..n_els {
        for j in 0..8 { elements_i64[[i, j]] = result.elements[[i, j]] as i64; }
    }
    let layers_i64: Array1<i64> = Array1::from_iter(result.layer_ids.into_iter().map(|x| x as i64));

    Ok(PyTuple::new(py, &[
        result.nodes.into_pyarray(py).into_any(),
        elements_i64.into_pyarray(py).into_any(),
        layers_i64.into_pyarray(py).into_any(),
        result.element_temperatures.into_pyarray(py).into_any(),
    ])?)
}

/// Write VTK output file.
#[pyfunction]
pub fn write_vtk_py(
    filename: &str,
    step_no: usize,
    nodes: PyReadonlyArray2<f64>,
    elements: PyReadonlyArray2<i64>,
    nodal_temps: PyReadonlyArray1<f64>,
) -> PyResult<()> {
    let nodes_arr = nodes.as_array().to_owned();
    let elements_usize = to_usize_array2(&elements.as_array().to_owned());
    let temps = nodal_temps.as_array().to_owned();
    io::write_vtk(filename, step_no, &nodes_arr, &elements_usize, &temps);
    Ok(())
}

// --- Helpers ---

fn to_usize_array2(arr: &Array2<i64>) -> Array2<usize> {
    let mut out = Array2::<usize>::zeros((arr.nrows(), arr.ncols()));
    for i in 0..arr.nrows() {
        for j in 0..arr.ncols() {
            out[[i, j]] = arr[[i, j]] as usize;
        }
    }
    out
}

fn sparse_to_py<'py>(
    py: Python<'py>,
    triples: &crate::types::SparseTriples,
) -> PyResult<Bound<'py, PyTuple>> {
    let rows: Array1<i64> = Array1::from_iter(triples.rows.iter().map(|&x| x as i64));
    let cols: Array1<i64> = Array1::from_iter(triples.cols.iter().map(|&x| x as i64));
    let vals: Array1<f64> = Array1::from(triples.vals.clone());
    let n = triples.shape.0 as i64;
    Ok(PyTuple::new(py, &[
        rows.into_pyarray(py).into_any(),
        cols.into_pyarray(py).into_any(),
        vals.into_pyarray(py).into_any(),
        n.into_pyobject(py)?.into_any(),
    ])?)
}
