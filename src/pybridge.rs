use numpy::{PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3, PyReadonlyArray4, IntoPyArray};
use pyo3::prelude::*;
use pyo3::types::PyTuple;
use ndarray::{Array1, Array2};

use crate::{mesh, conduction, convection, temperature, activation, merge, io};
use crate::{des_stiffness, des_thermal_load, des_residual_load, des_stress, des_mech_merge, des_crystallinity, des_solver};
use crate::types::{MechParams, PropertyTable, CrystParams, PronyParams, PronyBranch};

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

// --- Mechanical (residual-stress) bindings ---

/// Assemble the mechanical stiffness matrix. Returns (rows, cols, vals, n_dof).
///
/// `mech_params`: 1-D array of 13 floats (constant properties) or 2-D array of
/// shape (N, 14) for temperature-dependent tables (column 0 = temperature,
/// columns 1–13 = property values at that temperature).
///
/// `t_ip`: (n_els, 8) IP temperatures at which to evaluate material properties.
#[pyfunction]
#[pyo3(signature = (nodes, elements, orientations, mech_params, t_ip, prony_params=None, dt=None))]
pub fn assemble_stiffness<'py>(
    py: Python<'py>,
    nodes: PyReadonlyArray2<f64>,
    elements: PyReadonlyArray2<i64>,
    orientations: PyReadonlyArray2<f64>,
    mech_params: PyObject,
    t_ip: PyReadonlyArray2<f64>,
    prony_params: Option<PyReadonlyArray1<f64>>,
    dt: Option<f64>,
) -> PyResult<Bound<'py, PyTuple>> {
    let nodes_arr = nodes.as_array().to_owned();
    let elements_usize = to_usize_array2(&elements.as_array().to_owned());
    let orient_arr = orientations.as_array().to_owned();
    let p = unpack_mech_params_flex(py, &mech_params)?;
    let t_ip_arr = t_ip.as_array().to_owned();
    let pp = prony_params.as_ref().map(|a| unpack_prony_params(&a.as_array())).transpose()?;
    let prony_arg = match (&pp, dt) {
        (Some(pp), Some(dt)) => Some((pp, dt)),
        _ => None,
    };
    let triples = des_stiffness::generate_stiffness_matrices(
        &nodes_arr, &elements_usize, &orient_arr, &p, &t_ip_arr, prony_arg,
    );
    sparse_to_py(py, &triples)
}

/// Assemble the global thermal load vector (length 3N).
#[pyfunction]
#[pyo3(signature = (nodes, elements, orientations, mech_params, t_ip_old, t_ip_new, cryst_params=None, xc_old=None, xc_new=None, prony_params=None, dt=None))]
pub fn assemble_thermal_load<'py>(
    py: Python<'py>,
    nodes: PyReadonlyArray2<f64>,
    elements: PyReadonlyArray2<i64>,
    orientations: PyReadonlyArray2<f64>,
    mech_params: PyObject,
    t_ip_old: PyReadonlyArray2<f64>,
    t_ip_new: PyReadonlyArray2<f64>,
    cryst_params: Option<PyReadonlyArray1<f64>>,
    xc_old: Option<PyReadonlyArray2<f64>>,
    xc_new: Option<PyReadonlyArray2<f64>>,
    prony_params: Option<PyReadonlyArray1<f64>>,
    dt: Option<f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let nodes_arr = nodes.as_array().to_owned();
    let elements_usize = to_usize_array2(&elements.as_array().to_owned());
    let orient_arr = orientations.as_array().to_owned();
    let p = unpack_mech_params_flex(py, &mech_params)?;
    let t_old = t_ip_old.as_array().to_owned();
    let t_new = t_ip_new.as_array().to_owned();
    let cp = cryst_params.as_ref().map(|a| unpack_cryst_params(&a.as_array())).transpose()?;
    let xc_old_arr = xc_old.map(|a| a.as_array().to_owned());
    let xc_new_arr = xc_new.map(|a| a.as_array().to_owned());
    let cryst_arg = match (&cp, &xc_old_arr, &xc_new_arr) {
        (Some(cp), Some(xo), Some(xn)) => Some((cp, xo, xn)),
        _ => None,
    };
    let pp = prony_params.as_ref().map(|a| unpack_prony_params(&a.as_array())).transpose()?;
    let prony_arg = match (&pp, dt) {
        (Some(pp), Some(dt)) => Some((pp, dt)),
        _ => None,
    };
    let f = des_thermal_load::assemble_thermal_load(
        &nodes_arr, &elements_usize, &orient_arr, &p, &t_old, &t_new,
        cryst_arg.map(|(cp, xo, xn)| (cp as &CrystParams, xo as &Array2<f64>, xn as &Array2<f64>)),
        prony_arg.map(|(pp, dt)| (pp as &PronyParams, dt)),
    );
    Ok(f.into_pyarray(py))
}

/// Assemble the global residual-stress load vector (length 3N).
#[pyfunction]
#[pyo3(signature = (nodes, elements, sigma_ip, prony_relax=None))]
pub fn assemble_residual_load<'py>(
    py: Python<'py>,
    nodes: PyReadonlyArray2<f64>,
    elements: PyReadonlyArray2<i64>,
    sigma_ip: PyReadonlyArray3<f64>,
    prony_relax: Option<PyReadonlyArray3<f64>>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let nodes_arr = nodes.as_array().to_owned();
    let elements_usize = to_usize_array2(&elements.as_array().to_owned());
    let sigma = sigma_ip.as_array().to_owned();
    let relax = prony_relax.map(|a| a.as_array().to_owned());
    let f = des_residual_load::assemble_residual_load(
        &nodes_arr, &elements_usize, &sigma, relax.as_ref(),
    );
    Ok(f.into_pyarray(py))
}

/// Update IP stresses given the nodal displacement increment. Returns the new
/// (n_els, 8, 6) σ array (input is not mutated).
#[pyfunction]
#[pyo3(signature = (nodes, elements, orientations, mech_params, u, t_ip_old, t_ip_new, sigma_ip, cryst_params=None, xc_old=None, xc_new=None, prony_params=None, dt=None, h_ip=None))]
pub fn update_stresses<'py>(
    py: Python<'py>,
    nodes: PyReadonlyArray2<f64>,
    elements: PyReadonlyArray2<i64>,
    orientations: PyReadonlyArray2<f64>,
    mech_params: PyObject,
    u: PyReadonlyArray1<f64>,
    t_ip_old: PyReadonlyArray2<f64>,
    t_ip_new: PyReadonlyArray2<f64>,
    sigma_ip: PyReadonlyArray3<f64>,
    cryst_params: Option<PyReadonlyArray1<f64>>,
    xc_old: Option<PyReadonlyArray2<f64>>,
    xc_new: Option<PyReadonlyArray2<f64>>,
    prony_params: Option<PyReadonlyArray1<f64>>,
    dt: Option<f64>,
    h_ip: Option<PyReadonlyArray4<f64>>,
) -> PyResult<Bound<'py, PyTuple>> {
    let nodes_arr = nodes.as_array().to_owned();
    let elements_usize = to_usize_array2(&elements.as_array().to_owned());
    let orient_arr = orientations.as_array().to_owned();
    let p = unpack_mech_params_flex(py, &mech_params)?;
    let u_arr = u.as_array().to_owned();
    let t_old = t_ip_old.as_array().to_owned();
    let t_new = t_ip_new.as_array().to_owned();
    let mut sigma = sigma_ip.as_array().to_owned();
    let cp = cryst_params.as_ref().map(|a| unpack_cryst_params(&a.as_array())).transpose()?;
    let xc_old_arr = xc_old.map(|a| a.as_array().to_owned());
    let xc_new_arr = xc_new.map(|a| a.as_array().to_owned());
    let cryst_arg = match (&cp, &xc_old_arr, &xc_new_arr) {
        (Some(cp), Some(xo), Some(xn)) => Some((cp as &CrystParams, xo as &Array2<f64>, xn as &Array2<f64>)),
        _ => None,
    };
    let pp = prony_params.as_ref().map(|a| unpack_prony_params(&a.as_array())).transpose()?;
    let prony_arg = match (&pp, dt) {
        (Some(pp), Some(dt)) => Some((pp as &PronyParams, dt)),
        _ => None,
    };
    let h_arr = h_ip.map(|a| a.as_array().to_owned());
    let h_ip_new = des_stress::update_stresses(
        &nodes_arr, &elements_usize, &orient_arr, &p,
        &u_arr, &t_old, &t_new, &mut sigma,
        cryst_arg, prony_arg, h_arr.as_ref(),
    );
    let sigma_py = sigma.into_pyarray(py);
    match h_ip_new {
        Some(h) => Ok(PyTuple::new(py, &[
            sigma_py.into_any(),
            h.into_pyarray(py).into_any(),
        ])?),
        None => Ok(PyTuple::new(py, &[
            sigma_py.into_any(),
            py.None().into_bound(py),
        ])?),
    }
}

/// Project per-IP stress and orientations through a layer merge.
/// Returns (sigma_ip_new, orientations_new) on the post-merge mesh.
#[pyfunction]
pub fn merge_mech_state_py<'py>(
    py: Python<'py>,
    old_nodes: PyReadonlyArray2<f64>,
    old_elements: PyReadonlyArray2<i64>,
    layer_ids: PyReadonlyArray1<i64>,
    l1: usize,
    l2: usize,
    sigma_ip_old: PyReadonlyArray3<f64>,
    orientations_old: PyReadonlyArray2<f64>,
    new_nodes: PyReadonlyArray2<f64>,
    new_elements: PyReadonlyArray2<i64>,
) -> PyResult<Bound<'py, PyTuple>> {
    let old_nodes_arr = old_nodes.as_array().to_owned();
    let old_elements_usize = to_usize_array2(&old_elements.as_array().to_owned());
    let layers: Vec<usize> = layer_ids.as_array().iter().map(|&x| x as usize).collect();
    let sigma_old = sigma_ip_old.as_array().to_owned();
    let orient_old = orientations_old.as_array().to_owned();
    let new_nodes_arr = new_nodes.as_array().to_owned();
    let new_elements_usize = to_usize_array2(&new_elements.as_array().to_owned());

    let res = des_mech_merge::merge_mech_state(
        &old_nodes_arr, &old_elements_usize, &layers, l1, l2,
        &sigma_old, &orient_old,
        &new_nodes_arr, &new_elements_usize,
    );
    Ok(PyTuple::new(py, &[
        res.sigma_ip.into_pyarray(py).into_any(),
        res.orientations.into_pyarray(py).into_any(),
    ])?)
}

/// Write a mechanical-state VTK (nodal displacement + per-element σ tensor).
#[pyfunction]
pub fn write_vtk_mech_py(
    filename: &str,
    step_no: usize,
    nodes: PyReadonlyArray2<f64>,
    elements: PyReadonlyArray2<i64>,
    nodal_disp: PyReadonlyArray1<f64>,
    sigma_ip: PyReadonlyArray3<f64>,
) -> PyResult<()> {
    let nodes_arr = nodes.as_array().to_owned();
    let elements_usize = to_usize_array2(&elements.as_array().to_owned());
    let disp = nodal_disp.as_array().to_owned();
    let sigma = sigma_ip.as_array().to_owned();
    io::write_vtk_mech(filename, step_no, &nodes_arr, &elements_usize, &disp, &sigma);
    Ok(())
}

/// Evolve crystallinity at all integration points. Returns x_c_ip_new (n_els, 8).
#[pyfunction]
pub fn evolve_crystallinity_py<'py>(
    py: Python<'py>,
    t_ip_old: PyReadonlyArray2<f64>,
    t_ip_new: PyReadonlyArray2<f64>,
    dt: f64,
    x_c_ip: PyReadonlyArray2<f64>,
    cryst_params: PyReadonlyArray1<f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let t_old = t_ip_old.as_array().to_owned();
    let t_new = t_ip_new.as_array().to_owned();
    let mut xc = x_c_ip.as_array().to_owned();
    let cp = unpack_cryst_params(&cryst_params.as_array())?;
    des_crystallinity::evolve_crystallinity(&t_old, &t_new, dt, &mut xc, &cp);
    Ok(xc.into_pyarray(py))
}

/// Solve K_ff u_f = F_f via faer sparse Cholesky on the free-DOF subspace.
///
/// Inputs are the COO triples of the full assembled K (both triangles, as
/// produced by `assemble_stiffness`), the full DOF count, the free-DOF
/// indices, and F restricted to the free DOFs.
///
/// `regularization` (optional, default 0.0): adds a scalar to every diagonal
/// of K_ff before factorization. Use a small value (~1e-8 × max diagonal)
/// to stabilize cases with disconnected/floating DOFs.
#[pyfunction]
#[pyo3(signature = (rows, cols, vals, ndof, free_dofs, rhs, regularization=0.0))]
pub fn cholesky_solve<'py>(
    py: Python<'py>,
    rows: PyReadonlyArray1<i64>,
    cols: PyReadonlyArray1<i64>,
    vals: PyReadonlyArray1<f64>,
    ndof: usize,
    free_dofs: PyReadonlyArray1<i64>,
    rhs: PyReadonlyArray1<f64>,
    regularization: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let rows_v: Vec<usize> = rows.as_array().iter().map(|&x| x as usize).collect();
    let cols_v: Vec<usize> = cols.as_array().iter().map(|&x| x as usize).collect();
    let vals_v: Vec<f64> = vals.as_array().to_vec();
    let free_v: Vec<usize> = free_dofs.as_array().iter().map(|&x| x as usize).collect();
    let rhs_v: Vec<f64> = rhs.as_array().to_vec();

    let u = des_solver::cholesky_solve(
        &rows_v, &cols_v, &vals_v, ndof, &free_v, &rhs_v, regularization,
    )
    .map_err(pyo3::exceptions::PyRuntimeError::new_err)?;
    Ok(Array1::from(u).into_pyarray(py))
}

// --- Helpers ---

/// Unpack mech_params from Python.
///
/// Accepts either:
///   - 1-D array of 13 floats (constant properties, backward compatible):
///     `[E1,E2,E3, nu12,nu23,nu31, G12,G23,G31, alpha1,alpha2,alpha3, t_glass]`
///   - 2-D array of shape (N, 14) for temperature-dependent tables:
///     column 0 = temperature, columns 1–13 = properties at that temperature.
fn unpack_mech_params_flex(py: Python<'_>, obj: &PyObject) -> PyResult<MechParams> {
    let bound = obj.bind(py);

    if let Ok(arr1d) = bound.extract::<PyReadonlyArray1<f64>>() {
        let v = arr1d.as_array();
        if v.len() != 13 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                format!("mech_params 1-D must have length 13, got {}", v.len()),
            ));
        }
        return Ok(MechParams {
            e: [PropertyTable::new_constant(v[0]),
                PropertyTable::new_constant(v[1]),
                PropertyTable::new_constant(v[2])],
            nu: [PropertyTable::new_constant(v[3]),
                 PropertyTable::new_constant(v[4]),
                 PropertyTable::new_constant(v[5])],
            g: [PropertyTable::new_constant(v[6]),
                PropertyTable::new_constant(v[7]),
                PropertyTable::new_constant(v[8])],
            alpha: [PropertyTable::new_constant(v[9]),
                    PropertyTable::new_constant(v[10]),
                    PropertyTable::new_constant(v[11])],
            t_glass: v[12],
        });
    }

    if let Ok(arr2d) = bound.extract::<PyReadonlyArray2<f64>>() {
        let v = arr2d.as_array();
        let nrows = v.nrows();
        let ncols = v.ncols();
        if ncols != 14 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                format!("mech_params 2-D must have 14 columns (T + 13 props), got {}", ncols),
            ));
        }
        if nrows < 1 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "mech_params table must have at least 1 row",
            ));
        }
        let temps: Vec<f64> = (0..nrows).map(|i| v[[i, 0]]).collect();
        let col = |c: usize| -> PropertyTable {
            let vals: Vec<f64> = (0..nrows).map(|i| v[[i, c]]).collect();
            PropertyTable::new(temps.clone(), vals)
        };
        let t_glass = v[[0, 13]];
        return Ok(MechParams {
            e: [col(1), col(2), col(3)],
            nu: [col(4), col(5), col(6)],
            g: [col(7), col(8), col(9)],
            alpha: [col(10), col(11), col(12)],
            t_glass,
        });
    }

    Err(pyo3::exceptions::PyTypeError::new_err(
        "mech_params must be a 1-D array (13,) or 2-D array (N, 14)",
    ))
}

/// Unpack cryst_params: [n, x_c_max, t_melt, shrinkage_1, shrinkage_2, shrinkage_3, T1, K1, T2, K2, ...]
fn unpack_cryst_params(v: &ndarray::ArrayView1<f64>) -> PyResult<CrystParams> {
    if v.len() < 8 || (v.len() - 6) % 2 != 0 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            format!("cryst_params must have 6 + 2*N_k entries, got {}", v.len()),
        ));
    }
    let n_k = (v.len() - 6) / 2;
    let mut temps = Vec::with_capacity(n_k);
    let mut vals = Vec::with_capacity(n_k);
    for i in 0..n_k {
        temps.push(v[6 + 2 * i]);
        vals.push(v[6 + 2 * i + 1]);
    }
    Ok(CrystParams {
        n: v[0],
        x_c_max: v[1],
        t_melt: v[2],
        shrinkage: [v[3], v[4], v[5]],
        k_table: PropertyTable::new(temps, vals),
    })
}

/// Unpack prony_params: [t_ref, c1, c2, g1, tau1, g2, tau2, ...]
fn unpack_prony_params(v: &ndarray::ArrayView1<f64>) -> PyResult<PronyParams> {
    if v.len() < 5 || (v.len() - 3) % 2 != 0 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            format!("prony_params must have 3 + 2*N_branches entries, got {}", v.len()),
        ));
    }
    let n_b = (v.len() - 3) / 2;
    let mut branches = Vec::with_capacity(n_b);
    for i in 0..n_b {
        branches.push(PronyBranch {
            g: v[3 + 2 * i],
            tau: v[3 + 2 * i + 1],
        });
    }
    Ok(PronyParams {
        t_ref: v[0],
        c1: v[1],
        c2: v[2],
        branches,
    })
}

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
