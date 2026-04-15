use ndarray::{Array1, Array2};

use crate::quadrature::{shape_functions, shape_derivatives, jacobian_det, GAUSS_PTS_3D};

/// L2 projection: element integration point temperatures -> nodal temperatures.
/// Returns (nodal_temperatures, nodal_heat_capacities).
/// Translates calculate_old_nodal_temperatures.m.
pub fn nodal_from_integration_points(
    nodes: &Array2<f64>,
    elements: &Array2<usize>,
    element_temperatures: &Array2<f64>,
    specific_heat: f64,
    density: f64,
) -> (Array1<f64>, Array1<f64>) {
    let n_nodes = nodes.nrows();
    let n_els = elements.nrows();

    let mut nodal_heat = Array1::<f64>::zeros(n_nodes);
    let mut nodal_cap = Array1::<f64>::zeros(n_nodes);

    for k in 0..n_els {
        let mut coords = [[0.0f64; 3]; 8];
        let mut nds = [0usize; 8];
        for j in 0..8 {
            nds[j] = elements[[k, j]];
            coords[j] = [nodes[[nds[j], 0]], nodes[[nds[j], 1]], nodes[[nds[j], 2]]];
        }

        for (j, gp) in GAUSS_PTS_3D.iter().enumerate() {
            let n = shape_functions(gp[0], gp[1], gp[2]);
            let dn = shape_derivatives(gp[0], gp[1], gp[2]);
            let dv = jacobian_det(&dn, &coords);
            let temp = element_temperatures[[k, j]];

            for i in 0..8 {
                let w = dv * density * specific_heat * n[i];
                nodal_heat[nds[i]] += w * temp;
                nodal_cap[nds[i]] += w;
            }
        }
    }

    let mut nodal_temps = Array1::<f64>::zeros(n_nodes);
    for i in 0..n_nodes {
        if nodal_cap[i] > 0.0 {
            nodal_temps[i] = nodal_heat[i] / nodal_cap[i];
        }
    }

    (nodal_temps, nodal_cap)
}

/// Interpolate nodal temperatures back to element integration points.
/// Returns (M x 8) matrix of integration point temperatures.
/// Translates calculate_new_integration_pt_temperature.m.
pub fn integration_points_from_nodal(
    elements: &Array2<usize>,
    nodal_temps: &Array1<f64>,
) -> Array2<f64> {
    let n_els = elements.nrows();
    let mut ipt = Array2::<f64>::zeros((n_els, 8));

    for k in 0..n_els {
        let mut nd_temps = [0.0f64; 8];
        for j in 0..8 {
            nd_temps[j] = nodal_temps[elements[[k, j]]];
        }

        for (j, gp) in GAUSS_PTS_3D.iter().enumerate() {
            let n = shape_functions(gp[0], gp[1], gp[2]);
            let mut t = 0.0;
            for i in 0..8 {
                t += nd_temps[i] * n[i];
            }
            ipt[[k, j]] = t;
        }
    }

    ipt
}
