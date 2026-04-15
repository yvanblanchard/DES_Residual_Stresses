use ndarray::Array2;

use crate::quadrature::{shape_derivatives, jacobian_and_b, GAUSS_PTS_3D};
use crate::types::SparseTriples;

/// Generate element conduction matrices and return COO sparse triples for global assembly.
/// Translates generate_conduction_matrix.m.
pub fn generate_conduction_matrices(
    nodes: &Array2<f64>,
    elements: &Array2<usize>,
    conductivity: f64,
) -> SparseTriples {
    let n_els = elements.nrows();
    let n_nodes = nodes.nrows();
    let nnz = n_els * 64; // 8x8 per element

    let mut rows = Vec::with_capacity(nnz);
    let mut cols = Vec::with_capacity(nnz);
    let mut vals = Vec::with_capacity(nnz);

    for k in 0..n_els {
        let mut nds = [0usize; 8];
        let mut coords = [[0.0f64; 3]; 8];
        for j in 0..8 {
            nds[j] = elements[[k, j]];
            coords[j] = [nodes[[nds[j], 0]], nodes[[nds[j], 1]], nodes[[nds[j], 2]]];
        }

        // Element stiffness matrix 8x8
        let mut el_k = [[0.0f64; 8]; 8];

        for gp in &GAUSS_PTS_3D {
            let dn = shape_derivatives(gp[0], gp[1], gp[2]);
            let (dv, b) = jacobian_and_b(&dn, &coords);

            // el_K += B^T * (k*I) * B * dV
            // B is 3x8, so B^T * k*I * B = k * (B^T * B) but with separate rows
            for i in 0..8 {
                for j in 0..8 {
                    let mut s = 0.0;
                    for d in 0..3 {
                        s += b[d][i] * b[d][j];
                    }
                    el_k[i][j] += conductivity * s * dv;
                }
            }
        }

        // Store as COO triples
        for i in 0..8 {
            for j in 0..8 {
                rows.push(nds[i]);
                cols.push(nds[j]);
                vals.push(el_k[i][j]);
            }
        }
    }

    SparseTriples { rows, cols, vals, shape: (n_nodes, n_nodes) }
}
