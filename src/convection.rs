use ndarray::Array2;
use std::collections::HashMap;

use crate::quadrature::{shape_functions_quad4, GAUSS_PTS_2D};
use crate::types::{SparseTriples, HEX8_FACES};

/// Compute area of a 3D quadrilateral via two triangles.
/// Translates calc_quad_area.m.
fn calc_quad_area(pts: &[[f64; 3]; 4]) -> f64 {
    let pq = [pts[1][0] - pts[0][0], pts[1][1] - pts[0][1], pts[1][2] - pts[0][2]];
    let pr = [pts[2][0] - pts[0][0], pts[2][1] - pts[0][1], pts[2][2] - pts[0][2]];
    let cross1 = [
        pq[1] * pr[2] - pq[2] * pr[1],
        pq[2] * pr[0] - pq[0] * pr[2],
        pq[0] * pr[1] - pq[1] * pr[0],
    ];
    let a1 = 0.5 * (cross1[0] * cross1[0] + cross1[1] * cross1[1] + cross1[2] * cross1[2]).sqrt();

    let rs = [pts[3][0] - pts[2][0], pts[3][1] - pts[2][1], pts[3][2] - pts[2][2]];
    let rp = [pts[0][0] - pts[2][0], pts[0][1] - pts[2][1], pts[0][2] - pts[2][2]];
    let cross2 = [
        rs[1] * rp[2] - rs[2] * rp[1],
        rs[2] * rp[0] - rs[0] * rp[2],
        rs[0] * rp[1] - rs[1] * rp[0],
    ];
    let a2 = 0.5 * (cross2[0] * cross2[0] + cross2[1] * cross2[1] + cross2[2] * cross2[2]).sqrt();

    a1 + a2
}

/// Find exposed faces (faces belonging to only one element).
/// Returns a boolean array (n_els x 6).
fn find_exposed_faces(elements: &Array2<usize>) -> Vec<[bool; 6]> {
    let n_els = elements.nrows();

    // Build sorted face -> count map
    let mut face_count: HashMap<[usize; 4], usize> = HashMap::new();
    for k in 0..n_els {
        for f in 0..6 {
            let mut face_nodes = [0usize; 4];
            for i in 0..4 {
                face_nodes[i] = elements[[k, HEX8_FACES[f][i]]];
            }
            face_nodes.sort();
            *face_count.entry(face_nodes).or_insert(0) += 1;
        }
    }

    let mut exposed = vec![[false; 6]; n_els];
    for k in 0..n_els {
        for f in 0..6 {
            let mut face_nodes = [0usize; 4];
            for i in 0..4 {
                face_nodes[i] = elements[[k, HEX8_FACES[f][i]]];
            }
            face_nodes.sort();
            exposed[k][f] = face_count[&face_nodes] == 1;
        }
    }
    exposed
}

/// Generate convection and radiation element matrices for exposed faces.
/// Returns (H_triples, R_triples) in COO format.
/// Translates generate_convection_and_radation_element_matrices.m.
pub fn generate_convection_radiation_matrices(
    nodes: &Array2<f64>,
    elements: &Array2<usize>,
    h: f64,
    emissivity: f64,
    sbc: f64,
) -> (SparseTriples, SparseTriples) {
    let n_els = elements.nrows();
    let n_nodes = nodes.nrows();
    let exposed = find_exposed_faces(elements);

    let mut h_rows = Vec::new();
    let mut h_cols = Vec::new();
    let mut h_vals = Vec::new();
    let mut r_rows = Vec::new();
    let mut r_cols = Vec::new();
    let mut r_vals = Vec::new();

    // We need to produce 8x8 element matrices like MATLAB does, accumulating face contributions
    for k in 0..n_els {
        let mut nds = [0usize; 8];
        let mut el_coords = [[0.0f64; 3]; 8];
        for i in 0..8 {
            nds[i] = elements[[k, i]];
            el_coords[i] = [nodes[[nds[i], 0]], nodes[[nds[i], 1]], nodes[[nds[i], 2]]];
        }

        let mut el_h = [[0.0f64; 8]; 8];
        let mut el_r = [[0.0f64; 8]; 8];
        let mut has_exposed = false;

        for f in 0..6 {
            if !exposed[k][f] { continue; }
            has_exposed = true;

            let face = HEX8_FACES[f];
            let mut face_pts = [[0.0f64; 3]; 4];
            for i in 0..4 {
                face_pts[i] = el_coords[face[i]];
            }
            let area = calc_quad_area(&face_pts);

            // 4-point Gauss quadrature on face
            for gp in &GAUSS_PTS_2D {
                let n4 = shape_functions_quad4(gp[0], gp[1]);
                // Accumulate into the 8x8 element matrix at face node positions
                for i in 0..4 {
                    for j in 0..4 {
                        let val_h = n4[i] * h * n4[j] * area / 4.0;
                        let val_r = n4[i] * emissivity * sbc * n4[j] * area / 4.0;
                        el_h[face[i]][face[j]] += val_h;
                        el_r[face[i]][face[j]] += val_r;
                    }
                }
            }
        }

        if !has_exposed { continue; }

        // Store as COO triples (same indexing scheme as conduction)
        for i in 0..8 {
            for j in 0..8 {
                if el_h[i][j] != 0.0 || el_r[i][j] != 0.0 {
                    h_rows.push(nds[i]);
                    h_cols.push(nds[j]);
                    h_vals.push(el_h[i][j]);
                    r_rows.push(nds[i]);
                    r_cols.push(nds[j]);
                    r_vals.push(el_r[i][j]);
                }
            }
        }
    }

    (
        SparseTriples { rows: h_rows, cols: h_cols, vals: h_vals, shape: (n_nodes, n_nodes) },
        SparseTriples { rows: r_rows, cols: r_cols, vals: r_vals, shape: (n_nodes, n_nodes) },
    )
}
