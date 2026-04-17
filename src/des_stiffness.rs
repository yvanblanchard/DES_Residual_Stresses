//! Element displacement stiffness and COO assembly for residual-stress FEA.
//!
//! Builds K_e = ∫ B_u^T C_global B_u dV for hex8 elements (24x24, 3 DOF/node,
//! node-major ordering [ux, uy, uz, ...]). C_global is the orthotropic Voigt
//! stiffness rotated into the global frame via the element's bead orientation;
//! it is computed once per element and reused across all 8 integration points.

use ndarray::Array2;

use crate::des_material::{build_local_frame, rotate_stiffness, stiffness};
use crate::des_viscoelastic::{prony_factors, algorithmic_stiffness};
use crate::quadrature::{shape_derivatives, jacobian_and_b, GAUSS_PTS_3D};
use crate::types::{MechParams, PronyParams, SparseTriples};

/// Build the 6x24 strain-displacement matrix B_u from the 3x8 gradient B.
///
/// Voigt strain convention [e11, e22, e33, 2e23, 2e31, 2e12] matches the
/// Bond matrix in `des_material`. Columns 3j..3j+3 hold the three DOFs of
/// node j.
#[inline]
fn build_bu(b: &[[f64; 8]; 3]) -> [[f64; 24]; 6] {
    let mut bu = [[0.0f64; 24]; 6];
    for j in 0..8 {
        let bx = b[0][j];
        let by = b[1][j];
        let bz = b[2][j];
        let c = 3 * j;
        bu[0][c    ] = bx;
        bu[1][c + 1] = by;
        bu[2][c + 2] = bz;
        bu[3][c + 1] = bz;
        bu[3][c + 2] = by;
        bu[4][c    ] = bz;
        bu[4][c + 2] = bx;
        bu[5][c    ] = by;
        bu[5][c + 1] = bx;
    }
    bu
}

/// Integrate the 24x24 element stiffness for a single hex8.
///
/// `r` is the temperature-independent rotation (computed once per element).
/// `params` and `t_ip` allow per-IP temperature-dependent stiffness.
pub fn element_stiffness(
    coords: &[[f64; 3]; 8],
    params: &MechParams,
    r: &[[f64; 3]; 3],
    t_ip: &[f64; 8],
    prony: Option<(&PronyParams, f64)>,
) -> [[f64; 24]; 24] {
    let mut el_k = [[0.0f64; 24]; 24];
    for (ip, gp) in GAUSS_PTS_3D.iter().enumerate() {
        let scalar = params.eval_at(t_ip[ip]);
        let c0_local = stiffness(&scalar);
        let c_local = if let Some((pp, dt_real)) = prony {
            let factors = prony_factors(dt_real, t_ip[ip], pp);
            algorithmic_stiffness(&c0_local, pp, &factors)
        } else {
            c0_local
        };
        let c_global = rotate_stiffness(&c_local, r);

        let dn = shape_derivatives(gp[0], gp[1], gp[2]);
        let (dv, b) = jacobian_and_b(&dn, coords);
        let bu = build_bu(&b);

        // C * B_u  (6 x 24)
        let mut cbu = [[0.0f64; 24]; 6];
        for i in 0..6 {
            for j in 0..24 {
                let mut s = 0.0;
                for k in 0..6 {
                    s += c_global[i][k] * bu[k][j];
                }
                cbu[i][j] = s;
            }
        }
        // el_k += B_u^T * CBu * dV
        for i in 0..24 {
            for j in 0..24 {
                let mut s = 0.0;
                for k in 0..6 {
                    s += bu[k][i] * cbu[k][j];
                }
                el_k[i][j] += s * dv;
            }
        }
    }
    el_k
}

/// Assemble the global mechanical stiffness as COO triples.
///
/// `orientations` is (n_els, 3) bead unit vectors — each element's local frame
/// is built once via `build_local_frame`. `t_ip` is (n_els, 8) IP temperatures
/// for temperature-dependent material evaluation. DOFs are ordered node-major
/// (3*node + component), matching scipy / faer conventions.
pub fn generate_stiffness_matrices(
    nodes: &Array2<f64>,
    elements: &Array2<usize>,
    orientations: &Array2<f64>,
    params: &MechParams,
    t_ip: &Array2<f64>,
    prony: Option<(&PronyParams, f64)>,
) -> SparseTriples {
    let n_els = elements.nrows();
    let n_nodes = nodes.nrows();
    let ndof = 3 * n_nodes;
    let nnz = n_els * 576; // 24 x 24 per element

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
        let orient = [orientations[[k, 0]], orientations[[k, 1]], orientations[[k, 2]]];
        let r = build_local_frame(orient);

        let mut tip = [0.0f64; 8];
        for ip in 0..8 { tip[ip] = t_ip[[k, ip]]; }

        let el_k = element_stiffness(&coords, params, &r, &tip, prony);

        for i in 0..24 {
            let gi = 3 * nds[i / 3] + (i % 3);
            for j in 0..24 {
                let gj = 3 * nds[j / 3] + (j % 3);
                rows.push(gi);
                cols.push(gj);
                vals.push(el_k[i][j]);
            }
        }
    }

    SparseTriples { rows, cols, vals, shape: (ndof, ndof) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{array, Array2};

    // Unit cube in standard hex8 ordering.
    fn unit_cube() -> (Array2<f64>, Array2<usize>) {
        let nodes = array![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
            [0.0, 1.0, 1.0],
        ];
        let elements = array![[0usize, 1, 2, 3, 4, 5, 6, 7]];
        (nodes, elements)
    }

    fn build_element_k(orient: [f64; 3]) -> [[f64; 24]; 24] {
        let p = MechParams::default();
        let r = build_local_frame(orient);
        let coords = [
            [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 1.0], [0.0, 1.0, 1.0],
        ];
        let t_ip = [300.0f64; 8];
        element_stiffness(&coords, &p, &r, &t_ip, None)
    }

    #[test]
    fn element_stiffness_is_symmetric() {
        let k = build_element_k([1.0, 0.0, 0.0]);
        for i in 0..24 {
            for j in 0..24 {
                let scale = k[i][j].abs().max(k[j][i].abs()).max(1.0);
                assert!((k[i][j] - k[j][i]).abs() / scale < 1e-9,
                        "K not symmetric at ({},{}): {} vs {}", i, j, k[i][j], k[j][i]);
            }
        }
    }

    #[test]
    fn element_stiffness_has_positive_diagonal() {
        let k = build_element_k([1.0, 0.0, 0.0]);
        for i in 0..24 {
            assert!(k[i][i] > 0.0, "K[{},{}] = {} not positive", i, i, k[i][i]);
        }
    }

    #[test]
    fn rigid_translation_produces_zero_force() {
        // K * u = 0 for any uniform translation: for each component d, set all
        // nodes' d-th DOF to 1 and check every row of K*u is ~0.
        let k = build_element_k([1.0, 0.0, 0.0]);
        // Use a stiffness-based tolerance (entries are ~GPa).
        let kmax = k.iter().flat_map(|row| row.iter()).fold(0.0f64, |m, v| m.max(v.abs()));
        let tol = 1e-6 * kmax;
        for d in 0..3 {
            let mut u = [0.0f64; 24];
            for j in 0..8 {
                u[3 * j + d] = 1.0;
            }
            for i in 0..24 {
                let mut s = 0.0;
                for j in 0..24 {
                    s += k[i][j] * u[j];
                }
                assert!(s.abs() < tol,
                        "rigid translation d={}: row {} gives F={} (tol={})", d, i, s, tol);
            }
        }
    }

    #[test]
    fn orientation_rotates_stiffness() {
        // Bead along x probes E1 along global x; bead along y probes E2 along x.
        // E1 >> E2, so the "pull along x" response must drop when the bead
        // rotates. Check via u_j = x_j (uniform stretch along x) and read the
        // stored-energy surrogate u^T K u.
        let coords = [
            [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 1.0], [0.0, 1.0, 1.0],
        ];
        let mut u = [0.0f64; 24];
        for j in 0..8 {
            u[3 * j] = coords[j][0]; // u_x = x
        }
        let energy = |k: &[[f64; 24]; 24]| -> f64 {
            let mut e = 0.0;
            for i in 0..24 {
                for j in 0..24 {
                    e += u[i] * k[i][j] * u[j];
                }
            }
            e
        };
        let k_along_x = build_element_k([1.0, 0.0, 0.0]);
        let k_along_y = build_element_k([0.0, 1.0, 0.0]);
        let ex = energy(&k_along_x);
        let ey = energy(&k_along_y);
        assert!(ex > ey, "stretching along bead (E1) must be stiffer: {} vs {}", ex, ey);
    }

    #[test]
    fn assembly_produces_correct_shape_and_nnz() {
        let (nodes, elements) = unit_cube();
        let orient = array![[1.0, 0.0, 0.0]];
        let p = MechParams::default();
        let t_ip = Array2::from_elem((1, 8), 300.0);
        let t = generate_stiffness_matrices(&nodes, &elements, &orient, &p, &t_ip, None);
        assert_eq!(t.shape, (24, 24));
        assert_eq!(t.rows.len(), 576);
        assert_eq!(t.cols.len(), 576);
        assert_eq!(t.vals.len(), 576);
    }
}
