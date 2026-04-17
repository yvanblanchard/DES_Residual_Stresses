//! Element residual-stress load vector for the residual-stress mechanical step.
//!
//! Per element, per integration point:
//!   F_e += B_u^T · σ_prev_global · dV
//!
//! σ_prev is stored at every IP in the GLOBAL frame (Voigt 6-vector). Storing
//! the rotated stress avoids per-IP Bond rotations in this hot loop and keeps
//! the convention consistent with `des_stiffness` (B_u operates on global
//! displacements) and `des_thermal_load` (which already rotates σ_th to global
//! before integrating).

use ndarray::{Array1, Array2, Array3};

use crate::quadrature::{shape_derivatives, jacobian_and_b, GAUSS_PTS_3D};

/// Integrate the 24-vector residual-stress load for one hex8 element.
///
/// `sigma_ip` holds the 8 IP stresses in the global Voigt frame, ordered to
/// match `GAUSS_PTS_3D`.
pub fn element_residual_load(
    coords: &[[f64; 3]; 8],
    sigma_ip: &[[f64; 6]; 8],
    prony_relax: Option<&[[f64; 6]; 8]>,
) -> [f64; 24] {
    let mut f_e = [0.0f64; 24];

    for (ip, gp) in GAUSS_PTS_3D.iter().enumerate() {
        let mut s_eff = sigma_ip[ip];
        if let Some(relax) = prony_relax {
            for i in 0..6 { s_eff[i] -= relax[ip][i]; }
        }
        let s = &s_eff;
        if s.iter().all(|v| *v == 0.0) {
            continue;
        }
        let dn = shape_derivatives(gp[0], gp[1], gp[2]);
        let (dv, b) = jacobian_and_b(&dn, coords);

        // f_e += B_u^T · σ · dV, unrolled per node using the B_u sparsity
        // pattern (same trick as `des_thermal_load`).
        for j in 0..8 {
            let bx = b[0][j];
            let by = b[1][j];
            let bz = b[2][j];
            let c = 3 * j;
            f_e[c    ] += dv * (bx * s[0] + bz * s[4] + by * s[5]);
            f_e[c + 1] += dv * (by * s[1] + bz * s[3] + bx * s[5]);
            f_e[c + 2] += dv * (bz * s[2] + by * s[3] + bx * s[4]);
        }
    }
    f_e
}

/// Assemble the global residual-stress load vector (length 3N, node-major DOFs).
///
/// `sigma_ip` is shape (n_els, 8, 6) — global-frame Voigt stress at each IP.
pub fn assemble_residual_load(
    nodes: &Array2<f64>,
    elements: &Array2<usize>,
    sigma_ip: &Array3<f64>,
    prony_relax: Option<&Array3<f64>>,
) -> Array1<f64> {
    let n_els = elements.nrows();
    let n_nodes = nodes.nrows();
    let mut f = Array1::<f64>::zeros(3 * n_nodes);

    for k in 0..n_els {
        let mut nds = [0usize; 8];
        let mut coords = [[0.0f64; 3]; 8];
        for j in 0..8 {
            nds[j] = elements[[k, j]];
            coords[j] = [nodes[[nds[j], 0]], nodes[[nds[j], 1]], nodes[[nds[j], 2]]];
        }
        let mut s_e = [[0.0f64; 6]; 8];
        for ip in 0..8 {
            for c in 0..6 {
                s_e[ip][c] = sigma_ip[[k, ip, c]];
            }
        }
        let relax_e = prony_relax.map(|pr| {
            let mut r_e = [[0.0f64; 6]; 8];
            for ip in 0..8 { for c in 0..6 { r_e[ip][c] = pr[[k, ip, c]]; } }
            r_e
        });
        let f_e = element_residual_load(&coords, &s_e, relax_e.as_ref());
        for i in 0..24 {
            let g = 3 * nds[i / 3] + (i % 3);
            f[g] += f_e[i];
        }
    }
    f
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{array, Array3};

    fn unit_cube_coords() -> [[f64; 3]; 8] {
        [
            [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 1.0], [0.0, 1.0, 1.0],
        ]
    }

    #[test]
    fn zero_sigma_gives_zero_load() {
        let coords = unit_cube_coords();
        let s = [[0.0f64; 6]; 8];
        let f = element_residual_load(&coords, &s, None);
        for v in f.iter() { assert_eq!(*v, 0.0); }
    }

    #[test]
    fn residual_load_self_equilibrates() {
        // For a uniform stress field on an unconstrained element, the
        // equivalent nodal force vector must produce zero net translation
        // reaction in each global direction (rigid-translation kernel of B).
        let coords = unit_cube_coords();
        let s_ip: [[f64; 6]; 8] = [[3.0e6, -1.5e6, 2.0e6, 0.7e6, -0.4e6, 0.9e6]; 8];
        let f = element_residual_load(&coords, &s_ip, None);
        let fmax = f.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        for d in 0..3 {
            let s: f64 = (0..8).map(|j| f[3 * j + d]).sum();
            assert!(s.abs() < 1e-9 * fmax.max(1.0),
                    "net force in dir {} = {} (fmax={})", d, s, fmax);
        }
    }

    #[test]
    fn tensile_sigma_pulls_corners_inward() {
        // Uniform σ_xx > 0 (tension) — internal-force convention F = ∫ B^T σ
        // pulls each corner toward the cube centroid: at node 0=(0,0,0) the
        // x-component is negative; at the opposite corner node 6=(1,1,1) it
        // is positive. y and z components vanish because only σ_xx is set.
        let coords = unit_cube_coords();
        let mut s_ip = [[0.0f64; 6]; 8];
        for ip in 0..8 { s_ip[ip][0] = 1.0e6; }
        let f = element_residual_load(&coords, &s_ip, None);
        assert!(f[0] < 0.0, "F_x at node 0 = {}", f[0]);
        assert!(f[18] > 0.0, "F_x at node 6 = {}", f[18]);
        // y/z components vanish for pure σ_xx (sums to zero per row, and by
        // symmetry each individual nodal y/z force is zero).
        for j in 0..8 {
            assert!(f[3 * j + 1].abs() < 1e-9 * 1.0e6, "F_y[{}] = {}", j, f[3 * j + 1]);
            assert!(f[3 * j + 2].abs() < 1e-9 * 1.0e6, "F_z[{}] = {}", j, f[3 * j + 2]);
        }
    }

    #[test]
    fn assembly_shape_matches_dof_count() {
        let nodes = array![
            [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 1.0], [0.0, 1.0, 1.0],
        ];
        let elements = array![[0usize, 1, 2, 3, 4, 5, 6, 7]];
        let mut sigma = Array3::<f64>::zeros((1, 8, 6));
        for ip in 0..8 { sigma[[0, ip, 0]] = 1.0e6; }
        let f = assemble_residual_load(&nodes, &elements, &sigma, None);
        assert_eq!(f.len(), 24);

        // Single-element case: assembled vector equals element vector.
        let coords = unit_cube_coords();
        let mut s_ip = [[0.0f64; 6]; 8];
        for ip in 0..8 { s_ip[ip][0] = 1.0e6; }
        let fe = element_residual_load(&coords, &s_ip, None);
        for i in 0..24 {
            assert!((f[i] - fe[i]).abs() < 1e-9, "f[{}] = {} vs {}", i, f[i], fe[i]);
        }
    }

    #[test]
    fn matches_thermal_load_when_sigma_equals_thermal_sigma() {
        use crate::des_material::{bond_stress, build_local_frame, stiffness, thermal_strain_local};
        use crate::des_thermal_load::element_thermal_load;
        use crate::types::MechParams;

        let coords = unit_cube_coords();
        let p = MechParams::default();
        let ps = p.eval_at(325.0);
        let c_local = stiffness(&ps);
        let r = build_local_frame([0.6, 0.8, 0.0]);
        let t_sigma = bond_stress(&r);
        let t_old = [350.0; 8];
        let t_new = [300.0; 8];

        let mut s_ip = [[0.0f64; 6]; 8];
        for ip in 0..8 {
            let dt = t_new[ip] - t_old[ip];
            let t_avg = 0.5 * (t_new[ip] + t_old[ip]);
            let eps = thermal_strain_local(&ps, t_avg, dt, None);
            let mut sigma_local = [0.0f64; 6];
            for i in 0..6 {
                let mut s = 0.0;
                for k in 0..6 { s += c_local[i][k] * eps[k]; }
                sigma_local[i] = s;
            }
            for i in 0..6 {
                let mut s = 0.0;
                for k in 0..6 { s += t_sigma[i][k] * sigma_local[k]; }
                s_ip[ip][i] = s;
            }
        }

        let f_res = element_residual_load(&coords, &s_ip, None);
        let f_th = element_thermal_load(&coords, &p, &r, &t_old, &t_new, None, None);
        let fmax = f_th.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        for i in 0..24 {
            assert!((f_res[i] - f_th[i]).abs() < 1e-9 * fmax.max(1.0),
                    "i={}: res={}, th={}", i, f_res[i], f_th[i]);
        }
    }
}
