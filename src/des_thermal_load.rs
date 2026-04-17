//! Element thermal load vector for the residual-stress mechanical step.
//!
//! Per element, per integration point:
//!   ε_th_local  = α · ΔT             (zero when avg-T ≥ Tg, see des_material)
//!   σ_th_local  = C_local · ε_th_local
//!   σ_th_global = T_sigma · σ_th_local
//!   F_th_e     += B_u^T · σ_th_global · dV
//!
//! Rotating σ rather than ε avoids the engineering-vs-tensor shear ambiguity
//! that otherwise plagues Voigt strain rotations. Result is a dense 3N vector
//! (node-major, matching `des_stiffness`).

use ndarray::{Array1, Array2};

use crate::des_material::{bond_stress, build_local_frame, stiffness, thermal_strain_local};
use crate::quadrature::{shape_derivatives, jacobian_and_b, GAUSS_PTS_3D};
use crate::types::MechParams;

/// Multiply a 6x6 by a 6-vector.
#[inline]
fn mat6_vec(m: &[[f64; 6]; 6], v: &[f64; 6]) -> [f64; 6] {
    let mut out = [0.0f64; 6];
    for i in 0..6 {
        let mut s = 0.0;
        for k in 0..6 {
            s += m[i][k] * v[k];
        }
        out[i] = s;
    }
    out
}

/// Integrate the 24-vector thermal load for one hex8 element.
///
/// `t_old` / `t_new` are the 8 IP temperatures before/after the thermal step,
/// in the same Gauss-point order as `GAUSS_PTS_3D`.
pub fn element_thermal_load(
    coords: &[[f64; 3]; 8],
    c_local: &[[f64; 6]; 6],
    r: &[[f64; 3]; 3],
    params: &MechParams,
    t_old: &[f64; 8],
    t_new: &[f64; 8],
) -> [f64; 24] {
    let t_sigma = bond_stress(r);
    let mut f_e = [0.0f64; 24];

    for (ip, gp) in GAUSS_PTS_3D.iter().enumerate() {
        let dt = t_new[ip] - t_old[ip];
        let t_avg = 0.5 * (t_new[ip] + t_old[ip]);
        let eps_th = thermal_strain_local(params, t_avg, dt);
        if eps_th.iter().all(|v| *v == 0.0) {
            continue;
        }
        let sigma_local = mat6_vec(c_local, &eps_th);
        let sigma_global = mat6_vec(&t_sigma, &sigma_local);

        let dn = shape_derivatives(gp[0], gp[1], gp[2]);
        let (dv, b) = jacobian_and_b(&dn, coords);

        // f_e += B_u^T · sigma_global · dV.  Unrolled per node, exploiting the
        // sparsity of B_u so we don't construct the full 6x24 matrix.
        for j in 0..8 {
            let bx = b[0][j];
            let by = b[1][j];
            let bz = b[2][j];
            let c = 3 * j;
            f_e[c    ] += dv * (bx * sigma_global[0] + bz * sigma_global[4] + by * sigma_global[5]);
            f_e[c + 1] += dv * (by * sigma_global[1] + bz * sigma_global[3] + bx * sigma_global[5]);
            f_e[c + 2] += dv * (bz * sigma_global[2] + by * sigma_global[3] + bx * sigma_global[4]);
        }
    }
    f_e
}

/// Assemble the global thermal load vector (length 3N, node-major DOFs).
pub fn assemble_thermal_load(
    nodes: &Array2<f64>,
    elements: &Array2<usize>,
    orientations: &Array2<f64>,
    params: &MechParams,
    t_ip_old: &Array2<f64>,
    t_ip_new: &Array2<f64>,
) -> Array1<f64> {
    let n_els = elements.nrows();
    let n_nodes = nodes.nrows();
    let mut f = Array1::<f64>::zeros(3 * n_nodes);
    let c_local = stiffness(params);

    for k in 0..n_els {
        let mut nds = [0usize; 8];
        let mut coords = [[0.0f64; 3]; 8];
        for j in 0..8 {
            nds[j] = elements[[k, j]];
            coords[j] = [nodes[[nds[j], 0]], nodes[[nds[j], 1]], nodes[[nds[j], 2]]];
        }
        let orient = [orientations[[k, 0]], orientations[[k, 1]], orientations[[k, 2]]];
        let r = build_local_frame(orient);

        let mut t_old = [0.0f64; 8];
        let mut t_new = [0.0f64; 8];
        for ip in 0..8 {
            t_old[ip] = t_ip_old[[k, ip]];
            t_new[ip] = t_ip_new[[k, ip]];
        }

        let f_e = element_thermal_load(&coords, &c_local, &r, params, &t_old, &t_new);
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
    use ndarray::array;

    fn unit_cube() -> ([[f64; 3]; 8], Array2<f64>, Array2<usize>) {
        let coords = [
            [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 1.0], [0.0, 1.0, 1.0],
        ];
        let nodes = array![
            [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 1.0], [0.0, 1.0, 1.0],
        ];
        let elements = array![[0usize, 1, 2, 3, 4, 5, 6, 7]];
        (coords, nodes, elements)
    }

    #[test]
    fn zero_dt_gives_zero_load() {
        let (coords, _, _) = unit_cube();
        let p = MechParams::default();
        let c = stiffness(&p);
        let r = build_local_frame([1.0, 0.0, 0.0]);
        let t = [300.0; 8];
        let f = element_thermal_load(&coords, &c, &r, &p, &t, &t);
        for v in f.iter() { assert_eq!(*v, 0.0); }
    }

    #[test]
    fn above_tg_gives_zero_load() {
        let (coords, _, _) = unit_cube();
        let p = MechParams::default();
        let c = stiffness(&p);
        let r = build_local_frame([1.0, 0.0, 0.0]);
        let t_old = [p.t_glass + 50.0; 8];
        let t_new = [p.t_glass + 40.0; 8]; // cooling, but still above Tg
        let f = element_thermal_load(&coords, &c, &r, &p, &t_old, &t_new);
        for v in f.iter() { assert_eq!(*v, 0.0); }
    }

    #[test]
    fn thermal_load_self_equilibrates() {
        // Element with no kinematic constraints: F_th must produce zero net
        // force in every global direction (translation reactions vanish).
        let (coords, _, _) = unit_cube();
        let p = MechParams::default();
        let c = stiffness(&p);
        let r = build_local_frame([0.6, 0.8, 0.0]); // arbitrary in-plane bead
        let t_old = [350.0; 8];
        let t_new = [300.0; 8]; // 50 K cool-down
        let f = element_thermal_load(&coords, &c, &r, &p, &t_old, &t_new);
        let fmax = f.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        for d in 0..3 {
            let s: f64 = (0..8).map(|j| f[3 * j + d]).sum();
            assert!(s.abs() < 1e-9 * fmax.max(1.0),
                    "net force in dir {} = {} (fmax={})", d, s, fmax);
        }
    }

    #[test]
    fn cooling_pulls_corner_toward_centroid() {
        // Cooling (ΔT<0): the elastic body would contract, so the equivalent
        // nodal force at corner (0,0,0) points toward the cube centroid —
        // strictly positive in x, y, z. Bead along x so axes 1=x, 2=y, 3=z.
        let (coords, _, _) = unit_cube();
        let p = MechParams::default();
        let c = stiffness(&p);
        let r = build_local_frame([1.0, 0.0, 0.0]);
        let t_old = [350.0; 8];
        let t_new = [300.0; 8];
        let f = element_thermal_load(&coords, &c, &r, &p, &t_old, &t_new);
        assert!(f[0] > 0.0, "F_x at node 0 = {}", f[0]);
        assert!(f[1] > 0.0, "F_y at node 0 = {}", f[1]);
        assert!(f[2] > 0.0, "F_z at node 0 = {}", f[2]);
        // And the diagonally opposite corner (1,1,1) is node 6 → DOFs 18..21.
        assert!(f[18] < 0.0, "F_x at node 6 = {}", f[18]);
        assert!(f[19] < 0.0, "F_y at node 6 = {}", f[19]);
        assert!(f[20] < 0.0, "F_z at node 6 = {}", f[20]);
    }

    #[test]
    fn assembly_shape_matches_dof_count() {
        let (_, nodes, elements) = unit_cube();
        let orient = array![[1.0, 0.0, 0.0]];
        let p = MechParams::default();
        let t_old = Array2::from_elem((1, 8), 350.0);
        let t_new = Array2::from_elem((1, 8), 300.0);
        let f = assemble_thermal_load(&nodes, &elements, &orient, &p, &t_old, &t_new);
        assert_eq!(f.len(), 24);
        // And for the single-element case, the assembled vector equals the
        // element vector (no scatter conflicts).
        let c = stiffness(&p);
        let r = build_local_frame([1.0, 0.0, 0.0]);
        let t_o = [350.0; 8];
        let t_n = [300.0; 8];
        let coords = [
            [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 1.0], [0.0, 1.0, 1.0],
        ];
        let fe = element_thermal_load(&coords, &c, &r, &p, &t_o, &t_n);
        for i in 0..24 {
            assert!((f[i] - fe[i]).abs() < 1e-12);
        }
    }
}
