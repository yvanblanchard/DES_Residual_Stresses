//! Post-solve stress recovery and accumulation.
//!
//! Given the nodal displacement increment `u` from K·u = F_th + F_σ_prev, we
//! evaluate Δε = B_u·u_e at every IP and update the stored IP stress as
//!     σ_new = σ_prev + C_global·Δε − T_σ·C_local·ε_th
//! which is algebraically equivalent to σ_new = σ_prev + C_global·(Δε − Δε_th)
//! since C_global = T_σ · C_local · T_σ^T and T_σ^T · T_ε = I (using the Bond
//! stress and engineering-strain rotation matrices). Working in stress space
//! avoids ever rotating an engineering-shear strain vector, which is what the
//! thermal-load module already does.
//!
//! σ is stored in the global Voigt frame, matching `des_thermal_load` and
//! `des_residual_load`.

use ndarray::{Array1, Array2, Array3};

use crate::des_material::{bond_stress, build_local_frame, rotate_stiffness, stiffness, thermal_strain_local};
use crate::quadrature::{shape_derivatives, jacobian_and_b, GAUSS_PTS_3D};
use crate::types::MechParams;

#[inline]
fn mat6_vec(m: &[[f64; 6]; 6], v: &[f64; 6]) -> [f64; 6] {
    let mut out = [0.0f64; 6];
    for i in 0..6 {
        let mut s = 0.0;
        for k in 0..6 { s += m[i][k] * v[k]; }
        out[i] = s;
    }
    out
}

/// Δε = B_u · u_e at one IP, in the global Voigt frame with engineering shears.
#[inline]
fn strain_increment(b: &[[f64; 8]; 3], u_e: &[f64; 24]) -> [f64; 6] {
    let mut e = [0.0f64; 6];
    for j in 0..8 {
        let bx = b[0][j];
        let by = b[1][j];
        let bz = b[2][j];
        let ux = u_e[3 * j];
        let uy = u_e[3 * j + 1];
        let uz = u_e[3 * j + 2];
        e[0] += bx * ux;
        e[1] += by * uy;
        e[2] += bz * uz;
        e[3] += bz * uy + by * uz;
        e[4] += bz * ux + bx * uz;
        e[5] += by * ux + bx * uy;
    }
    e
}

/// Update one element's 8 IP stresses given the element nodal displacement
/// increment, the temperatures bracketing the step, and the previous stress.
pub fn element_update_stresses(
    coords: &[[f64; 3]; 8],
    c_local: &[[f64; 6]; 6],
    r: &[[f64; 3]; 3],
    params: &MechParams,
    u_e: &[f64; 24],
    t_old: &[f64; 8],
    t_new: &[f64; 8],
    sigma_prev: &[[f64; 6]; 8],
) -> [[f64; 6]; 8] {
    let c_global = rotate_stiffness(c_local, r);
    let t_sigma = bond_stress(r);
    let mut sigma_new = [[0.0f64; 6]; 8];

    for (ip, gp) in GAUSS_PTS_3D.iter().enumerate() {
        let dn = shape_derivatives(gp[0], gp[1], gp[2]);
        let (_dv, b) = jacobian_and_b(&dn, coords);
        let de = strain_increment(&b, u_e);
        let dsigma_total = mat6_vec(&c_global, &de);

        let dt = t_new[ip] - t_old[ip];
        let t_avg = 0.5 * (t_new[ip] + t_old[ip]);
        let eps_th = thermal_strain_local(params, t_avg, dt);
        let sigma_th_local = mat6_vec(c_local, &eps_th);
        let sigma_th_global = mat6_vec(&t_sigma, &sigma_th_local);

        for i in 0..6 {
            sigma_new[ip][i] = sigma_prev[ip][i] + dsigma_total[i] - sigma_th_global[i];
        }
    }
    sigma_new
}

/// Update `sigma_ip` in place for every element of the mesh.
pub fn update_stresses(
    nodes: &Array2<f64>,
    elements: &Array2<usize>,
    orientations: &Array2<f64>,
    params: &MechParams,
    u: &Array1<f64>,
    t_ip_old: &Array2<f64>,
    t_ip_new: &Array2<f64>,
    sigma_ip: &mut Array3<f64>,
) {
    let n_els = elements.nrows();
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

        let mut u_e = [0.0f64; 24];
        for j in 0..8 {
            u_e[3 * j    ] = u[3 * nds[j]    ];
            u_e[3 * j + 1] = u[3 * nds[j] + 1];
            u_e[3 * j + 2] = u[3 * nds[j] + 2];
        }

        let mut t_old = [0.0f64; 8];
        let mut t_new = [0.0f64; 8];
        let mut sigma_prev = [[0.0f64; 6]; 8];
        for ip in 0..8 {
            t_old[ip] = t_ip_old[[k, ip]];
            t_new[ip] = t_ip_new[[k, ip]];
            for c in 0..6 {
                sigma_prev[ip][c] = sigma_ip[[k, ip, c]];
            }
        }

        let sigma_new = element_update_stresses(
            &coords, &c_local, &r, params, &u_e, &t_old, &t_new, &sigma_prev,
        );
        for ip in 0..8 {
            for c in 0..6 {
                sigma_ip[[k, ip, c]] = sigma_new[ip][c];
            }
        }
    }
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
    fn no_displacement_no_thermal_preserves_sigma() {
        let coords = unit_cube_coords();
        let p = MechParams::default();
        let c = stiffness(&p);
        let r = build_local_frame([1.0, 0.0, 0.0]);
        let u_e = [0.0f64; 24];
        let t = [300.0f64; 8];
        let mut sigma_prev = [[0.0f64; 6]; 8];
        for ip in 0..8 {
            for c in 0..6 { sigma_prev[ip][c] = (ip as f64 + 1.0) * 1e6 * (c as f64 - 2.5); }
        }
        let s_new = element_update_stresses(&coords, &c, &r, &p, &u_e, &t, &t, &sigma_prev);
        for ip in 0..8 {
            for c in 0..6 {
                assert!((s_new[ip][c] - sigma_prev[ip][c]).abs() < 1e-9,
                        "ip={} c={}: {} vs {}", ip, c, s_new[ip][c], sigma_prev[ip][c]);
            }
        }
    }

    #[test]
    fn cooling_with_clamped_displacement_builds_tensile_stress() {
        // u = 0 (fully clamped), cooling below Tg: the constraint locks in a
        // tensile stress state — Δσ = -T_σ·C_l·(α·ΔT) and ΔT<0, so the normal
        // stress components must be strictly positive.
        let coords = unit_cube_coords();
        let p = MechParams::default();
        let c = stiffness(&p);
        let r = build_local_frame([1.0, 0.0, 0.0]);
        let u_e = [0.0f64; 24];
        let t_old = [350.0f64; 8];
        let t_new = [300.0f64; 8];
        let sigma_prev = [[0.0f64; 6]; 8];
        let s_new = element_update_stresses(&coords, &c, &r, &p, &u_e, &t_old, &t_new, &sigma_prev);
        for ip in 0..8 {
            assert!(s_new[ip][0] > 0.0, "σ_xx[{}] = {}", ip, s_new[ip][0]);
            assert!(s_new[ip][1] > 0.0, "σ_yy[{}] = {}", ip, s_new[ip][1]);
            assert!(s_new[ip][2] > 0.0, "σ_zz[{}] = {}", ip, s_new[ip][2]);
            // Pure thermal contraction in a frame-aligned cube produces no
            // shear (axes coincide with global).
            for c in 3..6 {
                assert!(s_new[ip][c].abs() < 1e-6, "shear[{}][{}] = {}", ip, c, s_new[ip][c]);
            }
        }
    }

    #[test]
    fn free_thermal_contraction_produces_zero_stress_bead_along_x() {
        // Apply the displacement field that exactly realises the unconstrained
        // thermal contraction: u_x = α1·ΔT·X, u_y = α2·ΔT·Y, u_z = α3·ΔT·Z.
        // Then ε_total == ε_th and Δσ must be zero everywhere.
        let coords = unit_cube_coords();
        let p = MechParams::default();
        let c = stiffness(&p);
        let r = build_local_frame([1.0, 0.0, 0.0]); // bead along x: R = I
        let dt = -50.0f64;
        let mut u_e = [0.0f64; 24];
        for j in 0..8 {
            let (x, y, z) = (coords[j][0], coords[j][1], coords[j][2]);
            u_e[3 * j    ] = p.alpha[0] * dt * x;
            u_e[3 * j + 1] = p.alpha[1] * dt * y;
            u_e[3 * j + 2] = p.alpha[2] * dt * z;
        }
        let t_old = [350.0f64; 8];
        let t_new = [350.0 + dt; 8];
        let sigma_prev = [[0.0f64; 6]; 8];
        let s_new = element_update_stresses(&coords, &c, &r, &p, &u_e, &t_old, &t_new, &sigma_prev);
        for ip in 0..8 {
            for c in 0..6 {
                assert!(s_new[ip][c].abs() < 1.0,
                        "ip={} c={}: σ = {} (expected ≈ 0)", ip, c, s_new[ip][c]);
            }
        }
    }

    #[test]
    fn free_thermal_contraction_produces_zero_stress_bead_along_y() {
        // Bead along y rotates local axis 1 onto global y, axis 2 onto global
        // -x, so the global-frame thermal strain is diag(α2, α1, α3)·ΔT.
        // The realising free displacement is u_x = α2·ΔT·X, u_y = α1·ΔT·Y,
        // u_z = α3·ΔT·Z, and again Δσ must vanish.
        let coords = unit_cube_coords();
        let p = MechParams::default();
        let c = stiffness(&p);
        let r = build_local_frame([0.0, 1.0, 0.0]);
        let dt = -50.0f64;
        let mut u_e = [0.0f64; 24];
        for j in 0..8 {
            let (x, y, z) = (coords[j][0], coords[j][1], coords[j][2]);
            u_e[3 * j    ] = p.alpha[1] * dt * x;
            u_e[3 * j + 1] = p.alpha[0] * dt * y;
            u_e[3 * j + 2] = p.alpha[2] * dt * z;
        }
        let t_old = [350.0f64; 8];
        let t_new = [350.0 + dt; 8];
        let sigma_prev = [[0.0f64; 6]; 8];
        let s_new = element_update_stresses(&coords, &c, &r, &p, &u_e, &t_old, &t_new, &sigma_prev);
        for ip in 0..8 {
            for c in 0..6 {
                assert!(s_new[ip][c].abs() < 1.0,
                        "ip={} c={}: σ = {} (expected ≈ 0)", ip, c, s_new[ip][c]);
            }
        }
    }

    #[test]
    fn assembly_updates_in_place_for_single_element() {
        let nodes = array![
            [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 1.0], [0.0, 1.0, 1.0],
        ];
        let elements = array![[0usize, 1, 2, 3, 4, 5, 6, 7]];
        let orient = array![[1.0, 0.0, 0.0]];
        let p = MechParams::default();
        let u = Array1::<f64>::zeros(24);
        let t_old = Array2::from_elem((1, 8), 350.0);
        let t_new = Array2::from_elem((1, 8), 300.0);
        let mut sigma = Array3::<f64>::zeros((1, 8, 6));
        update_stresses(&nodes, &elements, &orient, &p, &u, &t_old, &t_new, &mut sigma);

        // Reference path through the element function.
        let coords = unit_cube_coords();
        let c = stiffness(&p);
        let r = build_local_frame([1.0, 0.0, 0.0]);
        let u_e = [0.0f64; 24];
        let t_o = [350.0; 8];
        let t_n = [300.0; 8];
        let s_prev = [[0.0f64; 6]; 8];
        let s_ref = element_update_stresses(&coords, &c, &r, &p, &u_e, &t_o, &t_n, &s_prev);
        for ip in 0..8 {
            for c in 0..6 {
                assert!((sigma[[0, ip, c]] - s_ref[ip][c]).abs() < 1e-9,
                        "ip={} c={}: {} vs {}", ip, c, sigma[[0, ip, c]], s_ref[ip][c]);
            }
        }
    }
}
