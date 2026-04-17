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
use crate::des_viscoelastic::{prony_factors, algorithmic_stiffness, update_hereditary};
use crate::quadrature::{shape_derivatives, jacobian_and_b, GAUSS_PTS_3D};
use crate::types::{MechParams, CrystParams, PronyParams};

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
/// Material properties are evaluated at the average IP temperature.
pub fn element_update_stresses(
    coords: &[[f64; 3]; 8],
    params: &MechParams,
    r: &[[f64; 3]; 3],
    u_e: &[f64; 24],
    t_old: &[f64; 8],
    t_new: &[f64; 8],
    sigma_prev: &[[f64; 6]; 8],
    cryst: Option<(&CrystParams, &[f64; 8], &[f64; 8])>,
    prony: Option<(&PronyParams, f64, &[Vec<[f64; 6]>; 8])>,
) -> (
    [[f64; 6]; 8],
    Option<[Vec<[f64; 6]>; 8]>,
) {
    let t_sigma = bond_stress(r);
    let t_sigma_t = bond_stress_transpose(&t_sigma);
    let mut sigma_new = [[0.0f64; 6]; 8];
    let mut h_ip_new: Option<[Vec<[f64; 6]>; 8]> = prony.as_ref().map(|(pp, _, _)| {
        std::array::from_fn(|_| vec![[0.0f64; 6]; pp.branches.len()])
    });

    for (ip, gp) in GAUSS_PTS_3D.iter().enumerate() {
        let t_avg = 0.5 * (t_new[ip] + t_old[ip]);
        let scalar = params.eval_at(t_avg);
        let c0_local = stiffness(&scalar);

        let cryst_ip = cryst.map(|(cp, xc_old, xc_new)| (cp, xc_old[ip], xc_new[ip]));

        let (c_local, factors) = if let Some((pp, dt_real, _)) = prony {
            let f = prony_factors(dt_real, t_avg, pp);
            let c_alg = algorithmic_stiffness(&c0_local, pp, &f);
            (c_alg, Some(f))
        } else {
            (c0_local, None)
        };

        let c_global = rotate_stiffness(&c_local, r);

        let dn = shape_derivatives(gp[0], gp[1], gp[2]);
        let (_dv, b) = jacobian_and_b(&dn, coords);
        let de = strain_increment(&b, u_e);
        let dsigma_total = mat6_vec(&c_global, &de);

        let dt = t_new[ip] - t_old[ip];
        let eps_th = thermal_strain_local(&scalar, t_avg, dt, cryst_ip);
        let sigma_th_local = mat6_vec(&c_local, &eps_th);
        let sigma_th_global = mat6_vec(&t_sigma, &sigma_th_local);

        let mut relax_global = [0.0f64; 6];
        if let (Some((pp, _dt_real, h_old)), Some(ref facs)) = (prony, &factors) {
            let de_global_mech = {
                let mut v = [0.0f64; 6];
                for i in 0..6 { v[i] = de[i]; }
                // subtract free strain in global: eps_th rotated to global
                // We need de_mech in LOCAL frame for hereditary update
                v
            };
            // Rotate de to local: de_local = T_sigma^T * de_global
            let de_local = mat6_vec(&t_sigma_t, &de_global_mech);
            let eps_th_local = eps_th;
            let mut de_mech_local = [0.0f64; 6];
            for i in 0..6 { de_mech_local[i] = de_local[i] - eps_th_local[i]; }

            let (h_new, sigma_relax_local) = update_hereditary(
                &h_old[ip], &de_mech_local, &c0_local, pp, facs,
            );
            // Rotate relaxation stress to global
            relax_global = mat6_vec(&t_sigma, &sigma_relax_local);
            if let Some(ref mut h_arr) = h_ip_new {
                h_arr[ip] = h_new;
            }
        }

        for i in 0..6 {
            sigma_new[ip][i] = sigma_prev[ip][i] + dsigma_total[i] - sigma_th_global[i] - relax_global[i];
        }
    }
    (sigma_new, h_ip_new)
}

fn bond_stress_transpose(t: &[[f64; 6]; 6]) -> [[f64; 6]; 6] {
    let mut tt = [[0.0f64; 6]; 6];
    for i in 0..6 {
        for j in 0..6 {
            tt[i][j] = t[j][i];
        }
    }
    tt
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
    cryst: Option<(&CrystParams, &Array2<f64>, &Array2<f64>)>,
    prony: Option<(&PronyParams, f64)>,
    h_ip: Option<&ndarray::Array4<f64>>,
) -> Option<ndarray::Array4<f64>> {
    let n_els = elements.nrows();
    let mut h_ip_out: Option<ndarray::Array4<f64>> = prony.map(|(pp, _)| {
        let nb = pp.branches.len();
        if let Some(h) = h_ip {
            h.clone()
        } else {
            ndarray::Array4::<f64>::zeros((n_els, 8, nb, 6))
        }
    });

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

        let cryst_el = cryst.map(|(cp, xc_old, xc_new)| {
            let mut xo = [0.0f64; 8];
            let mut xn = [0.0f64; 8];
            for ip in 0..8 { xo[ip] = xc_old[[k, ip]]; xn[ip] = xc_new[[k, ip]]; }
            (cp, xo, xn)
        });
        let cryst_arg = cryst_el.as_ref().map(|(cp, xo, xn)| (*cp, xo as &[f64; 8], xn as &[f64; 8]));

        let prony_el: Option<(&PronyParams, f64, [Vec<[f64; 6]>; 8])> = prony.map(|(pp, dt)| {
            let h_old_ip: [Vec<[f64; 6]>; 8] = std::array::from_fn(|ip| {
                if let Some(h) = h_ip {
                    let nb = pp.branches.len();
                    (0..nb).map(|bi| {
                        let mut v = [0.0f64; 6];
                        for c in 0..6 { v[c] = h[[k, ip, bi, c]]; }
                        v
                    }).collect()
                } else {
                    vec![[0.0f64; 6]; pp.branches.len()]
                }
            });
            (pp, dt, h_old_ip)
        });
        let prony_arg = prony_el.as_ref().map(|(pp, dt, h)| (*pp, *dt, h as &[Vec<[f64; 6]>; 8]));

        let (sigma_new, h_new) = element_update_stresses(
            &coords, params, &r, &u_e, &t_old, &t_new, &sigma_prev,
            cryst_arg, prony_arg,
        );
        for ip in 0..8 {
            for c in 0..6 {
                sigma_ip[[k, ip, c]] = sigma_new[ip][c];
            }
        }
        if let (Some(ref mut h_out), Some(ref h_new_ip)) = (&mut h_ip_out, &h_new) {
            for ip in 0..8 {
                for (bi, branch_h) in h_new_ip[ip].iter().enumerate() {
                    for c in 0..6 {
                        h_out[[k, ip, bi, c]] = branch_h[c];
                    }
                }
            }
        }
    }
    h_ip_out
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
        let r = build_local_frame([1.0, 0.0, 0.0]);
        let u_e = [0.0f64; 24];
        let t = [300.0f64; 8];
        let mut sigma_prev = [[0.0f64; 6]; 8];
        for ip in 0..8 {
            for c in 0..6 { sigma_prev[ip][c] = (ip as f64 + 1.0) * 1e6 * (c as f64 - 2.5); }
        }
        let (s_new, _) = element_update_stresses(&coords, &p, &r, &u_e, &t, &t, &sigma_prev, None, None);
        for ip in 0..8 {
            for c in 0..6 {
                assert!((s_new[ip][c] - sigma_prev[ip][c]).abs() < 1e-9,
                        "ip={} c={}: {} vs {}", ip, c, s_new[ip][c], sigma_prev[ip][c]);
            }
        }
    }

    #[test]
    fn cooling_with_clamped_displacement_builds_tensile_stress() {
        let coords = unit_cube_coords();
        let p = MechParams::default();
        let r = build_local_frame([1.0, 0.0, 0.0]);
        let u_e = [0.0f64; 24];
        let t_old = [350.0f64; 8];
        let t_new = [300.0f64; 8];
        let sigma_prev = [[0.0f64; 6]; 8];
        let (s_new, _) = element_update_stresses(&coords, &p, &r, &u_e, &t_old, &t_new, &sigma_prev, None, None);
        for ip in 0..8 {
            assert!(s_new[ip][0] > 0.0, "σ_xx[{}] = {}", ip, s_new[ip][0]);
            assert!(s_new[ip][1] > 0.0, "σ_yy[{}] = {}", ip, s_new[ip][1]);
            assert!(s_new[ip][2] > 0.0, "σ_zz[{}] = {}", ip, s_new[ip][2]);
            for c in 3..6 {
                assert!(s_new[ip][c].abs() < 1e-6, "shear[{}][{}] = {}", ip, c, s_new[ip][c]);
            }
        }
    }

    #[test]
    fn free_thermal_contraction_produces_zero_stress_bead_along_x() {
        let coords = unit_cube_coords();
        let p = MechParams::default();
        let ps = p.eval_at(325.0);
        let r = build_local_frame([1.0, 0.0, 0.0]);
        let dt = -50.0f64;
        let mut u_e = [0.0f64; 24];
        for j in 0..8 {
            let (x, y, z) = (coords[j][0], coords[j][1], coords[j][2]);
            u_e[3 * j    ] = ps.alpha[0] * dt * x;
            u_e[3 * j + 1] = ps.alpha[1] * dt * y;
            u_e[3 * j + 2] = ps.alpha[2] * dt * z;
        }
        let t_old = [350.0f64; 8];
        let t_new = [350.0 + dt; 8];
        let sigma_prev = [[0.0f64; 6]; 8];
        let (s_new, _) = element_update_stresses(&coords, &p, &r, &u_e, &t_old, &t_new, &sigma_prev, None, None);
        for ip in 0..8 {
            for c in 0..6 {
                assert!(s_new[ip][c].abs() < 1.0,
                        "ip={} c={}: σ = {} (expected ≈ 0)", ip, c, s_new[ip][c]);
            }
        }
    }

    #[test]
    fn free_thermal_contraction_produces_zero_stress_bead_along_y() {
        let coords = unit_cube_coords();
        let p = MechParams::default();
        let ps = p.eval_at(325.0);
        let r = build_local_frame([0.0, 1.0, 0.0]);
        let dt = -50.0f64;
        let mut u_e = [0.0f64; 24];
        for j in 0..8 {
            let (x, y, z) = (coords[j][0], coords[j][1], coords[j][2]);
            u_e[3 * j    ] = ps.alpha[1] * dt * x;
            u_e[3 * j + 1] = ps.alpha[0] * dt * y;
            u_e[3 * j + 2] = ps.alpha[2] * dt * z;
        }
        let t_old = [350.0f64; 8];
        let t_new = [350.0 + dt; 8];
        let sigma_prev = [[0.0f64; 6]; 8];
        let (s_new, _) = element_update_stresses(&coords, &p, &r, &u_e, &t_old, &t_new, &sigma_prev, None, None);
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
        update_stresses(&nodes, &elements, &orient, &p, &u, &t_old, &t_new, &mut sigma, None, None, None);

        let coords = unit_cube_coords();
        let r = build_local_frame([1.0, 0.0, 0.0]);
        let u_e = [0.0f64; 24];
        let t_o = [350.0; 8];
        let t_n = [300.0; 8];
        let s_prev = [[0.0f64; 6]; 8];
        let (s_ref, _) = element_update_stresses(&coords, &p, &r, &u_e, &t_o, &t_n, &s_prev, None, None);
        for ip in 0..8 {
            for c in 0..6 {
                assert!((sigma[[0, ip, c]] - s_ref[ip][c]).abs() < 1e-9,
                        "ip={} c={}: {} vs {}", ip, c, sigma[[0, ip, c]], s_ref[ip][c]);
            }
        }
    }
}
