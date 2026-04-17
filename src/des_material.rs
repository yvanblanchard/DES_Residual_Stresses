//! Orthotropic linear-elastic material with bead-aligned local frame.
//!
//! Voigt convention used everywhere: stress = [s11, s22, s33, s23, s31, s12],
//! strain = [e11, e22, e33, 2e23, 2e31, 2e12] (engineering shears).
//! All quantities are in SI units (Pa, K, 1/K).

use crate::types::{MechParamsScalar, CrystParams};

/// 6x6 orthotropic compliance matrix in the local (material) frame.
///
/// Reciprocity nu_ji/E_j = nu_ij/E_i is enforced from the major Poisson
/// ratios stored in `MechParams::nu`.
pub fn compliance(p: &MechParamsScalar) -> [[f64; 6]; 6] {
    let [e1, e2, e3] = p.e;
    let [g12, g23, g31] = p.g;
    let [nu12, nu23, nu31] = p.nu;

    let mut s = [[0.0f64; 6]; 6];
    s[0][0] = 1.0 / e1;
    s[1][1] = 1.0 / e2;
    s[2][2] = 1.0 / e3;
    s[0][1] = -nu12 / e1;
    s[1][0] = s[0][1];
    s[1][2] = -nu23 / e2;
    s[2][1] = s[1][2];
    s[0][2] = -(nu31 * e1 / e3) / e1;
    s[2][0] = s[0][2];
    s[3][3] = 1.0 / g23;
    s[4][4] = 1.0 / g31;
    s[5][5] = 1.0 / g12;
    s
}

/// 6x6 orthotropic stiffness matrix in the local frame (inverse of compliance).
///
/// The 3x3 normal block and the diagonal 3x3 shear block are decoupled in the
/// orthotropic case, so we invert the normal block analytically.
pub fn stiffness(p: &MechParamsScalar) -> [[f64; 6]; 6] {
    let s = compliance(p);
    let s3 = [
        [s[0][0], s[0][1], s[0][2]],
        [s[1][0], s[1][1], s[1][2]],
        [s[2][0], s[2][1], s[2][2]],
    ];
    let c3 = invert3(&s3);
    let mut c = [[0.0f64; 6]; 6];
    for i in 0..3 {
        for j in 0..3 {
            c[i][j] = c3[i][j];
        }
    }
    c[3][3] = 1.0 / s[3][3];
    c[4][4] = 1.0 / s[4][4];
    c[5][5] = 1.0 / s[5][5];
    c
}

/// Build the local-frame rotation matrix R from a bead orientation vector.
///
/// Columns of R are the local basis vectors expressed in global coordinates,
/// so R maps local -> global. Local axis 3 is locked to the build direction
/// (global z) per the paper's convention; axis 1 is the bead direction
/// projected onto the print plane, and axis 2 = e3 x e1.
///
/// Falls back to e1 = global x when the bead has no in-plane component
/// (e.g. for a stationary or purely vertical "bead").
pub fn build_local_frame(orient: [f64; 3]) -> [[f64; 3]; 3] {
    let mag_xy = (orient[0] * orient[0] + orient[1] * orient[1]).sqrt();
    let e1 = if mag_xy > 1e-12 {
        [orient[0] / mag_xy, orient[1] / mag_xy, 0.0]
    } else {
        [1.0, 0.0, 0.0]
    };
    let e3 = [0.0, 0.0, 1.0];
    let e2 = [-e1[1], e1[0], 0.0];
    [
        [e1[0], e2[0], e3[0]],
        [e1[1], e2[1], e3[1]],
        [e1[2], e2[2], e3[2]],
    ]
}

/// 6x6 Bond stress-rotation matrix T_sigma such that
/// `sigma_global = T_sigma * sigma_local` for Voigt vectors.
pub fn bond_stress(r: &[[f64; 3]; 3]) -> [[f64; 6]; 6] {
    let r11 = r[0][0]; let r12 = r[0][1]; let r13 = r[0][2];
    let r21 = r[1][0]; let r22 = r[1][1]; let r23 = r[1][2];
    let r31 = r[2][0]; let r32 = r[2][1]; let r33 = r[2][2];
    [
        [r11*r11, r12*r12, r13*r13, 2.0*r12*r13, 2.0*r13*r11, 2.0*r11*r12],
        [r21*r21, r22*r22, r23*r23, 2.0*r22*r23, 2.0*r23*r21, 2.0*r21*r22],
        [r31*r31, r32*r32, r33*r33, 2.0*r32*r33, 2.0*r33*r31, 2.0*r31*r32],
        [r21*r31, r22*r32, r23*r33, r22*r33 + r23*r32, r21*r33 + r23*r31, r22*r31 + r21*r32],
        [r31*r11, r32*r12, r33*r13, r12*r33 + r13*r32, r13*r31 + r11*r33, r11*r32 + r12*r31],
        [r11*r21, r12*r22, r13*r23, r12*r23 + r13*r22, r13*r21 + r11*r23, r11*r22 + r12*r21],
    ]
}

/// Rotate a 6x6 stiffness matrix from local to global frame: C_g = T C_l T^T.
pub fn rotate_stiffness(c_local: &[[f64; 6]; 6], r: &[[f64; 3]; 3]) -> [[f64; 6]; 6] {
    let t = bond_stress(r);
    let mut tc = [[0.0f64; 6]; 6];
    for i in 0..6 {
        for j in 0..6 {
            let mut s = 0.0;
            for k in 0..6 {
                s += t[i][k] * c_local[k][j];
            }
            tc[i][j] = s;
        }
    }
    let mut c_global = [[0.0f64; 6]; 6];
    for i in 0..6 {
        for j in 0..6 {
            let mut s = 0.0;
            for k in 0..6 {
                s += tc[i][k] * t[j][k];
            }
            c_global[i][j] = s;
        }
    }
    c_global
}

/// Local-frame thermal strain increment for a temperature change `dt`,
/// evaluated at average temperature `t_avg`. Returns zeros at or above the
/// glass transition temperature, which is the paper's surrogate for the
/// short-term stress-relaxation regime above Tg.
pub fn thermal_strain_local(
    p: &MechParamsScalar, t_avg: f64, dt: f64,
    cryst: Option<(&CrystParams, f64, f64)>,
) -> [f64; 6] {
    let mut eps = if t_avg >= p.t_glass {
        [0.0; 6]
    } else {
        [p.alpha[0] * dt, p.alpha[1] * dt, p.alpha[2] * dt, 0.0, 0.0, 0.0]
    };
    if let Some((cp, x_old, x_new)) = cryst {
        let dx = x_new - x_old;
        eps[0] += cp.shrinkage[0] * dx;
        eps[1] += cp.shrinkage[1] * dx;
        eps[2] += cp.shrinkage[2] * dx;
    }
    eps
}

/// Rotate a Voigt strain vector with engineering shears from local to global.
fn invert3(m: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    let inv = 1.0 / det;
    [
        [
             (m[1][1] * m[2][2] - m[1][2] * m[2][1]) * inv,
            -(m[0][1] * m[2][2] - m[0][2] * m[2][1]) * inv,
             (m[0][1] * m[1][2] - m[0][2] * m[1][1]) * inv,
        ],
        [
            -(m[1][0] * m[2][2] - m[1][2] * m[2][0]) * inv,
             (m[0][0] * m[2][2] - m[0][2] * m[2][0]) * inv,
            -(m[0][0] * m[1][2] - m[0][2] * m[1][0]) * inv,
        ],
        [
             (m[1][0] * m[2][1] - m[1][1] * m[2][0]) * inv,
            -(m[0][0] * m[2][1] - m[0][1] * m[2][0]) * inv,
             (m[0][0] * m[1][1] - m[0][1] * m[1][0]) * inv,
        ],
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::MechParams;

    fn assert_close(a: f64, b: f64, rel: f64, ctx: &str) {
        let scale = a.abs().max(b.abs()).max(1.0);
        assert!((a - b).abs() / scale < rel, "{}: {} vs {}", ctx, a, b);
    }

    fn default_scalar() -> MechParamsScalar {
        MechParams::default().eval_at(300.0)
    }

    #[test]
    fn compliance_is_symmetric() {
        let p = default_scalar();
        let s = compliance(&p);
        for i in 0..6 {
            for j in 0..6 {
                assert_close(s[i][j], s[j][i], 1e-12, &format!("S[{}][{}]", i, j));
            }
        }
    }

    #[test]
    fn stiffness_is_inverse_of_compliance_normal_block() {
        let p = default_scalar();
        let s = compliance(&p);
        let c = stiffness(&p);
        for i in 0..3 {
            for j in 0..3 {
                let mut sum = 0.0;
                for k in 0..3 {
                    sum += c[i][k] * s[k][j];
                }
                let expected = if i == j { 1.0 } else { 0.0 };
                assert_close(sum, expected, 1e-9, &format!("(C*S)[{}][{}]", i, j));
            }
        }
        assert_close(c[3][3] * s[3][3], 1.0, 1e-12, "shear 23");
        assert_close(c[4][4] * s[4][4], 1.0, 1e-12, "shear 31");
        assert_close(c[5][5] * s[5][5], 1.0, 1e-12, "shear 12");
    }

    #[test]
    fn stiffness_is_symmetric() {
        let p = default_scalar();
        let c = stiffness(&p);
        for i in 0..6 {
            for j in 0..6 {
                assert_close(c[i][j], c[j][i], 1e-9, &format!("C[{}][{}]", i, j));
            }
        }
    }

    #[test]
    fn identity_rotation_preserves_stiffness() {
        let p = default_scalar();
        let c = stiffness(&p);
        let r_id = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let c_rot = rotate_stiffness(&c, &r_id);
        for i in 0..6 {
            for j in 0..6 {
                assert_close(c[i][j], c_rot[i][j], 1e-12, &format!("[{}][{}]", i, j));
            }
        }
    }

    #[test]
    fn bond_stress_for_identity_is_identity() {
        let r = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let t = bond_stress(&r);
        for i in 0..6 {
            for j in 0..6 {
                let expected = if i == j { 1.0 } else { 0.0 };
                assert_close(t[i][j], expected, 1e-12, &format!("T[{}][{}]", i, j));
            }
        }
    }

    #[test]
    fn rotation_90_about_z_swaps_axes_1_and_2() {
        let p = MechParamsScalar {
            e: [4900.0e6, 2500.0e6, 1500.0e6],
            nu: [0.18, 0.36, 0.20],
            g: [900.0e6, 700.0e6, 500.0e6],
            alpha: [25.0e-6, 40.0e-6, 80.0e-6],
            t_glass: 373.0,
        };
        let c = stiffness(&p);
        // Bead along global +y => local axis 1 maps to global y.
        let r = build_local_frame([0.0, 1.0, 0.0]);
        let c_rot = rotate_stiffness(&c, &r);

        assert_close(c_rot[0][0], c[1][1], 1e-9, "C[0][0] <- C[1][1]");
        assert_close(c_rot[1][1], c[0][0], 1e-9, "C[1][1] <- C[0][0]");
        assert_close(c_rot[2][2], c[2][2], 1e-9, "C[2][2] invariant");
        // G12 (in-plane shear) is invariant under rotation about z.
        assert_close(c_rot[5][5], c[5][5], 1e-9, "G12 invariant");
        // G23 <-> G31 because the (yz) and (xz) planes swap.
        assert_close(c_rot[3][3], c[4][4], 1e-9, "G23 <- G31");
        assert_close(c_rot[4][4], c[3][3], 1e-9, "G31 <- G23");
    }

    #[test]
    fn thermal_strain_zero_above_tg() {
        let p = default_scalar();
        let above = thermal_strain_local(&p, p.t_glass + 1.0, -10.0, None);
        for v in above.iter() {
            assert_eq!(*v, 0.0);
        }
    }

    #[test]
    fn thermal_strain_below_tg_matches_alpha_times_dt() {
        let p = default_scalar();
        let dt = -10.0;
        let eps = thermal_strain_local(&p, p.t_glass - 50.0, dt, None);
        assert_close(eps[0], p.alpha[0] * dt, 1e-15, "e11");
        assert_close(eps[1], p.alpha[1] * dt, 1e-15, "e22");
        assert_close(eps[2], p.alpha[2] * dt, 1e-15, "e33");
        assert_eq!(eps[3], 0.0);
        assert_eq!(eps[4], 0.0);
        assert_eq!(eps[5], 0.0);
    }

    #[test]
    fn local_frame_columns_are_orthonormal_right_handed() {
        let r = build_local_frame([0.6, 0.8, 0.0]);
        for col in 0..3 {
            let v = [r[0][col], r[1][col], r[2][col]];
            let n2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
            assert_close(n2, 1.0, 1e-12, &format!("|e{}|", col + 1));
        }
        let det = r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1])
                - r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0])
                + r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0]);
        assert_close(det, 1.0, 1e-12, "det(R)");
    }

    #[test]
    fn local_frame_falls_back_when_bead_has_no_xy_component() {
        let r = build_local_frame([0.0, 0.0, 0.0]);
        assert_eq!(r[0][0], 1.0);
        assert_eq!(r[1][0], 0.0);
        assert_eq!(r[2][0], 0.0);
    }
}
