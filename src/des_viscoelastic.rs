use crate::types::PronyParams;

pub fn wlf_shift(t: f64, p: &PronyParams) -> f64 {
    let dt = t - p.t_ref;
    let denom = p.c2 + dt;
    if denom.abs() < 1e-30 { return 1.0; }
    let log_a = -p.c1 * dt / denom;
    10.0_f64.powf(log_a)
}

pub fn prony_factors(
    dt_real: f64, t_avg: f64, p: &PronyParams,
) -> Vec<(f64, f64)> {
    let a_t = wlf_shift(t_avg, p);
    let d_xi = dt_real / a_t;
    p.branches.iter().map(|b| {
        let ratio = d_xi / b.tau;
        let exp_f = (-ratio).exp();
        let gamma = if ratio < 1e-12 { 1.0 } else { (1.0 - exp_f) / ratio };
        (exp_f, gamma)
    }).collect()
}

pub fn algorithmic_stiffness(
    c0_local: &[[f64; 6]; 6],
    prony: &PronyParams,
    factors: &[(f64, f64)],
) -> [[f64; 6]; 6] {
    let g_sum: f64 = prony.branches.iter().map(|b| b.g).sum();
    let g_inf = 1.0 - g_sum;

    let w: f64 = g_inf + prony.branches.iter().zip(factors)
        .map(|(b, &(_, gamma))| b.g * gamma).sum::<f64>();

    let mut c_alg = [[0.0f64; 6]; 6];
    for i in 0..6 {
        for j in 0..6 {
            c_alg[i][j] = w * c0_local[i][j];
        }
    }
    c_alg
}

pub fn update_hereditary(
    h_old: &[[f64; 6]],
    d_eps_mech_local: &[f64; 6],
    c0_local: &[[f64; 6]; 6],
    prony: &PronyParams,
    factors: &[(f64, f64)],
) -> (Vec<[f64; 6]>, [f64; 6]) {
    let nb = prony.branches.len();
    let mut h_new = vec![[0.0f64; 6]; nb];
    let mut sigma_relax = [0.0f64; 6];

    for (i, branch) in prony.branches.iter().enumerate() {
        let (exp_f, gamma) = factors[i];
        let mut c_de = [0.0f64; 6];
        for r in 0..6 {
            for c in 0..6 {
                c_de[r] += c0_local[r][c] * d_eps_mech_local[c];
            }
        }
        for k in 0..6 {
            h_new[i][k] = exp_f * h_old[i][k] + branch.g * gamma * c_de[k];
            sigma_relax[k] += (1.0 - exp_f) * h_old[i][k];
        }
    }
    (h_new, sigma_relax)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::PronyBranch;

    fn single_branch_params() -> PronyParams {
        PronyParams {
            branches: vec![PronyBranch { g: 0.5, tau: 10.0 }],
            t_ref: 473.0,
            c1: 20.0,
            c2: 100.0,
        }
    }

    #[test]
    fn wlf_at_reference_gives_unity() {
        let p = single_branch_params();
        let a = wlf_shift(p.t_ref, &p);
        assert!((a - 1.0).abs() < 1e-12);
    }

    #[test]
    fn wlf_above_ref_gives_small_shift() {
        let p = single_branch_params();
        let a = wlf_shift(p.t_ref + 50.0, &p);
        assert!(a < 1.0, "a_T above T_ref should be < 1: {}", a);
    }

    #[test]
    fn wlf_below_ref_gives_large_shift() {
        let p = single_branch_params();
        let a = wlf_shift(p.t_ref - 50.0, &p);
        assert!(a > 1.0, "a_T below T_ref should be > 1: {}", a);
    }

    #[test]
    fn c_alg_at_zero_dt_equals_c0() {
        let p = single_branch_params();
        let c0 = [[1.0; 6]; 6];
        let factors = vec![(1.0, 1.0)]; // exp_f=1, gamma=1 (dt->0)
        let c_alg = algorithmic_stiffness(&c0, &p, &factors);
        for i in 0..6 {
            for j in 0..6 {
                assert!((c_alg[i][j] - 1.0).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn c_alg_at_large_dt_equals_c_inf() {
        let p = single_branch_params();
        let c0 = [[1.0; 6]; 6];
        let factors = vec![(0.0, 0.0)]; // exp_f=0, gamma=0 (dt->inf)
        let c_alg = algorithmic_stiffness(&c0, &p, &factors);
        let g_inf = 0.5;
        for i in 0..6 {
            for j in 0..6 {
                assert!((c_alg[i][j] - g_inf).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn single_branch_relaxation_decay() {
        let p = single_branch_params();
        let tau = 10.0;
        let c0 = [[0.0f64; 6]; 6];
        let mut c0_diag = c0;
        c0_diag[0][0] = 1.0;

        let h_init = vec![[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]];
        let d_eps = [0.0; 6];

        let dt = 5.0;
        let factors = prony_factors(dt, p.t_ref, &p);
        let (h_new, sigma_relax) = update_hereditary(&h_init, &d_eps, &c0_diag, &p, &factors);

        let expected_exp = (-dt / tau).exp();
        assert!((h_new[0][0] - expected_exp).abs() < 1e-10,
                "h decay: {} vs {}", h_new[0][0], expected_exp);
        assert!((sigma_relax[0] - (1.0 - expected_exp)).abs() < 1e-10);
    }
}
