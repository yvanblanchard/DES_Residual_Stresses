use ndarray::Array2;

use crate::types::CrystParams;

pub fn nakamura_step(
    t_old: f64, t_new: f64, dt: f64,
    x_c_old: f64,
    p: &CrystParams,
) -> f64 {
    let t_avg = 0.5 * (t_old + t_new);
    if t_avg >= p.t_melt { return 0.0; }

    let k = p.k_table.eval(t_avg);
    if k <= 0.0 || x_c_old >= p.x_c_max { return x_c_old; }

    let x = x_c_old.max(1e-10);
    let one_minus_x = (1.0 - x).max(1e-15);
    let ln_term = (-one_minus_x.ln()).powf((p.n - 1.0) / p.n);
    let dx_dt = p.n * k * one_minus_x * ln_term;

    (x_c_old + dx_dt * dt).clamp(0.0, p.x_c_max)
}

pub fn evolve_crystallinity(
    t_ip_old: &Array2<f64>,
    t_ip_new: &Array2<f64>,
    dt: f64,
    x_c_ip: &mut Array2<f64>,
    p: &CrystParams,
) {
    let n_els = t_ip_old.nrows();
    for k in 0..n_els {
        for ip in 0..8 {
            x_c_ip[[k, ip]] = nakamura_step(
                t_ip_old[[k, ip]], t_ip_new[[k, ip]], dt,
                x_c_ip[[k, ip]], p,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::PropertyTable;

    fn test_params() -> CrystParams {
        CrystParams {
            n: 3.0,
            k_table: PropertyTable::new(
                vec![373.0, 503.0, 616.0],
                vec![0.0, 0.02, 0.0],
            ),
            x_c_max: 0.35,
            shrinkage: [0.0, 0.007, 0.007],
            t_melt: 616.0,
        }
    }

    #[test]
    fn above_melt_resets_crystallinity() {
        let p = test_params();
        let x = nakamura_step(620.0, 625.0, 1.0, 0.2, &p);
        assert_eq!(x, 0.0);
    }

    #[test]
    fn zero_rate_preserves_crystallinity() {
        let p = test_params();
        let x = nakamura_step(370.0, 372.0, 1.0, 0.1, &p);
        assert_eq!(x, 0.1);
    }

    #[test]
    fn crystallinity_increases_in_active_range() {
        let p = test_params();
        let x = nakamura_step(500.0, 505.0, 1.0, 0.01, &p);
        assert!(x > 0.01, "x_c should increase: {}", x);
    }

    #[test]
    fn crystallinity_capped_at_max() {
        let p = test_params();
        let x = nakamura_step(500.0, 505.0, 1.0, 0.35, &p);
        assert_eq!(x, 0.35);
    }

    #[test]
    fn isothermal_avrami_comparison() {
        let k_const = 0.01;
        let p = CrystParams {
            n: 3.0,
            k_table: PropertyTable::new_constant(k_const),
            x_c_max: 1.0,
            shrinkage: [0.0; 3],
            t_melt: 1000.0,
        };
        let dt = 0.1;
        let n_steps = 500;
        let mut x_c = 0.0;
        let t = 500.0;
        for _ in 0..n_steps {
            x_c = nakamura_step(t, t, dt, x_c, &p);
        }
        let time = n_steps as f64 * dt;
        let x_avrami = 1.0 - (-(k_const * time).powi(3)).exp();
        assert!((x_c - x_avrami).abs() < 0.02,
                "numerical {} vs Avrami analytic {}", x_c, x_avrami);
    }
}
