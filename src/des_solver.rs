//! Sparse SPD Cholesky solve via faer — replacement for scipy spsolve/CG on
//! the mechanical step. Takes the COO stiffness triples plus the free-DOF
//! list and returns the displacement restricted to the free DOFs. The full
//! stiffness is symmetric (SPD once the build-plate BC is applied) so we
//! keep only the lower triangle and run supernodal Cholesky.
//!
//! faer sums duplicate (i, j) triples during CSC construction, which matches
//! what scipy coo_matrix → csr does on the Python side today.

use faer::linalg::solvers::Solve;
use faer::sparse::{SparseColMat, Triplet};
use faer::{Mat, Side};

/// Solve K_ff u_f = F_f given K as COO triples on the full DOF space.
///
/// - `rows`, `cols`, `vals`: COO triples of the assembled full K (both triangles).
/// - `ndof`: full DOF count (used for bounds checks / compression map size).
/// - `free_dofs`: global DOF indices to keep (length m).
/// - `rhs`: F restricted to free DOFs (length m).
/// - `regularization`: add this scalar to every diagonal entry of K_ff before
///   factorizing. 0.0 is exact; a small positive value (Tikhonov) stabilizes
///   the factorization when the mesh has disconnected / rigid-body-mode DOFs
///   (common in deposition sims when new elements aren't yet chained to the
///   build plate). Order of magnitude guidance: ~1e-8 × max|diag(K_ff)|.
///
/// Returns u on the free subspace (length m). On failure, the error message
/// includes matrix size, nnz, and diagonal stats to help diagnose singularity.
pub fn cholesky_solve(
    rows: &[usize],
    cols: &[usize],
    vals: &[f64],
    ndof: usize,
    free_dofs: &[usize],
    rhs: &[f64],
    regularization: f64,
) -> Result<Vec<f64>, String> {
    let m = free_dofs.len();
    if rhs.len() != m {
        return Err(format!(
            "rhs length {} does not match free_dofs length {}",
            rhs.len(),
            m
        ));
    }
    if rows.len() != cols.len() || rows.len() != vals.len() {
        return Err("rows/cols/vals length mismatch".to_string());
    }

    let mut compress = vec![usize::MAX; ndof];
    for (local, &global) in free_dofs.iter().enumerate() {
        if global >= ndof {
            return Err(format!("free_dof {} out of range (ndof={})", global, ndof));
        }
        compress[global] = local;
    }

    // Filter to free-free lower triangle. Full K has symmetric entries at
    // (i,j) and (j,i) with equal value; taking r >= c picks one copy each.
    let mut triplets: Vec<Triplet<usize, usize, f64>> = Vec::with_capacity(vals.len() / 2);
    let mut diag = vec![0.0f64; m];
    for i in 0..vals.len() {
        let r_loc = compress[rows[i]];
        let c_loc = compress[cols[i]];
        if r_loc == usize::MAX || c_loc == usize::MAX {
            continue;
        }
        if r_loc < c_loc {
            continue;
        }
        if r_loc == c_loc {
            diag[r_loc] += vals[i];
        }
        triplets.push(Triplet::new(r_loc, c_loc, vals[i]));
    }

    // Diagonal stats for diagnostics.
    let mut dmin = f64::INFINITY;
    let mut dmax = f64::NEG_INFINITY;
    let mut n_zero = 0usize;
    let mut n_neg = 0usize;
    for &d in &diag {
        if d < dmin { dmin = d; }
        if d > dmax { dmax = d; }
        if d == 0.0 { n_zero += 1; }
        if d < 0.0 { n_neg += 1; }
    }

    if regularization > 0.0 {
        for i in 0..m {
            triplets.push(Triplet::new(i, i, regularization));
        }
    }

    let nnz = triplets.len();
    let a = SparseColMat::<usize, f64>::try_new_from_triplets(m, m, &triplets)
        .map_err(|e| format!("CSC construction failed: {:?}", e))?;

    let llt = a.sp_cholesky(Side::Lower).map_err(|e| {
        format!(
            "sparse Cholesky failed: {:?} | m={} nnz(tril)={} diag min={:.3e} max={:.3e} \
             n_zero_diag={} n_neg_diag={} | regularization={:.3e}. \
             A zero diagonal usually means a DOF (or element) is not connected to any \
             pinned node — likely a floating/disconnected element. Try passing a small \
             regularization (~1e-8 * dmax) to unblock.",
            e, m, nnz, dmin, dmax, n_zero, n_neg, regularization
        )
    })?;

    let rhs_mat = Mat::<f64>::from_fn(m, 1, |i, _| rhs[i]);
    let x = llt.solve(&rhs_mat);
    Ok((0..m).map(|i| x[(i, 0)]).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn solves_identity() {
        // 3x3 identity: free dofs [0,1,2], rhs [1,2,3] → x = [1,2,3].
        let rows = vec![0, 1, 2];
        let cols = vec![0, 1, 2];
        let vals = vec![1.0, 1.0, 1.0];
        let x = cholesky_solve(&rows, &cols, &vals, 3, &[0, 1, 2], &[1.0, 2.0, 3.0], 0.0).unwrap();
        for (got, want) in x.iter().zip([1.0, 2.0, 3.0].iter()) {
            assert!((got - want).abs() < 1e-12);
        }
    }

    #[test]
    fn solves_2x2_spd_with_symmetric_triples() {
        // A = [[4, 1], [1, 3]], b = [1, 2] → x ≈ [0.09091, 0.63636]
        // Provide both triangles (like assembly does) to verify lower-triangle
        // filtering doesn't double the off-diagonal.
        let rows = vec![0, 0, 1, 1];
        let cols = vec![0, 1, 0, 1];
        let vals = vec![4.0, 1.0, 1.0, 3.0];
        let x = cholesky_solve(&rows, &cols, &vals, 2, &[0, 1], &[1.0, 2.0], 0.0).unwrap();
        let expected = [1.0 / 11.0, 7.0 / 11.0];
        for (got, want) in x.iter().zip(expected.iter()) {
            assert!((got - want).abs() < 1e-10, "got {} want {}", got, want);
        }
    }

    #[test]
    fn reduces_to_free_subspace() {
        // Full 3x3 diag(10, 1, 100), DOF 0 fixed. Free subsystem = diag(1, 100)
        // against rhs [3, 400] → x_free = [3, 4].
        let rows = vec![0, 1, 2];
        let cols = vec![0, 1, 2];
        let vals = vec![10.0, 1.0, 100.0];
        let x = cholesky_solve(&rows, &cols, &vals, 3, &[1, 2], &[3.0, 400.0], 0.0).unwrap();
        assert!((x[0] - 3.0).abs() < 1e-12);
        assert!((x[1] - 4.0).abs() < 1e-12);
    }

    #[test]
    fn regularization_enables_singular_matrix() {
        // Zero matrix on the free subspace — totally singular without reg.
        let rows: Vec<usize> = vec![];
        let cols: Vec<usize> = vec![];
        let vals: Vec<f64> = vec![];
        let err = cholesky_solve(&rows, &cols, &vals, 2, &[0, 1], &[1.0, 2.0], 0.0);
        assert!(err.is_err(), "zero matrix should fail without regularization");
        assert!(err.unwrap_err().contains("n_zero_diag=2"));

        // With reg=1.0, the effective matrix is I → x = rhs.
        let x = cholesky_solve(&rows, &cols, &vals, 2, &[0, 1], &[1.0, 2.0], 1.0).unwrap();
        assert!((x[0] - 1.0).abs() < 1e-12 && (x[1] - 2.0).abs() < 1e-12);
    }

    #[test]
    fn sums_duplicate_triples() {
        // Two entries at (0,0) summing to 4 → x = b / 4.
        let rows = vec![0, 0];
        let cols = vec![0, 0];
        let vals = vec![1.5, 2.5];
        let x = cholesky_solve(&rows, &cols, &vals, 1, &[0], &[8.0], 0.0).unwrap();
        assert!((x[0] - 2.0).abs() < 1e-12);
    }
}
