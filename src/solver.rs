//! Sparse symmetric linear solves (replacement for Eigen's `SimplicialLLT`).

use faer::Side;
use faer::prelude::*;
use faer::sparse::linalg::LltError;
use faer::sparse::linalg::solvers::{Llt, SymbolicLlt};
use faer::sparse::{SparseColMat, Triplet};

/// Solves `A x = b` for a symmetric (positive semi-)definite matrix given as
/// triplets (duplicates are summed). The lower triangle defines the symmetric
/// matrix for every solve, like Eigen's `SimplicialLLT`. Falls back to LU and
/// then to a slightly regularized Cholesky if the matrix is not numerically SPD.
pub fn solve_triplets(n: usize, triplets: &[Triplet<usize, usize, f64>], rhs: &[f64]) -> Vec<f64> {
    SymmetricSolver::default().solve(n, triplets, rhs)
}

/// Reuses symbolic analysis while the compressed sparse pattern is unchanged.
/// Numeric factors are always recomputed, including after regularization.
#[derive(Default)]
pub(crate) struct SymmetricSolver {
    col_ptr: Vec<usize>,
    row_idx: Vec<usize>,
    symbolic: Option<SymbolicLlt<usize>>,
}

impl SymmetricSolver {
    fn cholesky(&mut self, a: &SparseColMat<usize, f64>) -> Result<Llt<usize, f64>, LltError> {
        let pattern = a.symbolic();
        if self.symbolic.is_none()
            || self.col_ptr != pattern.col_ptr()
            || self.row_idx != pattern.row_idx()
        {
            self.symbolic = Some(SymbolicLlt::try_new(pattern, Side::Lower)?);
            self.col_ptr = pattern.col_ptr().to_vec();
            self.row_idx = pattern.row_idx().to_vec();
        }
        Llt::try_new_with_symbolic(
            self.symbolic.as_ref().unwrap().clone(),
            a.as_ref(),
            Side::Lower,
        )
    }

    pub(crate) fn solve(
        &mut self,
        n: usize,
        triplets: &[Triplet<usize, usize, f64>],
        rhs: &[f64],
    ) -> Vec<f64> {
        if n == 0 {
            return Vec::new();
        }
        let a = SparseColMat::<usize, f64>::try_new_from_triplets(n, n, triplets)
            .expect("invalid sparse matrix");
        let mut b = Col::<f64>::from_fn(n, |i| rhs[i]);

        if let Ok(llt) = self.cholesky(&a) {
            llt.solve_in_place(b.as_mat_mut());
            return (0..n).map(|i| b[i]).collect();
        }
        // Cholesky interprets the lower triangle as a symmetric matrix. LU must
        // solve that same matrix even when the caller omitted the upper triangle.
        let mut symmetric = Vec::with_capacity(triplets.len() * 2);
        for t in triplets.iter().filter(|t| t.row >= t.col) {
            symmetric.push(*t);
            if t.row != t.col {
                symmetric.push(Triplet::new(t.col, t.row, t.val));
            }
        }
        let full = SparseColMat::<usize, f64>::try_new_from_triplets(n, n, &symmetric)
            .expect("invalid sparse matrix");
        if let Ok(lu) = full.sp_lu() {
            log::debug!("[solver] matrix is not numerically SPD, falling back to LU");
            lu.solve_in_place(b.as_mat_mut());
            if (0..n).all(|i| b[i].is_finite()) {
                return (0..n).map(|i| b[i]).collect();
            }
            b = Col::<f64>::from_fn(n, |i| rhs[i]);
        }

        // Regularize the diagonal slightly and retry.
        let mut max_diag = 0.0f64;
        for t in triplets {
            if t.row == t.col {
                max_diag = max_diag.max(t.val.abs());
            }
        }
        let eps = (max_diag * 1e-10).max(1e-12);
        let mut reg: Vec<Triplet<usize, usize, f64>> = triplets.to_vec();
        reg.extend((0..n).map(|i| Triplet::new(i, i, eps)));
        let a = SparseColMat::<usize, f64>::try_new_from_triplets(n, n, &reg)
            .expect("invalid sparse matrix");
        match self.cholesky(&a) {
            Ok(llt) => {
                llt.solve_in_place(b.as_mat_mut());
                (0..n).map(|i| b[i]).collect()
            }
            Err(_) => vec![f64::NAN; n],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cached_analysis_handles_changed_values_and_patterns() {
        let mut solver = SymmetricSolver::default();
        // Reuse a pattern, change its shape and connectivity, then reuse again.
        for (n, stride, diagonal) in [
            (5, 1, 4.0),
            (5, 1, 6.0),
            (7, 2, 5.0),
            (7, 1, 4.0),
            (7, 1, 8.0),
        ] {
            let mut entries: Vec<_> = (0..n).map(|i| Triplet::new(i, i, diagonal)).collect();
            let mut rhs = vec![diagonal; n];
            for i in stride..n {
                entries.push(Triplet::new(i, i - stride, -1.0));
                rhs[i] -= 1.0;
                rhs[i - stride] -= 1.0;
            }
            let result = solver.solve(n, &entries, &rhs);
            assert!(result.iter().all(|v| (v - 1.0).abs() < 1e-12), "{result:?}");
        }
    }
}
