//! Local SAT formulation for removing flipped integer triangles
//! (`localsat.cpp`). The original writes a DIMACS file and runs an external
//! `minisat` under `timeout`; here the same clauses are solved in process with
//! [batsat](https://crates.io/crates/batsat), a Rust reimplementation of
//! MiniSat 2.2.

use crate::math::{Vector2i, Vector3i, Vector4i};
use batsat::{Callbacks, Lit, SolverInterface, SolverOpts, Var, lbool};
use std::time::Duration;
use web_time::Instant;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SolverStatus {
    Sat,
    Unsat,
    Timeout,
    Error,
}

/// Stops the search once the wall-clock limit is reached, like `timeout`
/// around `minisat` in the original.
struct Deadline(Instant);

impl Callbacks for Deadline {
    fn stop(&self) -> bool {
        Instant::now() >= self.0
    }
}

/// Converts a DIMACS literal (1-based, negative for negation) to batsat.
fn lit(vars: &[Var], dimacs: i32) -> Lit {
    Lit::new(vars[dimacs.unsigned_abs() as usize - 1], dimacs > 0)
}

fn run_cnf(
    n_variable: usize,
    timeout: u32,
    sat_clause: &[Vec<i32>],
    value: &mut [i32],
) -> SolverStatus {
    let deadline = Deadline(Instant::now() + Duration::from_secs(u64::from(timeout)));
    let mut solver = batsat::Solver::new(SolverOpts::default(), deadline);
    let vars: Vec<Var> = (0..3 * n_variable)
        .map(|_| solver.new_var_default())
        .collect();

    let mut clause = Vec::new();
    for c in sat_clause {
        clause.clear();
        clause.extend(c.iter().map(|&e| lit(&vars, e)));
        if !solver.add_clause_reuse(&mut clause) {
            return SolverStatus::Unsat;
        }
    }
    let result = solver.solve_limited(&[]);
    if result == lbool::FALSE {
        return SolverStatus::Unsat;
    }
    if result != lbool::TRUE {
        return SolverStatus::Timeout;
    }

    for i in 0..n_variable {
        let mut nvalue = -2;
        for j in 0..3 {
            let is_true = solver.value_var(vars[3 * i + j]) == lbool::TRUE;
            if is_true == (value[i] != j as i32 - 1) {
                nvalue = j as i32 - 1;
            }
        }
        value[i] = nvalue;
    }
    SolverStatus::Sat
}

#[allow(clippy::too_many_arguments)]
pub fn solve_sat_problem(
    n_variable: usize,
    value: &mut [i32],
    flexible: &[bool],
    variable_eq: &[Vector3i],
    constant_eq: &[Vector3i],
    variable_ge: &[Vector4i],
    constant_ge: &[Vector2i],
    timeout: u32,
) -> SolverStatus {
    if value.iter().any(|&v| !(-1..=1).contains(&v)) {
        return SolverStatus::Error;
    }
    let snapshot: Vec<i32> = value.to_vec();
    // We initialize the SAT problem by setting all the variables to false,
    // because MiniSat (and batsat) by default tries false first.
    let var = |i: i32, v: i32| -> i32 {
        let mut index = 1 + 3 * i + v + 1;
        if v == snapshot[i as usize] {
            index = -index;
        }
        index
    };

    let mut sat_clause: Vec<Vec<i32>> = Vec::new();
    for i in 0..n_variable as i32 {
        sat_clause.push(vec![-var(i, -1), -var(i, 0)]);
        sat_clause.push(vec![-var(i, 1), -var(i, 0)]);
        sat_clause.push(vec![-var(i, -1), -var(i, 1)]);
        sat_clause.push(vec![var(i, -1), var(i, 0), var(i, 1)]);
        if !flexible[i as usize] {
            sat_clause.push(vec![var(i, snapshot[i as usize])]);
        }
    }
    for (v, c) in variable_eq.iter().zip(constant_eq) {
        for v0 in -1..=1 {
            for v1 in -1..=1 {
                for v2 in -1..=1 {
                    if c[0] * v0 + c[1] * v1 + c[2] * v2 != 0 {
                        sat_clause.push(vec![-var(v[0], v0), -var(v[1], v1), -var(v[2], v2)]);
                    }
                }
            }
        }
    }
    for (v, c) in variable_ge.iter().zip(constant_ge) {
        for v0 in -1..=1 {
            for v1 in -1..=1 {
                for v2 in -1..=1 {
                    for v3 in -1..=1 {
                        if c[0] * v0 * v1 - c[1] * v2 * v3 < 0 {
                            sat_clause.push(vec![
                                -var(v[0], v0),
                                -var(v[1], v1),
                                -var(v[2], v2),
                                -var(v[3], v3),
                            ]);
                        }
                    }
                }
            }
        }
    }

    let count_flips = |value: &[i32]| {
        variable_ge
            .iter()
            .zip(constant_ge)
            .filter(|(v, c)| {
                let at = |k: usize| value[v[k] as usize];
                c[0] * at(0) * at(1) - c[1] * at(2) * at(3) < 0
            })
            .count()
    };
    let n_flexible = flexible.iter().filter(|&&f| f).count();
    let nflip_before = count_flips(value);

    let status = run_cnf(n_variable, timeout, &sat_clause, value);
    if status != SolverStatus::Sat {
        value.copy_from_slice(&snapshot);
    }
    log::debug!(
        "  [SAT] nvar: {:6} nflip: {nflip_before:3} {status:?} nflip: {:3}",
        n_flexible * 2,
        count_flips(value)
    );
    status
}

#[cfg(test)]
mod tests {
    use super::*;

    fn solve(
        value: &mut [i32],
        flexible: &[bool],
        eq: &[(Vector3i, Vector3i)],
        ge: &[(Vector4i, Vector2i)],
    ) -> SolverStatus {
        let (variable_eq, constant_eq): (Vec<_>, Vec<_>) = eq.iter().copied().unzip();
        let (variable_ge, constant_ge): (Vec<_>, Vec<_>) = ge.iter().copied().unzip();
        solve_sat_problem(
            value.len(),
            value,
            flexible,
            &variable_eq,
            &constant_eq,
            &variable_ge,
            &constant_ge,
            8,
        )
    }

    #[test]
    fn satisfied_values_are_kept() {
        let mut value = [1, -1, 0];
        let eq = [([0, 1, 2], [1, 1, 1])];
        assert_eq!(solve(&mut value, &[true; 3], &eq, &[]), SolverStatus::Sat);
        assert_eq!(value, [1, -1, 0]);
    }

    #[test]
    fn flexible_values_are_repaired() {
        // v0 + v1 - v2 = 0 with v0 fixed to 1.
        let mut value = [1, 0, 0];
        let eq = [([0, 1, 2], [1, 1, -1])];
        let status = solve(&mut value, &[false, true, true], &eq, &[]);
        assert_eq!(status, SolverStatus::Sat);
        assert_eq!(value[0], 1);
        assert_eq!(value[0] + value[1] - value[2], 0);
        assert!(value.iter().all(|v| (-1..=1).contains(v)));
    }

    #[test]
    fn product_constraint_is_respected() {
        // 1 * v0 * v1 - 1 * v2 * v3 >= 0 with v2 * v3 fixed to 1.
        let mut value = [1, -1, 1, 1];
        let ge = [([0, 1, 2, 3], Vector2i::new(1, 1))];
        let status = solve(&mut value, &[true, true, false, false], &[], &ge);
        assert_eq!(status, SolverStatus::Sat);
        assert!(value[0] * value[1] - value[2] * value[3] >= 0);
        assert_eq!(&value[2..], &[1, 1]);
    }

    #[test]
    fn unsatisfiable_problem_restores_values() {
        let mut value = [1, 1, 1];
        let eq = [([0, 1, 2], [1, 1, 1])];
        let status = solve(&mut value, &[false; 3], &eq, &[]);
        assert_eq!(status, SolverStatus::Unsat);
        assert_eq!(value, [1, 1, 1]);
    }

    #[test]
    fn out_of_range_input_is_rejected() {
        let mut value = [2];
        assert_eq!(solve(&mut value, &[true], &[], &[]), SolverStatus::Error);
    }
}
