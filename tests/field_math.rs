//! Checks the lattice-position functions of `math` against the original C++
//! (Eigen) implementation.
//!
//! `fixtures/field_math/cases.txt` holds random inputs together with the results
//! of `field-math.hpp`; `fixtures/field_math/gen.cpp` regenerates it.

use quadriflow_rs::math::*;

/// The C++ and Rust code multiply in a different order (`(q * k) * s` against
/// `q * (k * s)`), so floating-point results differ in the last bits.
const TOLERANCE: f64 = 1e-14;

const CASES: &str = include_str!("fixtures/field_math/cases.txt");

fn vec3(x: &[f64]) -> Vector3 {
    Vector3::new(x[0], x[1], x[2])
}

fn assert_close(case: usize, what: &str, rust: &[f64], cpp: &[f64]) {
    for (a, b) in rust.iter().zip(cpp) {
        assert!(
            (a - b).abs() <= TOLERANCE,
            "case {case}: {what}: rust {rust:?} differs from C++ {cpp:?}"
        );
    }
}

#[test]
fn position_functions_match_the_cpp_implementation() {
    let mut checked = 0;
    for (case, line) in CASES.lines().filter(|l| !l.starts_with('#')).enumerate() {
        let x: Vec<f64> = line
            .split_whitespace()
            .map(|t| t.parse().unwrap())
            .collect();
        assert_eq!(x.len(), 28 + 17, "case {case}: malformed line");
        let (p0, n0, q0, o0) = (vec3(&x[0..]), vec3(&x[3..]), vec3(&x[6..]), vec3(&x[9..]));
        let (p1, n1, q1, o1) = (
            vec3(&x[12..]),
            vec3(&x[15..]),
            vec3(&x[18..]),
            vec3(&x[21..]),
        );
        let scale0 = Scale::new(x[24], x[25]);
        let scale1 = Scale::new(x[26], x[27]);
        let expected = &x[28..];

        let (a, b) = compat_position_extrinsic_4(p0, n0, q0, o0, p1, n1, q1, o1, scale0, scale1);
        assert_close(
            case,
            "compat_position_extrinsic_4",
            &[a.x, a.y, a.z, b.x, b.y, b.z],
            &expected[0..6],
        );

        let r = position_round_4(o0, q0, n0, p1, scale0);
        assert_close(case, "position_round_4", &[r.x, r.y, r.z], &expected[6..9]);

        let f = position_floor_4(o0, q0, n0, p1, scale0);
        assert_close(case, "position_floor_4", &[f.x, f.y, f.z], &expected[9..12]);

        let (i0, i1, cost) =
            compat_position_extrinsic_index_4(p0, n0, q0, o0, p1, n1, q1, o1, scale0, scale1);
        let indices = [i0[0], i0[1], i1[0], i1[1]];
        let expected_indices = [12, 13, 14, 15].map(|k| expected[k] as i32);
        assert_eq!(
            indices, expected_indices,
            "case {case}: compat_position_extrinsic_index_4 indices"
        );
        assert_close(
            case,
            "compat_position_extrinsic_index_4 cost",
            &[cost],
            &expected[16..17],
        );
        checked += 1;
    }
    assert!(checked > 0, "no cases found");
}
