use faer::sparse::Triplet;
use quadriflow_rs::dedge::compute_direct_graph;
use quadriflow_rs::flow::{
    EcMaxFlowHelper, MaxFlowAlgorithm, MaxFlowHelper, MaxFlowSolver, MinCostFlowHelper,
};
use quadriflow_rs::hierarchy::Hierarchy;
use quadriflow_rs::math::{Vector2i, Vector3};
use quadriflow_rs::{Parametrizer, TriMesh};

#[test]
fn boundary_constraints_stay_in_the_tangent_plane() {
    let normal = Vector3::new(0.0, 0.0, 1.0);
    let p = Vector3::new(0.0, 0.0, 0.5);
    let mut h = Hierarchy {
        scale: 1.0,
        v: vec![vec![p; 2], vec![p]],
        n: vec![vec![normal; 2], vec![normal]],
        to_upper: vec![vec![[0, 1]]],
        co: vec![vec![], vec![]],
        cq: vec![vec![], vec![]],
        cow: vec![vec![], vec![]],
        cqw: vec![vec![], vec![]],
        ..Default::default()
    };
    h.clear_constraints();
    h.cq[0].fill(Vector3::new(1.0, 0.0, 0.0));
    h.co[0].fill(p);
    h.cqw[0].fill(1.0);
    h.cow[0].fill(1.0);
    h.propagate_constraints();
    let distance = normal.dot(h.co[1][0] - p);
    assert!(
        distance.abs() < 1e-12,
        "constraint={:?}, plane distance={distance}",
        h.co[1][0]
    );
    // A constraint at the origin is a valid point, not an unset constraint.
    h.co[0][0] = Vector3::ZERO;
    h.cow[0][1] = 0.0;
    h.propagate_constraints();
    assert!((h.co[1][0].z - p.z).abs() < 1e-12);
}

#[test]
fn sat_preserves_fixed_components() {
    for a in -1..=1 {
        for b in -1..=1 {
            for c in -1..=1 {
                for d in -1..=1 {
                    if a * d - b * c >= 0
                        || !(-1..=1).contains(&(-a - c))
                        || !(-1..=1).contains(&(-b - d))
                    {
                        continue;
                    }
                    let initial = vec![
                        Vector2i::new(a, b),
                        Vector2i::new(c, d),
                        Vector2i::new(-a - c, -b - d),
                    ];
                    for fixed_mask in 0..64 {
                        let allow = (0..6)
                            .map(|i| i32::from(fixed_mask & (1 << i) == 0))
                            .collect();
                        let mut h = Hierarchy {
                            f2e: vec![vec![[0, 1, 2]]],
                            e2f: vec![vec![[0, -1]; 3]],
                            fq: vec![vec![[0; 3]]],
                            edge_diff: vec![initial.clone()],
                            allow_changes: vec![allow],
                            ..Default::default()
                        };
                        h.fix_flip_sat(0, 1);
                        for fixed in 0..6 {
                            if fixed_mask & (1 << fixed) == 0 {
                                continue;
                            }
                            assert_eq!(
                                h.edge_diff[0][fixed / 2][fixed % 2],
                                initial[fixed / 2][fixed % 2],
                                "fixed={fixed}, before={initial:?}, after={:?}",
                                h.edge_diff[0]
                            );
                        }
                        assert_eq!(
                            h.edge_diff[0]
                                .iter()
                                .copied()
                                .fold(Vector2i::ZERO, |a, b| a + b),
                            Vector2i::ZERO
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn default_parametrizer_can_initialize_a_valid_mesh() {
    let mut p = Parametrizer::default();
    p.load_mesh(TriMesh {
        vertices: vec![
            Vector3::new(0.0, 0.0, 0.0),
            Vector3::new(1.0, 0.0, 0.0),
            Vector3::new(0.0, 1.0, 0.0),
        ],
        faces: vec![[0, 1, 2]],
    });
    p.initialize(1);
    assert!(!p.hierarchy.v[0].is_empty());
}

#[test]
fn lower_triangle_semidefinite_solve_satisfies_the_symmetric_system() {
    let entries = [
        (0, 0, 1.0),
        (1, 0, 1.0),
        (1, 1, 1.0),
        (2, 0, 1.0),
        (2, 1, 1.0),
        (2, 2, 2.0),
    ];
    let triplets: Vec<_> = entries
        .into_iter()
        .map(|(i, j, v)| Triplet::new(i, j, v))
        .collect();
    let x = quadriflow_rs::solver::solve_triplets(3, &triplets, &[3.0, 3.0, 4.0]);
    let residual = (x[0] + x[1] + x[2] - 3.0)
        .abs()
        .max((x[0] + x[1] + 2.0 * x[2] - 4.0).abs());
    assert!(residual < 1e-8, "x={x:?}, residual={residual}");
}

#[test]
fn flow_resize_does_not_reapply_previous_flow() {
    let solvers: Vec<Box<dyn MaxFlowHelper>> = vec![
        Box::new(MaxFlowSolver::new(MaxFlowAlgorithm::BoykovKolmogorov)),
        Box::new(MaxFlowSolver::new(MaxFlowAlgorithm::Dinic)),
        Box::new(EcMaxFlowHelper::default()),
        Box::new(MinCostFlowHelper::default()),
    ];
    for mut s in solvers {
        for _ in 0..3 {
            s.resize(2, 1);
            s.add_edge(0, 1, 1, 0, 0);
            assert_eq!(s.compute(), 1);
            let mut diff = [Vector2i::ZERO];
            s.apply_to(&mut diff);
            assert_eq!(diff, [Vector2i::new(-1, 0)]);
        }
        s.resize(2, 0);
        assert_eq!(s.compute(), 0);
        s.apply_to(&mut []);
    }
}

#[test]
fn normalize_translated_mesh_preserves_extent() {
    let base = 1e40;
    let width = 1e30;
    let mut p = Parametrizer::new();
    p.load_mesh(TriMesh {
        vertices: vec![
            Vector3::new(base, 0.0, 0.0),
            Vector3::new(base + width, 0.0, 0.0),
            Vector3::new(base, width, 0.0),
        ],
        faces: vec![[0, 1, 2]],
    });
    let extent = p.v[1].x - p.v[0].x;
    assert!((extent - 2.0).abs() < 1e-5, "normalized width={extent}");
}

fn ring() -> Parametrizer {
    let mut p = Parametrizer {
        flag_preserve_boundary: true,
        o_compact: vec![
            Vector3::new(-2.0, -2.0, 0.0),
            Vector3::new(2.0, -2.0, 0.0),
            Vector3::new(2.0, 2.0, 0.0),
            Vector3::new(-2.0, 2.0, 0.0),
            Vector3::new(-1.0, -1.0, 0.0),
            Vector3::new(1.0, -1.0, 0.0),
            Vector3::new(1.0, 1.0, 0.0),
            Vector3::new(-1.0, 1.0, 0.0),
        ],
        n_compact: vec![Vector3::new(0.0, 0.0, 1.0); 8],
        f_compact: vec![[0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]],
        boundary: vec![true; 8],
        vset: (0..8).map(|i| vec![i]).collect(),
        ..Default::default()
    };
    p.e2e_compact = compute_direct_graph(8, &p.f_compact).e2e;
    p
}

#[test]
fn preserve_boundary_does_not_fill_an_input_hole() {
    let mut p = ring();
    p.fix_holes();
    assert_eq!(p.f_compact.len(), 4, "faces={:?}", p.f_compact);
}

#[test]
fn preserve_boundary_still_repairs_internal_extraction_holes() {
    let mut p = ring();
    // Only the outer ring comes from an input boundary.
    p.boundary[4..].fill(false);
    p.fix_holes();
    assert_eq!(p.f_compact.len(), 5);
    assert!(p.f_compact[4].iter().all(|&v| v >= 4));
    let graph = compute_direct_graph(8, &p.f_compact);
    assert_eq!(graph.e2e.iter().filter(|&&e| e == -1).count(), 4);
}

#[test]
fn preserve_boundary_without_provenance_is_conservative() {
    let mut p = ring();
    p.vset.clear();
    p.fix_holes();
    assert_eq!(p.f_compact.len(), 4);
    let mut p = ring();
    p.boundary.clear();
    p.fix_holes();
    assert_eq!(p.f_compact.len(), 4);
}

#[test]
fn transporting_ideal_edges_preserves_their_length() {
    use quadriflow_rs::optimizer::{DynamicInput, optimize_positions_dynamic};
    use std::collections::BTreeMap;
    let mut v = vec![];
    let mut n = vec![];
    let mut q = vec![];
    for y in 0..4 {
        for x in 0..4 {
            let x = x as f64;
            v.push(Vector3::new(x, y as f64, 0.03 * x * x));
            n.push(Vector3::new(-0.06 * x, 0.0, 1.0).normalized());
            q.push(Vector3::new(1.0, 0.0, 0.06 * x).normalized());
        }
    }
    let mut f = vec![];
    for y in 0..3 {
        for x in 0..3 {
            let i = y * 4 + x;
            f.extend([[i, i + 1, i + 5], [i, i + 5, i + 4]]);
        }
    }
    let mut out = vec![v[0], v[1], v[5], v[4]];
    let vset = vec![vec![0], vec![1], vec![5], vec![4]];
    let faces = [[0, 1, 2, 3]];
    let graph = compute_direct_graph(4, &faces);
    let o2e: BTreeMap<_, _> = (0..4).map(|i| ((i, (i + 1) % 4), i)).collect();
    let mut diffs = vec![
        Vector3::new(2.0, 0.0, 0.0),
        Vector3::new(0.0, 2.0, 0.0),
        Vector3::new(-2.0, 0.0, 0.0),
        Vector3::new(0.0, -2.0, 0.0),
    ];
    optimize_positions_dynamic(
        DynamicInput {
            f: &f,
            v: &v,
            n: &n,
            q: &q,
            vset: &vset,
            f_compact: &faces,
            v2e_compact: &graph.v2e,
            e2e_compact: &graph.e2e,
            o2e: &o2e,
            sharp_o: &[0; 4],
            compact_sharp_constraints: &BTreeMap::new(),
        },
        &mut out,
        &mut diffs,
        &mut [1; 4],
    );
    let lengths: Vec<_> = diffs.iter().map(|d| d.norm()).collect();
    assert!(
        lengths.iter().all(|l| (l - 2.0).abs() < 1e-10),
        "ideal edge lengths changed: {lengths:?}"
    );
}

#[test]
#[ignore = "component microbenchmark; run explicitly in release mode"]
fn hole_energy_cost() {
    for size in [12, 16, 20, 24] {
        let p = Parametrizer {
            o_compact: (0..size)
                .map(|i| {
                    let angle = i as f64 * std::f64::consts::TAU / size as f64;
                    Vector3::new(angle.cos(), angle.sin(), 0.0)
                })
                .collect(),
            n_compact: vec![Vector3::new(0.0, 0.0, 1.0); size],
            ..Default::default()
        };
        let mut quads = vec![];
        let start = std::time::Instant::now();
        p.quad_energy(&(0..size as i32).collect::<Vec<_>>(), &mut quads);
        println!("hole {size}: {:?}, quads={}", start.elapsed(), quads.len());
    }
}

// Independent exhaustive oracle: remove each possible four-vertex ear, then
// quadrangulate the remaining polygon. Kept small because it is exponential.
fn exhaustive_energy(p: &Parametrizer, vertices: &[i32]) -> f64 {
    if vertices.len() == 4 {
        return p.quad_energy(vertices, &mut Vec::new());
    }
    let n = vertices.len();
    (0..n)
        .map(|i| {
            let ear = [
                vertices[i],
                vertices[(i + 1) % n],
                vertices[(i + 2) % n],
                vertices[(i + 3) % n],
            ];
            let rest: Vec<_> = vertices
                .iter()
                .enumerate()
                .filter_map(|(j, &v)| (j != (i + 1) % n && j != (i + 2) % n).then_some(v))
                .collect();
            p.quad_energy(&ear, &mut Vec::new()) + exhaustive_energy(p, &rest)
        })
        .fold(f64::INFINITY, f64::min)
}

#[test]
fn hole_fill_matches_exhaustive_search_and_preserves_the_loop() {
    use std::collections::BTreeMap;
    for size in [4, 6, 8, 10] {
        for variant in 0..4 {
            let p = Parametrizer {
                o_compact: (0..size)
                    .map(|i| {
                        let angle = i as f64 * std::f64::consts::TAU / size as f64;
                        let radius = 1.0 + 0.15 * (angle * 3.0 + variant as f64).sin();
                        Vector3::new(
                            radius * angle.cos(),
                            radius * angle.sin(),
                            0.05 * (angle * 2.0).cos(),
                        )
                    })
                    .collect(),
                n_compact: vec![Vector3::new(0.0, 0.0, 1.0); size],
                ..Default::default()
            };
            let vertices: Vec<_> = (0..size as i32).collect();
            let mut faces = Vec::new();
            let energy = p.quad_energy(&vertices, &mut faces);
            let expected = exhaustive_energy(&p, &vertices);
            assert!(
                (energy - expected).abs() < 1e-7,
                "{size} vertices: {energy} != {expected}"
            );
            assert_eq!(faces.len(), size / 2 - 1);
            let mut directed = BTreeMap::new();
            for face in &faces {
                let mut ids = *face;
                ids.sort();
                assert!(ids.windows(2).all(|w| w[0] != w[1]));
                for j in 0..4 {
                    *directed.entry((face[j], face[(j + 1) % 4])).or_insert(0) += 1;
                }
            }
            for i in 0..size as i32 {
                // Hole-fill boundary has the opposite winding to its input.
                assert_eq!(directed.remove(&((i + 1) % size as i32, i)), Some(1));
            }
            for (&(a, b), &count) in &directed {
                assert_eq!(count, 1);
                assert_eq!(directed.get(&(b, a)), Some(&1));
            }
        }
    }
}

#[test]
fn odd_hole_is_left_unfilled() {
    let p = Parametrizer::new();
    let mut faces = vec![[0, 1, 2, 3]];
    assert!(p.quad_energy(&[0, 1, 2, 3, 4], &mut faces).is_infinite());
    assert!(faces.is_empty());
}
