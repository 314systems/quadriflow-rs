use quadriflow_rs::math::Vector3;
use quadriflow_rs::{Options, QuadMesh, RemeshError, TriMesh, remesh};
use std::collections::HashMap;

/// Axis-aligned cube [-1, 1]^3 with each side split into `n x n` squares.
fn cube(n: usize) -> TriMesh {
    let mut mesh = TriMesh::default();
    let mut index: HashMap<[i64; 3], i32> = HashMap::new();
    let mut vid = |p: [f64; 3], mesh: &mut TriMesh| -> i32 {
        let key = p.map(|c| (c * 1e6).round() as i64);
        *index.entry(key).or_insert_with(|| {
            mesh.vertices.push(Vector3::new(p[0], p[1], p[2]));
            (mesh.vertices.len() - 1) as i32
        })
    };
    for axis in 0..3 {
        for s in [-1.0, 1.0] {
            for j in 0..n {
                for i in 0..n {
                    let mut corner = |u: usize, v: usize| {
                        let mut p = [0.0; 3];
                        p[axis] = s;
                        p[(axis + 1) % 3] = u as f64 / n as f64 * 2.0 - 1.0;
                        p[(axis + 2) % 3] = v as f64 / n as f64 * 2.0 - 1.0;
                        vid(p, &mut mesh)
                    };
                    let (a, b, c, d) = (
                        corner(i, j),
                        corner(i + 1, j),
                        corner(i + 1, j + 1),
                        corner(i, j + 1),
                    );
                    if s > 0.0 {
                        mesh.faces.extend_from_slice(&[[a, b, c], [a, c, d]]);
                    } else {
                        mesh.faces.extend_from_slice(&[[a, c, b], [a, d, c]]);
                    }
                }
            }
        }
    }
    mesh
}

/// Flat square [-1, 1]^2 (an open surface with one boundary loop).
fn plane(n: usize) -> TriMesh {
    let mut mesh = TriMesh::default();
    for j in 0..=n {
        for i in 0..=n {
            mesh.vertices.push(Vector3::new(
                i as f64 / n as f64 * 2.0 - 1.0,
                j as f64 / n as f64 * 2.0 - 1.0,
                0.0,
            ));
        }
    }
    for j in 0..n {
        for i in 0..n {
            let a = (j * (n + 1) + i) as i32;
            let (b, c, d) = (a + 1, a + n as i32 + 1, a + n as i32 + 2);
            mesh.faces.extend_from_slice(&[[a, b, d], [a, d, c]]);
        }
    }
    mesh
}

/// Number of faces using each undirected edge.
fn edge_use(q: &QuadMesh) -> HashMap<(i32, i32), usize> {
    let mut edges = HashMap::new();
    for f in &q.faces {
        for j in 0..4 {
            let (a, b) = (f[j], f[(j + 1) % 4]);
            *edges.entry((a.min(b), a.max(b))).or_insert(0) += 1;
        }
    }
    edges
}

fn corner_angles(q: &QuadMesh) -> Vec<f64> {
    let mut angles = Vec::new();
    for f in &q.faces {
        for j in 0..4 {
            let p = q.vertices[f[j] as usize];
            let a = q.vertices[f[(j + 3) % 4] as usize] - p;
            let b = q.vertices[f[(j + 1) % 4] as usize] - p;
            angles.push(
                (a.dot(b) / (a.norm() * b.norm()))
                    .clamp(-1.0, 1.0)
                    .acos()
                    .to_degrees(),
            );
        }
    }
    angles
}

#[test]
fn cube_becomes_closed_quad_mesh() {
    let out = remesh(
        cube(12),
        &Options {
            target_faces: 300,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(!out.faces.is_empty());
    let edges = edge_use(&out);
    assert!(
        edges.values().all(|&c| c == 2),
        "mesh must be closed and manifold"
    );
    // Euler characteristic of a sphere
    let chi = out.vertices.len() as i64 - edges.len() as i64 + out.faces.len() as i64;
    assert_eq!(chi, 2);
    let n = out.faces.len() as f64;
    assert!((200.0..=400.0).contains(&n), "unexpected face count {n}");
}

#[test]
fn sharp_cube_is_nearly_regular() {
    let out = remesh(
        cube(12),
        &Options {
            target_faces: 300,
            preserve_sharp: true,
            ..Default::default()
        },
    )
    .unwrap();
    let angles = corner_angles(&out);
    let worst = angles.iter().map(|a| (a - 90.0).abs()).fold(0.0, f64::max);
    assert!(worst < 15.0, "worst corner deviation {worst}");
    // the 8 cube corners are the only irregular vertices
    let mut valence: HashMap<i32, usize> = HashMap::new();
    for (a, b) in edge_use(&out).keys() {
        *valence.entry(*a).or_insert(0) += 1;
        *valence.entry(*b).or_insert(0) += 1;
    }
    assert_eq!(valence.values().filter(|&&v| v == 3).count(), 8);
    assert!(valence.values().all(|&v| v == 3 || v == 4));
}

#[test]
fn plane_with_boundary() {
    let out = remesh(
        plane(40),
        &Options {
            target_faces: 200,
            preserve_boundary: true,
            ..Default::default()
        },
    )
    .unwrap();
    let edges = edge_use(&out);
    assert!(edges.values().all(|&c| c == 1 || c == 2));
    let chi = out.vertices.len() as i64 - edges.len() as i64 + out.faces.len() as i64;
    assert_eq!(chi, 1, "a disk");
    // Boundary vertices stay close to the square's border. They may slide a
    // little around the corners: like the original, corners of a boundary loop
    // are not treated specially.
    let mut on_border = 0;
    let mut boundary_vertices = std::collections::HashSet::new();
    for (&(a, b), &c) in &edges {
        if c == 1 {
            boundary_vertices.insert(a);
            boundary_vertices.insert(b);
        }
    }
    for &v in &boundary_vertices {
        let p = out.vertices[v as usize];
        let d = (p.x.abs() - 1.0).abs().min((p.y.abs() - 1.0).abs());
        assert!(d < 0.1, "boundary vertex {p:?} is far from the border");
        if d < 1e-6 {
            on_border += 1;
        }
    }
    assert!(
        on_border * 10 >= boundary_vertices.len() * 8,
        "{on_border}/{}",
        boundary_vertices.len()
    );
}

#[test]
fn minimum_cost_flow_option_runs() {
    let out = remesh(
        cube(10),
        &Options {
            target_faces: 200,
            minimum_cost_flow: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(edge_use(&out).values().all(|&c| c == 2));
}

#[test]
fn aggressive_sat_option_runs() {
    let out = remesh(
        cube(10),
        &Options {
            target_faces: 200,
            aggressive_sat: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(edge_use(&out).values().all(|&c| c == 2));
}

fn triangle(p: [[f64; 3]; 3]) -> TriMesh {
    TriMesh {
        vertices: p.iter().map(|c| Vector3::new(c[0], c[1], c[2])).collect(),
        faces: vec![[0, 1, 2]],
    }
}

fn remesh_err(mesh: TriMesh) -> RemeshError {
    let options = Options {
        target_faces: 100,
        ..Default::default()
    };
    remesh(mesh, &options).expect_err("input should be rejected")
}

#[test]
fn coincident_vertices_are_rejected() {
    // Used to divide by a zero bounding box and panic on NaN positions.
    let mesh = triangle([[1.0, 2.0, 3.0]; 3]);
    assert_eq!(remesh_err(mesh), RemeshError::ZeroArea);
}

#[test]
fn collinear_vertices_are_rejected() {
    // Used to subdivide forever because the target edge length was zero.
    assert_eq!(
        remesh_err(triangle([[0.0; 3], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])),
        RemeshError::ZeroArea
    );
    // Collinear up to rounding.
    assert_eq!(
        remesh_err(triangle([[0.0; 3], [0.1, 0.1, 0.1], [0.3, 0.3, 0.3]])),
        RemeshError::ZeroArea
    );
}

#[test]
fn malformed_meshes_are_rejected() {
    assert_eq!(remesh_err(TriMesh::default()), RemeshError::NoFaces);
    let mut mesh = triangle([[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]);
    mesh.faces[0][2] = 3;
    assert_eq!(
        remesh_err(mesh),
        RemeshError::InvalidIndex { face: 0, index: 3 }
    );
    let mesh = triangle([[0.0; 3], [1.0, f64::NAN, 0.0], [0.0, 1.0, 0.0]]);
    assert_eq!(remesh_err(mesh), RemeshError::NonFiniteVertex(1));
}

#[test]
fn degenerate_faces_next_to_valid_ones_are_tolerated() {
    let mut mesh = cube(10);
    let base = mesh.vertices.len() as i32;
    mesh.vertices.extend([Vector3::new(0.0, 0.0, 0.0); 3]);
    mesh.faces.push([base, base + 1, base + 2]);
    let out = remesh(
        mesh,
        &Options {
            target_faces: 200,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(!out.faces.is_empty());
}
