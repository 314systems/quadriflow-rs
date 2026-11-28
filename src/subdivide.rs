//! Edge-length driven subdivision and edge-diff driven subdivision
//! (`subdivide.cpp`).

use crate::math::{
    DEdge, Vector2i, Vector3, Vector3i, compat_orientation_extrinsic_index_4, dedge_next_3,
    dedge_prev_3, rshift90,
};
use std::cmp::Ordering;
use std::collections::BinaryHeap;

#[derive(Copy, Clone, Debug)]
struct LengthKey {
    length: f64,
    id: i32,
}

impl PartialEq for LengthKey {
    fn eq(&self, o: &Self) -> bool {
        self.cmp(o) == Ordering::Equal
    }
}
impl Eq for LengthKey {}
impl PartialOrd for LengthKey {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for LengthKey {
    fn cmp(&self, o: &Self) -> Ordering {
        self.length.total_cmp(&o.length).then(self.id.cmp(&o.id))
    }
}

/// Mesh connectivity that is updated in place by the subdivision routines.
pub struct SubdivMesh<'a> {
    pub f: &'a mut Vec<[i32; 3]>,
    pub v: &'a mut Vec<Vector3>,
    pub v2e: &'a mut Vec<i32>,
    pub e2e: &'a mut Vec<i32>,
    pub boundary: &'a mut Vec<bool>,
    pub nonmanifold: &'a mut Vec<bool>,
}

/// Splits edges that are longer than `max_length` (`subdivide`).
pub fn subdivide(mesh: SubdivMesh<'_>, rho: &mut Vec<f64>, max_length: f64) {
    let SubdivMesh {
        f,
        v,
        v2e,
        e2e,
        boundary,
        nonmanifold,
    } = mesh;
    let max_length = max_length * max_length;
    let mut queue: BinaryHeap<LengthKey> = BinaryHeap::new();

    let needs_split = |length: f64, r0: f64, r1: f64| {
        length > max_length || length > (max_length * 0.75).max(r0.min(r1))
    };

    for i in 0..e2e.len() {
        let fi = i / 3;
        let v0 = f[fi][i % 3] as usize;
        let v1 = f[fi][(i + 1) % 3] as usize;
        if nonmanifold[v0] || nonmanifold[v1] {
            continue;
        }
        let length = (v[v0] - v[v1]).squared_norm();
        if needs_split(length, rho[v0], rho[v1]) {
            let other = e2e[i];
            if other == -1 || other > i as i32 {
                queue.push(LengthKey {
                    length,
                    id: i as i32,
                });
            }
        }
    }

    while let Some(edge) = queue.pop() {
        let e0 = edge.id;
        let e1 = e2e[e0 as usize];
        let is_boundary = e1 == -1;
        let f0 = e0 / 3;
        let f1 = if is_boundary { -1 } else { e1 / 3 };
        let v0 = f[f0 as usize][(e0 % 3) as usize];
        let v0p = f[f0 as usize][((e0 + 2) % 3) as usize];
        let v1 = f[f0 as usize][((e0 + 1) % 3) as usize];
        if (v[v0 as usize] - v[v1 as usize]).squared_norm() != edge.length {
            continue;
        }
        let v1p = if is_boundary {
            -1
        } else {
            f[f1 as usize][((e1 + 2) % 3) as usize]
        };
        let vn = v.len() as i32;

        v.push((v[v0 as usize] + v[v1 as usize]) * 0.5);
        // The original computes `0.5f * (rho[v0], rho[v1])`, i.e. 0.5 * rho[v1].
        rho.push(0.5 * rho[v1 as usize]);
        nonmanifold.push(false);
        boundary.push(is_boundary);
        v2e.push(-1);

        let f2 = if is_boundary { -1 } else { f.len() as i32 };
        if !is_boundary {
            f.push([0; 3]);
        }
        let f3 = f.len() as i32;
        f.push([0; 3]);
        e2e.resize(f.len() * 3, -1);

        f[f0 as usize] = [vn, v0p, v0];
        if !is_boundary {
            f[f1 as usize] = [vn, v0, v1p];
            f[f2 as usize] = [vn, v1p, v1];
        }
        f[f3 as usize] = [vn, v1, v0p];

        split_e2e(e2e, e0, e1, f0, f1, f2, f3, is_boundary);

        v2e[v0 as usize] = 3 * f0 + 2;
        v2e[vn as usize] = 3 * f0;
        v2e[v1 as usize] = 3 * f3 + 1;
        v2e[v0p as usize] = 3 * f0 + 1;
        if !is_boundary {
            v2e[v1p as usize] = 3 * f1 + 2;
        }

        let mut schedule = |fi: i32| {
            let face = f[fi as usize];
            for i in 0..3 {
                let a = face[i] as usize;
                let b = face[(i + 1) % 3] as usize;
                let length = (v[a] - v[b]).squared_norm();
                if needs_split(length, rho[a], rho[b]) {
                    queue.push(LengthKey {
                        length,
                        id: fi * 3 + i as i32,
                    });
                }
            }
        };
        schedule(f0);
        if !is_boundary {
            schedule(f2);
            schedule(f1);
        }
        schedule(f3);
    }
}

fn set_e2e(e2e: &mut [i32], a: i32, b: i32) {
    e2e[a as usize] = b;
    if b != -1 {
        e2e[b as usize] = a;
    }
}

/// Applies the E2E updates for splitting edge `e0` (shared by both
/// subdivision routines). The neighbour lookups happen in the same order as
/// in the original code.
#[allow(clippy::too_many_arguments)]
fn split_e2e(
    e2e: &mut [i32],
    e0: i32,
    e1: i32,
    f0: i32,
    f1: i32,
    f2: i32,
    f3: i32,
    is_boundary: bool,
) {
    let e0p = e2e[dedge_prev_3(e0) as usize];
    let e0n = e2e[dedge_next_3(e0) as usize];
    set_e2e(e2e, 3 * f0, 3 * f3 + 2);
    set_e2e(e2e, 3 * f0 + 1, e0p);
    set_e2e(e2e, 3 * f3 + 1, e0n);
    if is_boundary {
        set_e2e(e2e, 3 * f0 + 2, -1);
        set_e2e(e2e, 3 * f3, -1);
    } else {
        let e1p = e2e[dedge_prev_3(e1) as usize];
        let e1n = e2e[dedge_next_3(e1) as usize];
        set_e2e(e2e, 3 * f0 + 2, 3 * f1);
        set_e2e(e2e, 3 * f1 + 1, e1n);
        set_e2e(e2e, 3 * f1 + 2, 3 * f2);
        set_e2e(e2e, 3 * f2 + 1, e1p);
        set_e2e(e2e, 3 * f2 + 2, 3 * f3);
    }
}

#[derive(Copy, Clone, Debug, Default)]
struct FaceOrient {
    orient: i32,
    d: Vector3i,
    q: Vector3,
    n: Vector3,
}

#[derive(Copy, Clone, Debug)]
struct EdgeLink {
    id: i32,
    length: f64,
    diff: Vector2i,
}

impl EdgeLink {
    fn maxlen(&self) -> i32 {
        self.diff[0].abs().max(self.diff[1].abs())
    }
}
impl PartialEq for EdgeLink {
    fn eq(&self, o: &Self) -> bool {
        self.cmp(o) == Ordering::Equal
    }
}
impl Eq for EdgeLink {}
impl PartialOrd for EdgeLink {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for EdgeLink {
    fn cmp(&self, o: &Self) -> Ordering {
        self.maxlen().cmp(&o.maxlen()).then(o.id.cmp(&self.id))
    }
}

/// Per-vertex fields that are carried along by `subdivide_edge_diff`.
pub struct SubdivFields<'a> {
    pub n: &'a mut Vec<Vector3>,
    pub q: &'a mut Vec<Vector3>,
    pub o: &'a mut Vec<Vector3>,
    pub s: Option<&'a mut Vec<[f64; 2]>>,
}

/// Integer-grid state that is updated by `subdivide_edge_diff`.
pub struct SubdivEdges<'a> {
    pub edge_diff: &'a mut Vec<Vector2i>,
    pub edge_values: &'a mut Vec<DEdge>,
    pub face_edge_orients: &'a mut Vec<Vector3i>,
    pub face_edge_ids: &'a mut Vec<Vector3i>,
    pub sharp_edges: &'a mut Vec<i32>,
}

/// Splits triangle edges whose integer edge vector is longer than `max_len`
/// (`subdivide_edgeDiff`).
pub fn subdivide_edge_diff(
    mesh: SubdivMesh<'_>,
    fields: SubdivFields<'_>,
    edges: SubdivEdges<'_>,
    max_len: i32,
) {
    let SubdivMesh {
        f,
        v,
        v2e,
        e2e,
        boundary,
        nonmanifold,
    } = mesh;
    let SubdivFields {
        n: nn,
        q: qq,
        o: oo,
        s: mut ss,
    } = fields;
    let SubdivEdges {
        edge_diff,
        edge_values,
        face_edge_orients,
        face_edge_ids,
        sharp_edges,
    } = edges;

    let mut face_spaces: Vec<FaceOrient> = vec![FaceOrient::default(); f.len()];
    let mut queue: BinaryHeap<EdgeLink> = BinaryHeap::new();
    let mut diffs: Vec<Vector2i> = vec![Vector2i::ZERO; e2e.len()];
    for i in 0..f.len() {
        for j in 0..3 {
            diffs[i * 3 + j] = rshift90(
                edge_diff[face_edge_ids[i][j] as usize],
                face_edge_orients[i][j],
            );
        }
    }
    for i in 0..f.len() {
        let mut orient = FaceOrient {
            q: qq[f[i][0] as usize],
            n: nn[f[i][0] as usize],
            ..Default::default()
        };
        let mut orient_diff = [0i32; 3];
        for j in 0..3 {
            let final_orient = face_edge_orients[i][j];
            let eid = face_edge_ids[i][j] as usize;
            let ex = edge_values[eid].x as usize;
            let value = compat_orientation_extrinsic_index_4(qq[ex], nn[ex], orient.q, orient.n);
            let mut target_orient = (value.1 - value.0 + 4) % 4;
            if f[i][j] == edge_values[eid].y {
                target_orient = (target_orient + 2) % 4;
            }
            orient_diff[j] = (final_orient - target_orient + 4) % 4;
        }
        if orient_diff[0] == orient_diff[1] {
            orient.orient = orient_diff[0];
        } else if orient_diff[0] == orient_diff[2] {
            orient.orient = orient_diff[2];
        } else if orient_diff[1] == orient_diff[2] {
            orient.orient = orient_diff[1];
        }
        orient.d = [
            (orient_diff[0] - orient.orient + 4) % 4,
            (orient_diff[1] - orient.orient + 4) % 4,
            (orient_diff[2] - orient.orient + 4) % 4,
        ];
        face_spaces[i] = orient;
    }
    for i in 0..e2e.len() {
        let fi = i / 3;
        let v0 = f[fi][i % 3] as usize;
        let v1 = f[fi][(i + 1) % 3] as usize;
        if nonmanifold[v0] || nonmanifold[v1] {
            continue;
        }
        let length = (v[v0] - v[v1]).squared_norm();
        let diff = diffs[i];
        if diff[0].abs() > max_len || diff[1].abs() > max_len {
            let other = e2e[i];
            if other == -1 || other > i as i32 {
                queue.push(EdgeLink {
                    id: i as i32,
                    length,
                    diff,
                });
            }
        }
    }

    let analyze_orient = |f0: usize,
                          d: Vector3i,
                          f: &[[i32; 3]],
                          face_spaces: &mut [FaceOrient],
                          face_edge_orients: &mut [Vector3i],
                          face_edge_ids: &[Vector3i],
                          diffs: &[Vector2i],
                          edge_diff: &mut [Vector2i],
                          qq: &[Vector3],
                          nn: &[Vector3]| {
        for j in 0..3 {
            let mut orient = face_spaces[f0].orient + d[j];
            let vtx = f[f0][j].min(f[f0][(j + 1) % 3]);
            let value = compat_orientation_extrinsic_index_4(
                qq[vtx as usize],
                nn[vtx as usize],
                face_spaces[f0].q,
                face_spaces[f0].n,
            );
            if f[f0][j] != vtx {
                orient += 2;
            }
            face_edge_orients[f0][j] = (orient + value.1 - value.0 + 4) % 4;
        }
        face_spaces[f0].d = d;
        for j in 0..3 {
            let eid = face_edge_ids[f0][j] as usize;
            let orient = face_edge_orients[f0][j];
            edge_diff[eid] = rshift90(diffs[f0 * 3 + j], (4 - orient) % 4);
        }
    };
    let fix_orient = |f0: usize,
                      face_spaces: &mut [FaceOrient],
                      face_edge_orients: &mut [Vector3i],
                      face_edge_ids: &[Vector3i],
                      diffs: &[Vector2i],
                      edge_diff: &[Vector2i]| {
        for j in 0..3 {
            let diff = edge_diff[face_edge_ids[f0][j] as usize];
            if rshift90(diff, face_edge_orients[f0][j]) != diffs[f0 * 3 + j] {
                let mut orient = 0;
                while orient < 4 && rshift90(diff, orient) != diffs[f0 * 3 + j] {
                    orient += 1;
                }
                face_spaces[f0].d[j] =
                    (face_spaces[f0].d[j] + orient - face_edge_orients[f0][j]) % 4;
                face_edge_orients[f0][j] = orient;
            }
        }
    };

    while let Some(edge) = queue.pop() {
        let e0 = edge.id;
        let e1 = e2e[e0 as usize];
        let is_boundary = e1 == -1;
        let f0 = e0 / 3;
        let f1 = if is_boundary { -1 } else { e1 / 3 };
        let v0 = f[f0 as usize][(e0 % 3) as usize];
        let v0p = f[f0 as usize][((e0 + 2) % 3) as usize];
        let v1 = f[f0 as usize][((e0 + 1) % 3) as usize];
        if (v[v0 as usize] - v[v1 as usize]).squared_norm() != edge.length {
            continue;
        }
        if diffs[e0 as usize][0].abs() < 2 && diffs[e0 as usize][1].abs() < 2 {
            continue;
        }
        if f1 != -1 {
            face_edge_orients.push([0; 3]);
            sharp_edges.extend_from_slice(&[0, 0, 0]);
            face_edge_ids.push([0; 3]);
        }
        let v1p = if is_boundary {
            -1
        } else {
            f[f1 as usize][((e1 + 2) % 3) as usize]
        };
        let vn = v.len() as i32;

        v.push((v[v0 as usize] + v[v1 as usize]) * 0.5);
        nn.push(nn[v0 as usize]);
        qq.push(qq[v0 as usize]);
        oo.push((oo[v0 as usize] + oo[v1 as usize]) * 0.5);
        if let Some(s) = ss.as_deref_mut() {
            let s0 = s[v0 as usize];
            s.push(s0);
        }
        nonmanifold.push(false);
        boundary.push(is_boundary);
        v2e.push(-1);

        let e0f = (e0 % 3) as usize;
        let eid = face_edge_ids[f0 as usize][e0f];
        let sharp_eid = sharp_edges[e0 as usize];
        let eid01 = face_edge_ids[f0 as usize][(e0f + 1) % 3];
        let sharp_eid01 = sharp_edges[f0 as usize * 3 + (e0f + 1) % 3];
        let eid02 = face_edge_ids[f0 as usize][(e0f + 2) % 3];
        let sharp_eid02 = sharp_edges[f0 as usize * 3 + (e0f + 2) % 3];

        let eid0 = eid;
        let sharp_eid0 = sharp_eid;
        edge_values[eid0 as usize] = DEdge::new(v0, vn);

        let eid1 = edge_values.len() as i32;
        let sharp_eid1 = sharp_eid;
        edge_values.push(DEdge::new(vn, v1));
        edge_diff.push(Vector2i::ZERO);

        let eid0p = edge_values.len() as i32;
        let sharp_eid0p = 0;
        edge_values.push(DEdge::new(vn, v0p));
        edge_diff.push(Vector2i::ZERO);

        let f2 = if is_boundary { -1 } else { f.len() as i32 };
        if !is_boundary {
            f.push([0; 3]);
        }
        let f3 = f.len() as i32;
        f.push([0; 3]);
        sharp_edges.extend_from_slice(&[0, 0, 0]);
        face_edge_ids.push([0; 3]);
        face_edge_orients.push([0; 3]);
        e2e.resize(f.len() * 3, -1);
        face_spaces.resize(f.len(), FaceOrient::default());
        diffs.resize(f.len() * 3, Vector2i::ZERO);

        let d01 = diffs[e0 as usize];
        let d1p = diffs[(e0 / 3 * 3 + (e0 + 1) % 3) as usize];
        let dp0 = diffs[(e0 / 3 * 3 + (e0 + 2) % 3) as usize];
        let d0n = d01 / 2;

        let orients1 = face_spaces[f0 as usize];
        let (f0u, f3u) = (f0 as usize, f3 as usize);
        f[f0u] = [vn, v0p, v0];
        face_edge_ids[f0u] = [eid0p, eid02, eid0];
        sharp_edges[f0u * 3] = sharp_eid0p;
        sharp_edges[f0u * 3 + 1] = sharp_eid02;
        sharp_edges[f0u * 3 + 2] = sharp_eid0;
        diffs[f0u * 3] = d01 + d1p - d0n;
        diffs[f0u * 3 + 1] = dp0;
        diffs[f0u * 3 + 2] = d0n;
        let o1 = (e0 % 3) as usize;
        let o2 = if is_boundary { 0 } else { (e1 % 3) as usize };
        analyze_orient(
            f0u,
            [0, orients1.d[(o1 + 2) % 3], orients1.d[o1]],
            f,
            &mut face_spaces,
            face_edge_orients,
            face_edge_ids,
            &diffs,
            edge_diff,
            qq,
            nn,
        );

        if !is_boundary {
            let (f1u, f2u) = (f1 as usize, f2 as usize);
            let orients2 = face_spaces[f1u];
            let e1f = (e1 % 3) as usize;
            let eid11 = face_edge_ids[f1u][(e1f + 1) % 3];
            let sharp_eid11 = sharp_edges[f1u * 3 + (e1f + 1) % 3];
            let eid12 = face_edge_ids[f1u][(e1f + 2) % 3];
            let sharp_eid12 = sharp_edges[f1u * 3 + (e1f + 2) % 3];

            let ds10 = diffs[e1 as usize];
            let ds0p = diffs[(e1 / 3 * 3 + (e1 + 1) % 3) as usize];
            let dsp1 = diffs[(e1 / 3 * 3 + (e1 + 2) % 3) as usize];
            let mut orient = 0;
            while orient < 4 && rshift90(d01, orient) != ds10 {
                orient += 1;
            }
            if orient == 4 {
                orient = 0;
            }
            let dsn0 = rshift90(d0n, orient);

            f[f1u] = [vn, v0, v1p];
            let eid1p = edge_values.len() as i32;
            let sharp_eid1p = 0;
            edge_values.push(DEdge::new(vn, v1p));
            edge_diff.push(Vector2i::ZERO);

            sharp_edges[f1u * 3] = sharp_eid0;
            sharp_edges[f1u * 3 + 1] = sharp_eid11;
            sharp_edges[f1u * 3 + 2] = sharp_eid1p;
            face_edge_ids[f1u] = [eid0, eid11, eid1p];
            diffs[f1u * 3] = dsn0;
            diffs[f1u * 3 + 1] = ds0p;
            diffs[f1u * 3 + 2] = dsp1 + (ds10 - dsn0);

            analyze_orient(
                f1u,
                [orients2.d[o2], orients2.d[(o2 + 1) % 3], 0],
                f,
                &mut face_spaces,
                face_edge_orients,
                face_edge_ids,
                &diffs,
                edge_diff,
                qq,
                nn,
            );

            face_spaces[f2u] = face_spaces[f1u];
            sharp_edges[f2u * 3] = sharp_eid1p;
            sharp_edges[f2u * 3 + 1] = sharp_eid12;
            sharp_edges[f2u * 3 + 2] = sharp_eid1;
            face_edge_ids[f2u] = [eid1p, eid12, eid1];
            f[f2u] = [vn, v1p, v1];
            diffs[f2u * 3] = -dsp1 - (ds10 - dsn0);
            diffs[f2u * 3 + 1] = dsp1;
            diffs[f2u * 3 + 2] = ds10 - dsn0;

            analyze_orient(
                f2u,
                [0, orients2.d[(o2 + 2) % 3], orients2.d[o2]],
                f,
                &mut face_spaces,
                face_edge_orients,
                face_edge_ids,
                &diffs,
                edge_diff,
                qq,
                nn,
            );
        }
        face_spaces[f3u] = face_spaces[f0u];
        sharp_edges[f3u * 3] = sharp_eid1;
        sharp_edges[f3u * 3 + 1] = sharp_eid01;
        sharp_edges[f3u * 3 + 2] = sharp_eid0p;
        face_edge_ids[f3u] = [eid1, eid01, eid0p];
        f[f3u] = [vn, v1, v0p];
        diffs[f3u * 3] = d01 - d0n;
        diffs[f3u * 3 + 1] = d1p;
        diffs[f3u * 3 + 2] = d0n - (d01 + d1p);

        analyze_orient(
            f3u,
            [orients1.d[o1], orients1.d[(o1 + 1) % 3], 0],
            f,
            &mut face_spaces,
            face_edge_orients,
            face_edge_ids,
            &diffs,
            edge_diff,
            qq,
            nn,
        );

        fix_orient(
            f0u,
            &mut face_spaces,
            face_edge_orients,
            face_edge_ids,
            &diffs,
            edge_diff,
        );
        if !is_boundary {
            fix_orient(
                f1 as usize,
                &mut face_spaces,
                face_edge_orients,
                face_edge_ids,
                &diffs,
                edge_diff,
            );
            fix_orient(
                f2 as usize,
                &mut face_spaces,
                face_edge_orients,
                face_edge_ids,
                &diffs,
                edge_diff,
            );
        }
        fix_orient(
            f3u,
            &mut face_spaces,
            face_edge_orients,
            face_edge_ids,
            &diffs,
            edge_diff,
        );

        split_e2e(e2e, e0, e1, f0, f1, f2, f3, is_boundary);

        v2e[v0 as usize] = 3 * f0 + 2;
        v2e[vn as usize] = 3 * f0;
        v2e[v1 as usize] = 3 * f3 + 1;
        v2e[v0p as usize] = 3 * f0 + 1;
        if !is_boundary {
            v2e[v1p as usize] = 3 * f1 + 2;
        }

        let mut schedule = |fi: i32| {
            for i in 0..3usize {
                let d = diffs[fi as usize * 3 + i];
                if d[0].abs() > max_len || d[1].abs() > max_len {
                    let face = f[fi as usize];
                    let length =
                        (v[face[(i + 1) % 3] as usize] - v[face[i] as usize]).squared_norm();
                    queue.push(EdgeLink {
                        id: fi * 3 + i as i32,
                        length,
                        diff: d,
                    });
                }
            }
        };
        schedule(f0);
        if !is_boundary {
            schedule(f2);
            schedule(f1);
        }
        schedule(f3);
    }

    for i in 0..f.len() {
        for j in 0..3 {
            let diff = edge_diff[face_edge_ids[i][j] as usize];
            if diff[0].abs() > 1 || diff[1].abs() > 1 {
                log::warn!("wrong init {} {}!", face_edge_ids[i][j], i * 3 + j);
            }
        }
    }
}
