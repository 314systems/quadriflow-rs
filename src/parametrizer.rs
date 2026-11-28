//! Parametrizer: mesh preparation, singularities and the adaptive scale
//! estimation (`parametrizer*.cpp`).

use crate::adjacency::{AdjacentMatrix, generate_adjacency_matrix_uniform};
use crate::dedge::compute_direct_graph;
use crate::disjoint::DisjointTree;
use crate::hierarchy::Hierarchy;
use crate::io::TriMesh;
use crate::math::*;
use crate::subdivide::{SubdivMesh, subdivide};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Debug, Default)]
pub struct Parametrizer {
    // flags
    pub flag_preserve_sharp: bool,
    pub flag_preserve_boundary: bool,
    pub flag_adaptive_scale: bool,
    pub flag_aggresive_sat: bool,
    pub flag_minimum_cost_flow: bool,

    /// face id -> index (1: valence 3, 3: valence 5)
    pub singularities: BTreeMap<i32, i32>,
    pub pos_sing: BTreeMap<i32, Vector2i>,
    /// `pos_rank[f][i]`: rotation of the i-th vertex of face f so that all three
    /// vertices are in the same orientation.
    pub pos_rank: Vec<[i32; 3]>,
    /// `pos_index[f][i * 2 + dim]`: (t_ij - t_ji) of the i-th edge of face f.
    pub pos_index: Vec<[i32; 6]>,

    // input mesh
    pub v: Vec<Vector3>,
    pub n: Vec<Vector3>,
    pub nf: Vec<Vector3>,
    pub fs: Vec<[f64; 2]>,
    pub fq: Vec<Vector3>,
    pub f: Vec<[i32; 3]>,

    pub normalize_scale: f64,
    pub normalize_offset: Vector3,

    // data structures
    pub rho: Vec<f64>,
    pub v2e: Vec<i32>,
    pub e2e: Vec<i32>,
    pub boundary: Vec<bool>,
    pub non_manifold: Vec<bool>,
    pub adj: AdjacentMatrix,
    pub hierarchy: Hierarchy,

    // mesh status
    pub surface_area: f64,
    pub scale: f64,
    pub average_edge_length: f64,
    pub max_edge_length: f64,
    pub a: Vec<f64>,

    pub disjoint_tree: DisjointTree,

    pub vset: Vec<Vec<i32>>,
    pub o_compact: Vec<Vector3>,
    pub q_compact: Vec<Vector3>,
    pub n_compact: Vec<Vector3>,
    pub f_compact: Vec<Vector4i>,
    pub quad_edges: BTreeSet<(i32, i32)>,
    pub v2e_compact: Vec<i32>,
    pub e2e_compact: Vec<i32>,
    pub boundary_compact: Vec<bool>,
    pub non_manifold_compact: Vec<bool>,

    /// `sharp_edges[deid]`: whether the directed edge should be preserved
    pub sharp_edges: Vec<i32>,
    /// `allow_changes[variable_id]`: whether the variable can be changed
    pub allow_changes: Vec<i32>,
    /// integer edge vector of each undirected edge, in the Q space of
    /// `edge_values[e].x`
    pub edge_diff: Vec<Vector2i>,
    pub edge_values: Vec<DEdge>,
    /// `face_edge_ids[f][j]`: undirected edge id of the j-th edge of face f
    pub face_edge_ids: Vec<Vector3i>,
    /// rotation from edge_diff space to the face's (later: global) Q space
    pub face_edge_orients: Vec<Vector3i>,
    /// indices of the two equations of each variable, and the number of
    /// positive minus negative occurrences
    pub variables: Vec<([i32; 2], i32)>,

    pub triangle_space: Vec<Matrix23>,
}

impl Parametrizer {
    pub fn new() -> Self {
        Self::default()
    }

    /// Takes the input triangle mesh and normalizes it into [-1, 1]^3.
    pub fn load_mesh(&mut self, mesh: TriMesh) {
        self.v = mesh.vertices;
        self.f = mesh.faces;
        self.normalize_mesh();
    }

    pub fn normalize_mesh(&mut self) {
        let mut max_v = [f64::NEG_INFINITY; 3];
        let mut min_v = [f64::INFINITY; 3];
        for p in &self.v {
            for j in 0..3 {
                max_v[j] = max_v[j].max(p.get(j));
                min_v[j] = min_v[j].min(p.get(j));
            }
        }
        // Halve before adding/subtracting to avoid overflowing finite bounds.
        let scale = (max_v[0] * 0.5 - min_v[0] * 0.5)
            .max(max_v[1] * 0.5 - min_v[1] * 0.5)
            .max(max_v[2] * 0.5 - min_v[2] * 0.5);
        self.normalize_offset = Vector3::new(
            max_v[0] * 0.5 + min_v[0] * 0.5,
            max_v[1] * 0.5 + min_v[1] * 0.5,
            max_v[2] * 0.5 + min_v[2] * 0.5,
        );
        for p in self.v.iter_mut() {
            *p = (*p - self.normalize_offset) / scale;
        }
        self.normalize_scale = scale;
    }

    fn rebuild_graph(&mut self) {
        let g = compute_direct_graph::<3>(self.v.len(), &self.f);
        self.v2e = g.v2e;
        self.e2e = g.e2e;
        self.boundary = g.boundary;
        self.non_manifold = g.non_manifold;
    }

    pub fn initialize(&mut self, faces: i32) {
        self.compute_mesh_status();
        self.rho = vec![1.0; self.v.len()];
        self.scale = if faces <= 0 {
            (self.surface_area / self.v.len() as f64).sqrt()
        } else {
            (self.surface_area / faces as f64).sqrt()
        };
        let target_len = (self.scale / 2.0).min(self.average_edge_length * 2.0);
        if target_len < self.max_edge_length {
            self.rebuild_graph();
            subdivide(
                SubdivMesh {
                    f: &mut self.f,
                    v: &mut self.v,
                    v2e: &mut self.v2e,
                    e2e: &mut self.e2e,
                    boundary: &mut self.boundary,
                    nonmanifold: &mut self.non_manifold,
                },
                &mut self.rho,
                target_len,
            );
        }
        self.rebuild_graph();
        self.adj = generate_adjacency_matrix_uniform(&self.f, &self.v2e, &self.e2e);

        for _ in 0..5 {
            let mut r = self.rho.clone();
            for i in 0..self.rho.len() {
                for link in &self.adj[i] {
                    r[i] = r[i].min(self.rho[link.id as usize]);
                }
            }
            self.rho = r;
        }
        self.compute_sharp_edges();
        self.compute_smooth_normal();
        self.compute_vertex_area();

        if self.flag_adaptive_scale {
            self.compute_inverse_affine();
        }

        let h = &mut self.hierarchy;
        h.a[0] = std::mem::take(&mut self.a);
        h.adj[0] = std::mem::take(&mut self.adj);
        h.n[0] = std::mem::take(&mut self.n);
        h.v[0] = std::mem::take(&mut self.v);
        h.e2e = std::mem::take(&mut self.e2e);
        h.f = std::mem::take(&mut self.f);
        h.initialize(self.scale, self.flag_adaptive_scale);
    }

    pub fn compute_mesh_status(&mut self) {
        self.surface_area = 0.0;
        self.average_edge_length = 0.0;
        self.max_edge_length = 0.0;
        for face in &self.f {
            let v = [
                self.v[face[0] as usize],
                self.v[face[1] as usize],
                self.v[face[2] as usize],
            ];
            let area = 0.5 * (v[1] - v[0]).cross(v[2] - v[0]).norm();
            self.surface_area += area;
            for i in 0..3 {
                let len = (v[(i + 1) % 3] - v[i]).norm();
                self.average_edge_length += len;
                if len > self.max_edge_length {
                    self.max_edge_length = len;
                }
            }
        }
        self.average_edge_length /= (self.f.len() * 3) as f64;
    }

    pub fn compute_sharp_edges(&mut self) {
        self.sharp_edges = vec![0; self.f.len() * 3];
        if self.flag_preserve_boundary {
            for i in 0..self.sharp_edges.len() {
                if self.e2e[i] == -1 {
                    self.sharp_edges[i] = 1;
                }
            }
        }
        if !self.flag_preserve_sharp {
            return;
        }
        let face_normals: Vec<Vector3> = self
            .f
            .iter()
            .map(|f| {
                let p1 = self.v[f[0] as usize];
                let p2 = self.v[f[1] as usize];
                let p3 = self.v[f[2] as usize];
                (p2 - p1).cross(p3 - p1).normalized()
            })
            .collect();
        let cos_thres = (60.0f64 / 180.0 * PI).cos();
        for i in 0..self.sharp_edges.len() {
            let re = self.e2e[i];
            if re == -1 {
                continue;
            }
            let n1 = face_normals[i / 3];
            let n2 = face_normals[re as usize / 3];
            if n1.dot(n2) < cos_thres {
                self.sharp_edges[i] = 1;
            }
        }
    }

    pub fn compute_smooth_normal(&mut self) {
        let v = &self.v;
        let f = &self.f;
        self.nf = f
            .iter()
            .map(|face| {
                let v0 = v[face[0] as usize];
                let v1 = v[face[1] as usize];
                let v2 = v[face[2] as usize];
                let n = (v1 - v0).cross(v2 - v0);
                let norm = n.norm();
                if norm < RCPOVERFLOW {
                    Vector3::UNIT_X
                } else {
                    n / norm
                }
            })
            .collect();

        let mut normals = vec![Vector3::UNIT_X; v.len()];
        for i in 0..self.v2e.len() {
            let mut edge = self.v2e[i];
            if self.non_manifold[i] || edge == -1 {
                normals[i] = Vector3::UNIT_X;
                continue;
            }
            let mut stop = edge;
            loop {
                if self.sharp_edges[edge as usize] != 0 {
                    break;
                }
                edge = self.e2e[edge as usize];
                if edge != -1 {
                    edge = dedge_next_3(edge);
                }
                if edge == stop || edge == -1 {
                    break;
                }
            }
            if edge == -1 {
                edge = stop;
            } else {
                stop = edge;
            }
            let mut normal = Vector3::ZERO;
            loop {
                let idx = (edge % 3) as usize;
                let fi = (edge / 3) as usize;
                let d0 = v[f[fi][(idx + 1) % 3] as usize] - v[i];
                let d1 = v[f[fi][(idx + 2) % 3] as usize] - v[i];
                let angle = fast_acos(d0.dot(d1) / (d0.squared_norm() * d1.squared_norm()).sqrt());
                if angle.is_finite() {
                    normal += self.nf[fi] * angle;
                }
                let opp = self.e2e[edge as usize];
                if opp == -1 {
                    break;
                }
                edge = dedge_next_3(opp);
                if self.sharp_edges[edge as usize] != 0 {
                    break;
                }
                if edge == stop {
                    break;
                }
            }
            let norm = normal.norm();
            normals[i] = if norm > RCPOVERFLOW {
                normal / norm
            } else {
                Vector3::UNIT_X
            };
        }
        self.n = normals;
    }

    pub fn compute_vertex_area(&mut self) {
        let v = &self.v;
        let f = &self.f;
        let mut a = vec![0.0; v.len()];
        for i in 0..self.v2e.len() {
            let mut edge = self.v2e[i];
            let stop = edge;
            if self.non_manifold[i] || edge == -1 {
                continue;
            }
            let mut vertex_area = 0.0;
            loop {
                let ep = dedge_prev_3(edge);
                let en = dedge_next_3(edge);
                let vv = v[f[(edge / 3) as usize][(edge % 3) as usize] as usize];
                let vn = v[f[(en / 3) as usize][(en % 3) as usize] as usize];
                let vp = v[f[(ep / 3) as usize][(ep % 3) as usize] as usize];
                // `1.0f / 3.0f` in the original: single precision
                let face_center = (vv + vp + vn) * (1.0f32 / 3.0f32) as f64;
                let prev = (vv + vp) * 0.5;
                let next = (vv + vn) * 0.5;
                vertex_area += 0.5
                    * ((vv - prev).cross(vv - face_center).norm()
                        + (vv - next).cross(vv - face_center).norm());
                let opp = self.e2e[edge as usize];
                if opp == -1 {
                    break;
                }
                edge = dedge_next_3(opp);
                if edge == stop {
                    break;
                }
            }
            a[i] = vertex_area;
        }
        self.a = a;
    }

    pub fn compute_inverse_affine(&mut self) {
        if !self.flag_adaptive_scale {
            return;
        }
        self.triangle_space = self
            .f
            .iter()
            .enumerate()
            .map(|(i, face)| {
                let p = Matrix3::from_cols(
                    self.v[face[1] as usize] - self.v[face[0] as usize],
                    self.v[face[2] as usize] - self.v[face[0] as usize],
                    self.nf[i],
                );
                let q = p.inverse();
                Matrix23 {
                    rows: [
                        Vector3::new(q.at(0, 0), q.at(0, 1), q.at(0, 2)),
                        Vector3::new(q.at(1, 0), q.at(1, 1), q.at(1, 2)),
                    ],
                }
            })
            .collect();
    }

    pub fn compute_orientation_singularities(&mut self) {
        let h = &mut self.hierarchy;
        let n = &h.n[0];
        let q = &mut h.q[0];
        self.singularities.clear();
        for (fi, face) in h.f.iter().enumerate() {
            let mut index = 0;
            for k in 0..3 {
                let i = face[k] as usize;
                let j = face[if k == 2 { 0 } else { k + 1 }] as usize;
                let value = compat_orientation_extrinsic_index_4(q[i], n[i], q[j], n[j]);
                index += value.1 - value.0;
            }
            let index_mod = modulo(index, 4);
            if index_mod == 1 || index_mod == 3 {
                if !(0..4).contains(&index) {
                    let v0 = face[0] as usize;
                    q[v0] = -q[v0];
                }
                self.singularities.insert(fi as i32, index_mod);
            }
        }
    }

    pub fn compute_position_singularities(&mut self) {
        let h = &self.hierarchy;
        let (v, n, q, o, s) = (&h.v[0], &h.n[0], &h.q[0], &h.o[0], &h.s[0]);
        self.pos_sing.clear();
        self.pos_rank = vec![[0; 3]; h.f.len()];
        self.pos_index = vec![[0; 6]; h.f.len()];
        let adaptive = self.flag_adaptive_scale;
        // Scale of vertex `id` in the frame rotated by `rank` quarter turns.
        let face_scale = |id: usize, rank: i32| {
            let (mut x, mut y) = (h.scale, h.scale);
            if adaptive {
                x *= s[id][0];
                y *= s[id][1];
                if rank % 2 != 0 {
                    std::mem::swap(&mut x, &mut y);
                }
            }
            Scale::new(x, y)
        };
        for (fi, face) in h.f.iter().enumerate() {
            let mut index = Vector2i::ZERO;
            let ids = [face[0] as usize, face[1] as usize, face[2] as usize];
            let mut qv = [
                q[ids[0]].normalized(),
                q[ids[1]].normalized(),
                q[ids[2]].normalized(),
            ];
            let nv = [n[ids[0]], n[ids[1]], n[ids[2]]];
            let ov = [o[ids[0]], o[ids[1]], o[ids[2]]];
            let vv = [v[ids[0]], v[ids[1]], v[ids[2]]];

            let mut best = [0i32; 3];
            let mut best_dp = f64::NEG_INFINITY;
            for i in 0..4 {
                let v0 = rotate90_by(qv[0], nv[0], i);
                for j in 0..4 {
                    let v1 = rotate90_by(qv[1], nv[1], j);
                    for k in 0..4 {
                        let v2 = rotate90_by(qv[2], nv[2], k);
                        let dp = v0.dot(v1).min(v1.dot(v2)).min(v2.dot(v0));
                        if dp > best_dp {
                            best_dp = dp;
                            best = [i, j, k];
                        }
                    }
                }
            }
            self.pos_rank[fi] = best;
            for k in 0..3 {
                qv[k] = rotate90_by(qv[k], nv[k], best[k]);
            }
            for k in 0..3 {
                let kn = if k == 2 { 0 } else { k + 1 };
                let value = compat_position_extrinsic_index_4(
                    vv[k],
                    nv[k],
                    qv[k],
                    ov[k],
                    vv[kn],
                    nv[kn],
                    qv[kn],
                    ov[kn],
                    face_scale(ids[k], best[k]),
                    face_scale(ids[kn], best[kn]),
                );
                let diff = value.0 - value.1;
                index += diff;
                self.pos_index[fi][k * 2] = diff[0];
                self.pos_index[fi][k * 2 + 1] = diff[1];
            }
            if !index.is_zero() {
                self.pos_sing.insert(fi as i32, rshift90(index, best[0]));
            }
        }
    }

    /// Estimates the curvature-dependent scale change (`EstimateSlope`).
    pub fn estimate_slope(&mut self) {
        let h = &mut self.hierarchy;
        let mf = &h.f;
        let mq = &h.q[0];
        let mn = &h.n[0];
        let mv = &h.v[0];
        let nf = &self.nf;
        let nfaces = mf.len();
        let mut fq = vec![Vector3::ZERO; nfaces];
        let mut fs = vec![[0.0f64; 2]; nfaces];
        for i in 0..nfaces {
            let n = nf[i];
            let ids = mf[i];
            let q_1n = rotate_vector_into_plane(mq[ids[0] as usize], mn[ids[0] as usize], n);
            let q_2n = rotate_vector_into_plane(mq[ids[1] as usize], mn[ids[1] as usize], n);
            let q_3n = rotate_vector_into_plane(mq[ids[2] as usize], mn[ids[2] as usize], n);
            let p = compat_orientation_extrinsic_4(q_1n, n, q_2n, n);
            let q = (p.0 + p.1).normalized();
            let p = compat_orientation_extrinsic_4(q, n, q_3n, n);
            let mut q = p.0 * 2.0 + p.1;
            q -= n * q.dot(n);
            fq[i] = q.normalized();
        }
        let ctx = TravelContext {
            e2e: &h.e2e,
            v: mv,
            f: mf,
            nf,
            qf: &fq,
            qv: mq,
            nv: mn,
            triangle_space: &self.triangle_space,
        };
        for i in 0..nfaces {
            let step = h.scale;
            let n = nf[i];
            let ids = mf[i];
            let p = (mv[ids[0] as usize] + mv[ids[1] as usize] + mv[ids[2] as usize]) * (1.0 / 3.0);
            let q_x = fq[i];
            let q_y = n.cross(q_x);
            let mut q_xl = -q_x;
            let mut q_xr = q_x;
            let mut q_yl = -q_y;
            let mut q_yr = q_y;
            let mut q_yl_unfold = q_y;
            let mut q_yr_unfold = q_y;
            let mut q_xl_unfold = q_x;
            let mut q_xr_unfold = q_x;
            ctx.travel_field(p, &mut q_xl, step, i, &mut q_yl_unfold);
            ctx.travel_field(p, &mut q_xr, step, i, &mut q_yr_unfold);
            ctx.travel_field(p, &mut q_yl, step, i, &mut q_xl_unfold);
            ctx.travel_field(p, &mut q_yr, step, i, &mut q_xr_unfold);
            let dsx = (q_yr_unfold - q_yl_unfold).dot(q_x) / (2.0 * step);
            let dsy = (q_xr_unfold - q_xl_unfold).dot(q_y) / (2.0 * step);
            fs[i] = [dsx, dsy];
        }

        let mut areas = vec![0.0f64; mv.len()];
        let k0 = &mut h.k[0];
        for i in 0..nfaces {
            let ids = mf[i];
            let p1 = mv[ids[1] as usize] - mv[ids[0] as usize];
            let p2 = mv[ids[2] as usize] - mv[ids[0] as usize];
            let area = p1.cross(p2).norm();
            for j in 0..3 {
                let vj = ids[j] as usize;
                let index = compat_orientation_extrinsic_index_4(fq[i], nf[i], mq[vj], mn[vj]);
                let (mut scale_x, mut scale_y) = (fs[i][0], fs[i][1]);
                if index.0 != index.1 % 2 {
                    std::mem::swap(&mut scale_x, &mut scale_y);
                }
                if index.1 >= 2 {
                    scale_x = -scale_x;
                    scale_y = -scale_y;
                }
                k0[vj][0] += area * scale_x;
                k0[vj][1] += area * scale_y;
                areas[vj] += area;
            }
        }
        for i in 0..mv.len() {
            if areas[i] != 0.0 {
                k0[i][0] /= areas[i];
                k0[i][1] /= areas[i];
            }
        }
        for l in 0..h.k.len().saturating_sub(1) {
            let (lower, upper) = h.k.split_at_mut(l + 1);
            let k = &lower[l];
            let k_next = &mut upper[0];
            for (i, up) in h.to_upper[l].iter().enumerate() {
                let mut k0 = k[up[0] as usize];
                if up[1] != -1 {
                    let k1 = k[up[1] as usize];
                    k0 = [0.5 * (k0[0] + k1[0]), 0.5 * (k0[1] + k1[1])];
                }
                k_next[i] = k0;
            }
        }
        self.fq = fq;
        self.fs = fs;
    }

    /// Adds boundary edges as orientation/position constraints (`-boundary`).
    pub fn add_boundary_constraints(&mut self) {
        let h = &mut self.hierarchy;
        h.clear_constraints();
        for i in 0..3 * h.f.len() {
            if h.e2e[i] == -1 {
                let i0 = h.f[i / 3][i % 3] as usize;
                let i1 = h.f[i / 3][(i + 1) % 3] as usize;
                let p0 = h.v[0][i0];
                let p1 = h.v[0][i1];
                let mut edge = p1 - p0;
                if edge.squared_norm() > 0.0 {
                    edge.normalize();
                    h.co[0][i0] = p0;
                    h.co[0][i1] = p1;
                    h.cq[0][i0] = edge;
                    h.cq[0][i1] = edge;
                    h.cqw[0][i0] = 1.0;
                    h.cqw[0][i1] = 1.0;
                    h.cow[0][i0] = 1.0;
                    h.cow[0][i1] = 1.0;
                }
            }
        }
        h.propagate_constraints();
    }
}

struct TravelContext<'a> {
    e2e: &'a [i32],
    v: &'a [Vector3],
    f: &'a [[i32; 3]],
    nf: &'a [Vector3],
    qf: &'a [Vector3],
    qv: &'a [Vector3],
    nv: &'a [Vector3],
    triangle_space: &'a [Matrix23],
}

impl TravelContext<'_> {
    fn face_q_from_vertices(&self, f: usize, tx: f64, ty: f64) -> Vector3 {
        let n = self.nf[f];
        let ids = self.f[f];
        let q_1n = rotate_vector_into_plane(self.qv[ids[0] as usize], self.nv[ids[0] as usize], n);
        let q_2n = rotate_vector_into_plane(self.qv[ids[1] as usize], self.nv[ids[1] as usize], n);
        let q_3n = rotate_vector_into_plane(self.qv[ids[2] as usize], self.nv[ids[2] as usize], n);
        let orient = compat_orientation_extrinsic_4(q_1n, n, q_2n, n);
        let q = (orient.0 * tx + orient.1 * ty).normalized();
        let orient = compat_orientation_extrinsic_4(q, n, q_3n, n);
        (orient.0 * (tx + ty) + orient.1 * (1.0 - tx - ty)).normalized()
    }

    fn best_q_from_given_q(n: Vector3, q: Vector3, given_q: Vector3) -> Vector3 {
        let q_1 = n.cross(q);
        let t1 = q.dot(given_q);
        let t2 = q_1.dot(given_q);
        if t1.abs() > t2.abs() {
            if t1 > 0.0 { q } else { -q }
        } else if t2 > 0.0 {
            q_1
        } else {
            -q_1
        }
    }

    /// Walks a geodesic-like path of length `len` from `p` in direction `pt`
    /// starting at face `f`, transporting `dir_unfold` (`TravelField`).
    fn travel_field(
        &self,
        p: Vector3,
        pt: &mut Vector3,
        len: f64,
        f: usize,
        dir_unfold: &mut Vector3,
    ) -> Vector3 {
        let mut p = p;
        let mut f = f;
        let mut len = len;
        let n0 = self.nf[f];
        *pt = (*pt - n0 * pt.dot(n0)).normalized();
        let mut prev_id: i32 = -1;
        let mut ns: Vec<Vector3> = Vec::new();
        let mut guard = 0;
        while len > 0.0 {
            guard += 1;
            if guard > 100_000 {
                break;
            }
            let ids = self.f[f];
            let base = self.v[ids[0] as usize];
            let t1 = self.v[ids[1] as usize] - base;
            let t2 = self.v[ids[2] as usize] - base;
            ns.push(self.nf[f]);
            let edge_id = (f * 3) as i32;
            let mut max_len = 1e30;
            let mut found = false;
            let mut next_id = -1;
            let mut next_f: i32 = -1;
            let t = self.triangle_space[f];
            let coord = t.mul_vec(p - base);
            let dirs = t.mul_vec(*pt);
            let lens = [
                -coord.y / dirs.y,
                (1.0 - coord.x - coord.y) / (dirs.x + dirs.y),
                -coord.x / dirs.x,
            ];
            for (fid, &l) in lens.iter().enumerate() {
                if fid as i32 + edge_id == prev_id {
                    continue;
                }
                if l >= 0.0 && l < max_len {
                    max_len = l;
                    next_id = self.e2e[(edge_id + fid as i32) as usize];
                    next_f = next_id;
                    if next_f != -1 {
                        next_f /= 3;
                    }
                    found = true;
                }
            }
            let mut w1 = coord.x + dirs.x * max_len;
            let mut w2 = coord.y + dirs.y * max_len;
            if w1 < 0.0 {
                w1 = 0.0;
            }
            if w2 < 0.0 {
                w2 = 0.0;
            }
            if w1 + w2 > 1.0 {
                let w = w1 + w2;
                w1 /= w;
                w2 /= w;
            }
            if !found {
                break;
            }
            let finish = |dir_unfold: &mut Vector3| {
                let ideal_q = self.face_q_from_vertices(f, w1, w2);
                *dir_unfold = Self::best_q_from_given_q(self.nf[f], ideal_q, *dir_unfold);
                for i in (1..ns.len()).rev() {
                    *dir_unfold = rotate_vector_into_plane(*dir_unfold, ns[i], ns[i - 1]);
                }
            };
            if max_len >= len {
                finish(dir_unfold);
                return p + *pt * len;
            }
            p = base + t1 * w1 + t2 * w2;
            len -= max_len;
            if next_f == -1 {
                finish(dir_unfold);
                return p;
            }
            let nfu = next_f as usize;
            *pt = rotate_vector_into_plane(*pt, self.nf[f], self.nf[nfu]);
            *dir_unfold = Self::best_q_from_given_q(self.nf[nfu], self.qf[nfu], *dir_unfold);
            f = nfu;
            prev_id = next_id;
        }
        p
    }
}
