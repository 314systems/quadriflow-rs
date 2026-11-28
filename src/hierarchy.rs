//! Multi-resolution vertex hierarchy and integer edge hierarchy
//! (`hierarchy.cpp`).

use crate::adjacency::{AdjacentMatrix, Link};
use crate::localsat::solve_sat_problem;
use crate::math::*;
use rayon::prelude::*;
use rustc_hash::FxHashMap;
use std::collections::{BTreeMap, VecDeque};

pub const MAX_DEPTH: usize = 25;

#[derive(Clone, Debug)]
pub struct Hierarchy {
    pub scale: f64,
    pub rng_seed: u64,

    /// Faces of the finest level.
    pub f: Vec<[i32; 3]>,
    /// Opposite directed edges of the finest level.
    pub e2e: Vec<i32>,
    pub adj: Vec<AdjacentMatrix>,
    pub v: Vec<Vec<Vector3>>,
    pub n: Vec<Vec<Vector3>>,
    pub a: Vec<Vec<f64>>,
    pub phases: Vec<Vec<Vec<i32>>>,
    pub q: Vec<Vec<Vector3>>,
    pub o: Vec<Vec<Vector3>>,
    pub to_lower: Vec<Vec<i32>>,
    /// `to_upper[h][i]`: the (up to two) vertices of level `h` merged into
    /// vertex `i` of level `h + 1`.
    pub to_upper: Vec<Vec<[i32; 2]>>,
    pub s: Vec<Vec<[f64; 2]>>,
    pub k: Vec<Vec<[f64; 2]>>,

    // constraints
    pub cq: Vec<Vec<Vector3>>,
    pub co: Vec<Vec<Vector3>>,
    pub cqw: Vec<Vec<f64>>,
    pub cow: Vec<Vec<f64>>,

    pub with_scale: bool,

    // integer edge hierarchy (fine to coarse)
    pub to_upper_faces: Vec<Vec<i32>>,
    pub sing: Vec<Vec<i32>>,
    pub to_upper_edges: Vec<Vec<i32>>,
    pub to_upper_orients: Vec<Vec<i32>>,
    /// face_edgeOrients per level
    pub fq: Vec<Vec<Vector3i>>,
    /// face_edgeIds per level
    pub f2e: Vec<Vec<Vector3i>>,
    /// undirected edge to faces per level
    pub e2f: Vec<Vec<[i32; 2]>>,
    pub allow_changes: Vec<Vec<i32>>,
    pub edge_diff: Vec<Vec<Vector2i>>,
}

impl Default for Hierarchy {
    fn default() -> Self {
        Self {
            scale: 0.0,
            rng_seed: 0,
            f: Vec::new(),
            e2e: Vec::new(),
            adj: vec![Vec::new(); MAX_DEPTH + 1],
            v: vec![Vec::new(); MAX_DEPTH + 1],
            n: vec![Vec::new(); MAX_DEPTH + 1],
            a: vec![Vec::new(); MAX_DEPTH + 1],
            phases: vec![Vec::new(); MAX_DEPTH + 1],
            to_lower: vec![Vec::new(); MAX_DEPTH],
            to_upper: vec![Vec::new(); MAX_DEPTH],
            q: Vec::new(),
            o: Vec::new(),
            s: Vec::new(),
            k: Vec::new(),
            cq: Vec::new(),
            co: Vec::new(),
            cqw: Vec::new(),
            cow: Vec::new(),
            with_scale: false,
            to_upper_faces: Vec::new(),
            sing: Vec::new(),
            to_upper_edges: Vec::new(),
            to_upper_orients: Vec::new(),
            fq: Vec::new(),
            f2e: Vec::new(),
            e2f: Vec::new(),
            allow_changes: Vec::new(),
            edge_diff: Vec::new(),
        }
    }
}

impl Hierarchy {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn initialize(&mut self, scale: f64, with_scale: bool) {
        self.with_scale = with_scale;
        self.phases[0] = generate_graph_coloring_deterministic(&self.adj[0], self.v[0].len());

        for i in 0..MAX_DEPTH {
            let (v_p, n_p, a_p, to_upper, to_lower, adj_p) =
                downsample_graph(&self.adj[i], &self.v[i], &self.n[i], &self.a[i]);
            self.v[i + 1] = v_p;
            self.n[i + 1] = n_p;
            self.a[i + 1] = a_p;
            self.to_upper[i] = to_upper;
            self.to_lower[i] = to_lower;
            self.adj[i + 1] = adj_p;
            self.phases[i + 1] =
                generate_graph_coloring_deterministic(&self.adj[i + 1], self.v[i + 1].len());
            if self.v[i + 1].len() == 1 {
                self.adj.truncate(i + 2);
                self.v.truncate(i + 2);
                self.n.truncate(i + 2);
                self.a.truncate(i + 2);
                self.phases.truncate(i + 2);
                self.to_upper.truncate(i + 1);
                self.to_lower.truncate(i + 1);
                break;
            }
        }
        let levels = self.v.len();
        self.q = vec![Vec::new(); levels];
        self.o = vec![Vec::new(); levels];
        self.s = vec![Vec::new(); levels];
        self.k = vec![Vec::new(); levels];
        self.co = vec![Vec::new(); levels];
        self.cow = vec![Vec::new(); levels];
        self.cq = vec![Vec::new(); levels];
        self.cqw = vec![Vec::new(); levels];

        let mut rng = Pcg32::new(self.rng_seed, 1);
        self.scale = scale;
        for i in 0..levels {
            let nv = self.n[i].len();
            self.q[i] = vec![Vector3::ZERO; nv];
            self.o[i] = vec![Vector3::ZERO; nv];
            self.s[i] = vec![[1.0, 1.0]; nv];
            self.k[i] = vec![[0.0, 0.0]; nv];
            for j in 0..nv {
                let (s, t) = coordinate_system(self.n[i][j]);
                let angle = rng.next_f64() * 2.0 * PI;
                let x = rng.next_f64() * 2.0 - 1.0;
                let y = rng.next_f64() * 2.0 - 1.0;
                self.q[i][j] = s * angle.cos() + t * angle.sin();
                self.o[i][j] = self.v[i][j] + (s * x + t * y) * scale;
            }
        }
    }

    pub fn clear_constraints(&mut self) {
        let levels = self.v.len();
        for i in 0..levels {
            let size = self.v[i].len();
            self.cq[i] = vec![Vector3::ZERO; size];
            self.co[i] = vec![Vector3::ZERO; size];
            self.cqw[i] = vec![0.0; size];
            self.cow[i] = vec![0.0; size];
        }
    }

    pub fn propagate_constraints(&mut self) {
        let levels = self.v.len();
        if levels == 0 {
            return;
        }
        for l in 0..levels - 1 {
            for i in 0..self.v[l + 1].len() {
                let upper = self.to_upper[l][i];
                let (u0, u1) = (upper[0] as usize, upper[1]);
                let cqw_l = &self.cqw[l];
                let cow_l = &self.cow[l];
                let cq_l = &self.cq[l];
                let co_l = &self.co[l];
                let mut cq = Vector3::ZERO;
                let mut co = Vector3::ZERO;
                let mut cqw = 0.0f64;
                let mut cow = 0.0f64;

                let has_cq0 = cqw_l[u0] != 0.0;
                let has_cq1 = u1 != -1 && cqw_l[u1 as usize] != 0.0;
                let has_co0 = cow_l[u0] != 0.0;
                let has_co1 = u1 != -1 && cow_l[u1 as usize] != 0.0;

                if has_cq0 && !has_cq1 {
                    cq = cq_l[u0];
                    cqw = cqw_l[u0];
                } else if has_cq1 && !has_cq0 {
                    cq = cq_l[u1 as usize];
                    cqw = cqw_l[u1 as usize];
                } else if has_cq1 && has_cq0 {
                    let u1 = u1 as usize;
                    // The original passes the constraint direction as the normal as well.
                    let r = compat_orientation_extrinsic_4(cq_l[u0], cq_l[u0], cq_l[u1], cq_l[u1]);
                    cq = r.0 * cqw_l[u0] + r.1 * cqw_l[u1];
                    cqw = cqw_l[u0] + cqw_l[u1];
                }
                if !cq.is_zero() {
                    let n = self.n[l + 1][i];
                    cq -= n * n.dot(cq);
                    if cq.squared_norm() > RCPOVERFLOW {
                        cq.normalize();
                    }
                }

                if has_co0 && !has_co1 {
                    co = co_l[u0];
                    cow = cow_l[u0];
                } else if has_co1 && !has_co0 {
                    co = co_l[u1 as usize];
                    cow = cow_l[u1 as usize];
                } else if has_co1 && has_co0 {
                    let u1 = u1 as usize;
                    let scale = Scale::uniform(self.scale);
                    let r = compat_position_extrinsic_4(
                        self.v[l][u0],
                        self.n[l][u0],
                        cq_l[u0],
                        co_l[u0],
                        self.v[l][u1],
                        self.n[l][u1],
                        cq_l[u1],
                        co_l[u1],
                        scale,
                        scale,
                    );
                    cow = cow_l[u0] + cow_l[u1];
                    co = (r.0 * cow_l[u0] + r.1 * cow_l[u1]) / cow;
                }
                if cow > 0.0 {
                    let n = self.n[l + 1][i];
                    let v = self.v[l + 1][i];
                    co -= n * n.dot(co - v);
                }
                if cqw > 0.0 {
                    cqw = 1.0;
                }
                if cow > 0.0 {
                    cow = 1.0;
                }
                self.cqw[l + 1][i] = cqw;
                self.cow[l + 1][i] = cow;
                self.cq[l + 1][i] = cq;
                self.co[l + 1][i] = co;
            }
        }
    }

    /// Moves the finest level of the edge hierarchy back to the caller.
    pub fn update_graph_value(&mut self) -> (Vec<Vector3i>, Vec<Vector3i>, Vec<Vector2i>) {
        (
            std::mem::take(&mut self.fq[0]),
            std::mem::take(&mut self.f2e[0]),
            std::mem::take(&mut self.edge_diff[0]),
        )
    }

    /// Builds the integer edge hierarchy (`DownsampleEdgeGraph`). `level == -1`
    /// means "as many levels as possible".
    pub fn downsample_edge_graph(
        &mut self,
        fq: Vec<Vector3i>,
        f2e: Vec<Vector3i>,
        edge_diff: Vec<Vector2i>,
        allow_changes: &[i32],
        level: i32,
    ) {
        let mut e2f: Vec<[i32; 2]> = vec![[-1, -1]; edge_diff.len()];
        for (i, fe) in f2e.iter().enumerate() {
            for &e in fe {
                let e = e as usize;
                if e2f[e][0] == -1 {
                    e2f[e][0] = i as i32;
                } else {
                    e2f[e][1] = i as i32;
                }
            }
        }
        let mut levels = if level == -1 { 100 } else { level as usize };
        self.fq = vec![Vec::new(); levels];
        self.f2e = vec![Vec::new(); levels];
        self.e2f = vec![Vec::new(); levels];
        self.edge_diff = vec![Vec::new(); levels];
        self.allow_changes = vec![Vec::new(); levels];
        self.sing = vec![Vec::new(); levels];
        self.to_upper_edges = vec![Vec::new(); levels.saturating_sub(1)];
        self.to_upper_orients = vec![Vec::new(); levels.saturating_sub(1)];
        for i in 0..fq.len() {
            let mut diff = Vector2i::ZERO;
            for j in 0..3 {
                diff += rshift90(edge_diff[f2e[i][j] as usize], fq[i][j]);
            }
            if !diff.is_zero() {
                self.sing[0].push(i as i32);
            }
        }
        self.allow_changes[0] = allow_changes.to_vec();
        self.fq[0] = fq;
        self.f2e[0] = f2e;
        self.e2f[0] = e2f;
        self.edge_diff[0] = edge_diff;

        let mut l = 0;
        while l + 1 < levels {
            let fq = &self.fq[l];
            let e2f = &self.e2f[l];
            let f2e = &self.f2e[l];
            let allow = &self.allow_changes[l];
            let edge_diff = &self.edge_diff[l];
            let sing = &self.sing[l];

            let mut fixed_faces = vec![0i32; f2e.len()];
            for &s in sing {
                fixed_faces[s as usize] = 1;
            }
            let ff = |fixed_faces: &[i32], f: i32| -> i32 {
                if f < 0 { 0 } else { fixed_faces[f as usize] }
            };

            let mut to_upper = vec![-1i32; e2f.len()];
            let mut to_upper_orients = vec![0i32; e2f.len()];

            let mut n_e2f: Vec<[i32; 2]> = Vec::new();
            let mut n_f2e: Vec<Vector3i> = Vec::new();
            let mut n_fq: Vec<Vector3i> = Vec::new();
            let mut n_sing: Vec<i32> = Vec::new();

            for i in 0..e2f.len() {
                if !edge_diff[i].is_zero() {
                    continue;
                }
                if (e2f[i][0] >= 0 && fixed_faces[e2f[i][0] as usize] != 0)
                    || (e2f[i][1] >= 0 && fixed_faces[e2f[i][1] as usize] != 0)
                {
                    continue;
                }
                for j in 0..2 {
                    let f = e2f[i][j];
                    if f < 0 {
                        continue;
                    }
                    for k in 0..3 {
                        let neighbor_e = f2e[f as usize][k] as usize;
                        for m in 0..2 {
                            let neighbor_f = e2f[neighbor_e][m];
                            if neighbor_f < 0 {
                                continue;
                            }
                            if fixed_faces[neighbor_f as usize] == 0 {
                                fixed_faces[neighbor_f as usize] = 1;
                            }
                        }
                    }
                }
                if e2f[i][0] >= 0 {
                    fixed_faces[e2f[i][0] as usize] = 2;
                }
                if e2f[i][1] >= 0 {
                    fixed_faces[e2f[i][1] as usize] = 2;
                }
                to_upper[i] = -2;
            }
            for i in 0..e2f.len() {
                if to_upper[i] == -2 {
                    continue;
                }
                if (e2f[i][0] < 0 || fixed_faces[e2f[i][0] as usize] == 2)
                    && (e2f[i][1] < 0 || fixed_faces[e2f[i][1] as usize] == 2)
                {
                    to_upper[i] = -3;
                }
            }
            let mut num_e: i32 = 0;
            for i in 0..to_upper.len() {
                if to_upper[i] != -1 {
                    continue;
                }
                if (e2f[i][0] < 0 || fixed_faces[e2f[i][0] as usize] < 2)
                    && (e2f[i][1] < 0 || fixed_faces[e2f[i][1] as usize] < 2)
                {
                    n_e2f.push(e2f[i]);
                    to_upper_orients[i] = 0;
                    to_upper[i] = num_e;
                    num_e += 1;
                    continue;
                }
                let f0 = if e2f[i][1] < 0 || ff(&fixed_faces, e2f[i][0]) < 2 {
                    e2f[i][0]
                } else {
                    e2f[i][1]
                };
                let mut e = i;
                let mut f = f0;
                let mut paths: Vec<(usize, i32)> = vec![(i, 0)];
                loop {
                    if e2f[e][0] == f {
                        f = e2f[e][1];
                    } else if e2f[e][1] == f {
                        f = e2f[e][0];
                    }
                    if f < 0 || fixed_faces[f as usize] < 2 {
                        for j in 0..paths.len() {
                            let p = paths[j];
                            to_upper[p.0] = num_e;
                            let mut orient = p.1;
                            if j > 0 {
                                orient = (orient + to_upper_orients[paths[j - 1].0]) % 4;
                            }
                            to_upper_orients[p.0] = orient;
                        }
                        n_e2f.push([f0, f]);
                        num_e += 1;
                        break;
                    }
                    let fu = f as usize;
                    let mut ind0: i32 = -1;
                    let mut ind1: i32 = -1;
                    for j in 0..3 {
                        if f2e[fu][j] as usize == e {
                            ind0 = j as i32;
                            break;
                        }
                    }
                    for j in 0..3 {
                        let e1 = f2e[fu][j] as usize;
                        if e1 != e && to_upper[e1] != -2 {
                            e = e1;
                            ind1 = j as i32;
                            break;
                        }
                    }
                    if ind1 != -1 {
                        paths.push((
                            e,
                            (fq[fu][ind1 as usize] - fq[fu][ind0.max(0) as usize] + 6) % 4,
                        ));
                    } else {
                        if !edge_diff[e].is_zero() {
                            log::warn!("Unsatisfied !!!...");
                        }
                        for p in &paths {
                            to_upper[p.0] = num_e;
                            to_upper_orients[p.0] = 0;
                        }
                        num_e += 1;
                        n_e2f.push([f0, f0]);
                        break;
                    }
                }
            }
            let mut n_edge_diff = vec![Vector2i::ZERO; num_e as usize];
            let mut n_allow = vec![1i32; num_e as usize * 2];
            for i in 0..to_upper.len() {
                let tu = to_upper[i];
                if tu >= 0 && to_upper_orients[i] == 0 {
                    n_edge_diff[tu as usize] = edge_diff[i];
                }
                if tu >= 0 {
                    let tu = tu as usize;
                    let dimension = (to_upper_orients[i] % 2) as usize;
                    if allow[i * 2 + dimension] == 0 {
                        n_allow[tu * 2] = 0;
                    } else if allow[i * 2 + dimension] == 2 {
                        n_allow[tu * 2] = 2;
                    }
                    if allow[i * 2 + 1 - dimension] == 0 {
                        n_allow[tu * 2 + 1] = 0;
                    } else if allow[i * 2 + 1 - dimension] == 2 {
                        n_allow[tu * 2 + 1] = 2;
                    }
                }
            }
            let mut upperface = vec![-1i32; f2e.len()];
            for i in 0..f2e.len() {
                let mut eid = [0i32; 3];
                for j in 0..3 {
                    eid[j] = to_upper[f2e[i][j] as usize];
                }
                if eid[0] >= 0 && eid[1] >= 0 && eid[2] >= 0 {
                    let mut eid_orient = [0i32; 3];
                    for j in 0..3 {
                        eid_orient[j] = (fq[i][j] + 4 - to_upper_orients[f2e[i][j] as usize]) % 4;
                    }
                    upperface[i] = n_f2e.len() as i32;
                    n_f2e.push(eid);
                    n_fq.push(eid_orient);
                }
            }
            for e in n_e2f.iter_mut() {
                for j in 0..2 {
                    if e[j] >= 0 {
                        e[j] = upperface[e[j] as usize];
                    }
                }
            }
            for &s in sing {
                if upperface[s as usize] >= 0 {
                    n_sing.push(upperface[s as usize]);
                }
            }
            let same_size = n_edge_diff.len() == edge_diff.len();

            self.to_upper_faces.push(upperface);
            self.to_upper_edges[l] = to_upper;
            self.to_upper_orients[l] = to_upper_orients;
            self.fq[l + 1] = n_fq;
            self.e2f[l + 1] = n_e2f;
            self.f2e[l + 1] = n_f2e;
            self.allow_changes[l + 1] = n_allow;
            self.edge_diff[l + 1] = n_edge_diff;
            self.sing[l + 1] = n_sing;

            if same_size {
                levels = l + 1;
                break;
            }
            l += 1;
        }

        self.fq.truncate(levels);
        self.f2e.truncate(levels);
        self.allow_changes.truncate(levels);
        self.e2f.truncate(levels);
        self.edge_diff.truncate(levels);
        self.sing.truncate(levels);
        self.to_upper_edges.truncate(levels.saturating_sub(1));
        self.to_upper_orients.truncate(levels.saturating_sub(1));
    }

    /// Resolves flipped integer triangles by local edge shrinking (`FixFlip`).
    ///
    /// The original recurses into a new hierarchy built from the coarsest
    /// level for as long as shrinking makes progress. Here the nested
    /// hierarchies are kept on the heap instead, so the call stack does not
    /// grow with their number.
    pub fn fix_flip(&mut self) {
        let mut nested: Vec<Hierarchy> = Vec::new();
        let mut next = self.shrink_flips();
        while let Some(mut h) = next {
            next = h.shrink_flips();
            nested.push(h);
        }
        log::debug!("  [FixFlip] nested hierarchies: {}", nested.len());

        // Hand the results back from the innermost hierarchy outwards.
        let mut inner: Option<Hierarchy> = None;
        while let Some(mut h) = nested.pop() {
            h.finish_fix_flip(inner.take());
            inner = Some(h);
        }
        self.finish_fix_flip(inner);
    }

    /// Takes the coarsest level back from the hierarchy that refined it (if
    /// any) and propagates it to the finer levels.
    fn finish_fix_flip(&mut self, inner: Option<Hierarchy>) {
        if let Some(mut inner) = inner {
            let last = self.f2e.len() - 1;
            let (fq, f2e, ed) = inner.update_graph_value();
            self.fq[last] = fq;
            self.f2e[last] = f2e;
            self.edge_diff[last] = ed;
        }
        self.propagate_edge();
    }

    /// Shrinks edges around the flipped triangles of the coarsest level. If
    /// that changed anything, moves the level into a new hierarchy that
    /// should be processed the same way and returns it.
    fn shrink_flips(&mut self) -> Option<Hierarchy> {
        let l = self.f2e.len() - 1;
        let e2e = build_e2e_from_e2f(&self.f2e[l], &self.e2f[l]);
        let f2e = &self.f2e[l];
        let fq = &self.fq[l];
        let allow_change = &self.allow_changes[l];
        let edge_diff = &mut self.edge_diff[l];

        let mut flipped: VecDeque<usize> = VecDeque::new();
        for i in 0..f2e.len() {
            if integer_area(edge_diff, f2e, fq, i) < 0 {
                flipped.push_back(i);
            }
        }

        let mut update = false;
        let mut max_len = 1;
        while !update && max_len <= 2 {
            while let Some(&f) = flipped.front() {
                if integer_area(edge_diff, f2e, fq, f) >= 0 {
                    flipped.pop_front();
                    continue;
                }
                for i in 0..3 {
                    let de = (f * 3 + i) as i32;
                    if check_shrink(de, max_len, &e2e, f2e, fq, allow_change, edge_diff)
                        || check_shrink(
                            e2e[de as usize],
                            max_len,
                            &e2e,
                            f2e,
                            fq,
                            allow_change,
                            edge_diff,
                        )
                    {
                        update = true;
                        break;
                    }
                }
                flipped.pop_front();
            }
            max_len += 1;
        }
        if !update {
            return None;
        }
        let mut flip_hierarchy = Hierarchy::default();
        let last = self.f2e.len() - 1;
        let fq = std::mem::take(&mut self.fq[last]);
        let f2e = std::mem::take(&mut self.f2e[last]);
        let ed = std::mem::take(&mut self.edge_diff[last]);
        flip_hierarchy.downsample_edge_graph(fq, f2e, ed, &self.allow_changes[last], -1);
        Some(flip_hierarchy)
    }

    pub fn propagate_edge(&mut self) {
        for level in (1..=self.to_upper_edges.len()).rev() {
            let (lower, upper) = self.edge_diff.split_at_mut(level);
            let edge_diff = &upper[0];
            let n_edge_diff = &mut lower[level - 1];
            let (fq_lower, fq_upper) = self.fq.split_at_mut(level);
            let fq = &fq_upper[0];
            let n_fq = &mut fq_lower[level - 1];
            let f2e = &self.f2e[level - 1];
            let to_upper = &self.to_upper_edges[level - 1];
            let to_upper_face = &self.to_upper_faces[level - 1];
            let to_upper_orients = &self.to_upper_orients[level - 1];
            for i in 0..to_upper.len() {
                if to_upper[i] >= 0 {
                    let orient = (4 - to_upper_orients[i]) % 4;
                    n_edge_diff[i] = rshift90(edge_diff[to_upper[i] as usize], orient);
                } else {
                    n_edge_diff[i] = Vector2i::ZERO;
                }
            }
            for i in 0..to_upper_face.len() {
                if to_upper_face[i] == -1 {
                    continue;
                }
                let eid_orient = fq[to_upper_face[i] as usize];
                for j in 0..3 {
                    n_fq[i][j] = (eid_orient[j] + to_upper_orients[f2e[i][j] as usize]) % 4;
                }
            }
        }
    }

    pub fn push_downward_flip(&mut self, depth: usize) {
        let (lower, upper) = self.edge_diff.split_at_mut(depth);
        let edge_diff = &upper[0];
        let n_edge_diff = &mut lower[depth - 1];
        let to_upper = &self.to_upper_edges[depth - 1];
        let to_upper_orients = &self.to_upper_orients[depth - 1];
        for i in 0..to_upper.len() {
            if to_upper[i] >= 0 {
                let orient = (4 - to_upper_orients[i]) % 4;
                n_edge_diff[i] = rshift90(edge_diff[to_upper[i] as usize], orient);
            } else {
                n_edge_diff[i] = Vector2i::ZERO;
            }
        }
        let n_f2e = &self.f2e[depth - 1];
        let n_fq = &self.fq[depth - 1];
        for i in 0..n_f2e.len() {
            let mut diff = Vector2i::ZERO;
            for j in 0..3 {
                diff += rshift90(n_edge_diff[n_f2e[i][j] as usize], n_fq[i][j]);
            }
            if !diff.is_zero() {
                log::warn!("PushDownwardFlip: inconsistent face {i}");
            }
        }
    }

    /// Resolves flipped triangles with a SAT solver (`FixFlipSat`).
    pub fn fix_flip_sat(&mut self, depth: usize, threshold: i32) -> i32 {
        let f2e = &self.f2e[depth];
        let e2f = &self.e2f[depth];
        let fq = &self.fq[depth];
        let allow_changes = &self.allow_changes[depth];
        let e2e = build_e2e_from_e2f(f2e, e2f);
        let edge_diff = &mut self.edge_diff[depth];

        let mut q: VecDeque<(usize, i32)> = VecDeque::new();
        let mut mark_dedges = vec![false; f2e.len() * 3];
        for f in 0..f2e.len() {
            if integer_area(edge_diff, f2e, fq, f) < 0 {
                for j in 0..3 {
                    if mark_dedges[f * 3 + j] {
                        continue;
                    }
                    q.push_back((f * 3 + j, 0));
                    mark_dedges[f * 3 + j] = true;
                }
            }
        }

        let edge_len =
            |edge_diff: &[Vector2i], e1: usize| edge_diff[f2e[e1 / 3][e1 % 3] as usize].abs_sum();

        while let Some((e0, d)) = q.pop_front() {
            // zero-length edges are expanded first (depth-first), then
            // edges within the length budget.
            // `e` deliberately carries over between the two passes, as in the
            // original implementation.
            let mut e = e0 as i32;
            for pass in 0..2 {
                let mut e1;
                loop {
                    e1 = e2e[e as usize];
                    if e1 == -1 {
                        break;
                    }
                    let e1u = e1 as usize;
                    let length = edge_len(edge_diff, e1u);
                    if pass == 0 {
                        if length == 0 && !mark_dedges[e1u] {
                            mark_dedges[e1u] = true;
                            q.push_front((e1u, d));
                        }
                    } else if length > 0 && d + length <= threshold && !mark_dedges[e1u] {
                        mark_dedges[e1u] = true;
                        q.push_back((e1u, d + length));
                    }
                    e = e1 / 3 * 3 + (e1 + 1) % 3;
                    mark_dedges[e as usize] = true;
                    if e == e0 as i32 {
                        break;
                    }
                }
                if e1 == -1 {
                    loop {
                        e1 = e2e[e as usize];
                        if e1 == -1 {
                            break;
                        }
                        let e1u = e1 as usize;
                        let length = edge_len(edge_diff, e1u);
                        if pass == 0 {
                            if length == 0 && !mark_dedges[e1u] {
                                mark_dedges[e1u] = true;
                                q.push_front((e1u, d));
                            }
                        } else if length > 0 && d + length <= threshold && !mark_dedges[e1u] {
                            mark_dedges[e1u] = true;
                            q.push_back((e1u, d + length));
                        }
                        e = e1 / 3 * 3 + (e1 + 2) % 3;
                        mark_dedges[e as usize] = true;
                        if e == e0 as i32 {
                            break;
                        }
                    }
                }
            }
        }

        let mut flexible = vec![false; edge_diff.len()];
        for i in 0..f2e.len() {
            for j in 0..3 {
                if mark_dedges[i * 3 + j] {
                    flexible[f2e[i][j] as usize] = true;
                }
            }
        }
        for i in 0..flexible.len() {
            if e2f[i][0] == e2f[i][1] {
                flexible[i] = false;
            }
            if allow_changes[2 * i] == 0 && allow_changes[2 * i + 1] == 0 {
                flexible[i] = false;
            }
        }

        // Reindexing and solve
        let mut num_group = 0usize;
        let mut groups = vec![-1i32; edge_diff.len()];
        let mut indices = vec![-1i32; edge_diff.len()];
        for i in 0..edge_diff.len() {
            if groups[i] == -1 && flexible[i] {
                let mut bfs = VecDeque::new();
                bfs.push_back(i);
                groups[i] = num_group as i32;
                while let Some(e) = bfs.pop_front() {
                    for j in 0..2 {
                        let f = e2f[e][j];
                        if f == -1 {
                            continue;
                        }
                        for k in 0..3 {
                            let e1 = f2e[f as usize][k] as usize;
                            if flexible[e1] && groups[e1] == -1 {
                                groups[e1] = num_group as i32;
                                bfs.push_back(e1);
                            }
                        }
                    }
                }
                num_group += 1;
            }
        }

        let mut num_edges = vec![0i32; num_group];
        let mut values: Vec<Vec<i32>> = vec![Vec::new(); num_group];
        let mut flexible_variables: Vec<Vec<bool>> = vec![Vec::new(); num_group];
        let mut variable_eq: Vec<Vec<Vector3i>> = vec![Vec::new(); num_group];
        let mut constant_eq: Vec<Vec<Vector3i>> = vec![Vec::new(); num_group];
        let mut variable_ge: Vec<Vec<Vector4i>> = vec![Vec::new(); num_group];
        let mut constant_ge: Vec<Vec<Vector2i>> = vec![Vec::new(); num_group];
        for i in 0..groups.len() {
            if groups[i] != -1 {
                let g = groups[i] as usize;
                indices[i] = num_edges[g];
                num_edges[g] += 1;
                values[g].push(edge_diff[i][0]);
                values[g].push(edge_diff[i][1]);
                flexible_variables[g]
                    .extend([allow_changes[2 * i] != 0, allow_changes[2 * i + 1] != 0]);
            }
        }
        let mut fixed_variables: BTreeMap<(i32, usize), i32> = BTreeMap::new();
        for i in 0..f2e.len() {
            let mut gind = 0;
            while gind < 3 && groups[f2e[i][gind] as usize] == -1 {
                gind += 1;
            }
            if gind == 3 {
                continue;
            }
            let group = groups[f2e[i][gind] as usize] as usize;
            let mut ind = [-1i32; 3];
            for j in 0..3 {
                let ej = f2e[i][j];
                let g = groups[ej as usize];
                if g != group as i32 {
                    if g == -1 {
                        let key = (ej, group);
                        if let Some(&v) = fixed_variables.get(&key) {
                            ind[j] = v;
                        } else {
                            ind[j] = num_edges[group];
                            values[group].push(edge_diff[ej as usize][0]);
                            values[group].push(edge_diff[ej as usize][1]);
                            flexible_variables[group].extend([false, false]);
                            fixed_variables.insert(key, num_edges[group]);
                            num_edges[group] += 1;
                        }
                    }
                } else {
                    ind[j] = indices[ej as usize];
                }
            }
            if ind.contains(&-1) {
                // edge of another flexible group; cannot be expressed
                continue;
            }
            let mut var = [Vector2i::ZERO; 3];
            let mut cst = [Vector2i::ZERO; 3];
            for j in 0..3 {
                let v = rshift90(Vector2i::new(ind[j] * 2 + 1, ind[j] * 2 + 2), fq[i][j]);
                cst[j] = v.signum();
                var[j] = v.abs() - Vector2i::new(1, 1);
            }
            variable_eq[group].push([var[0][0], var[1][0], var[2][0]]);
            constant_eq[group].push([cst[0][0], cst[1][0], cst[2][0]]);
            variable_eq[group].push([var[0][1], var[1][1], var[2][1]]);
            constant_eq[group].push([cst[0][1], cst[1][1], cst[2][1]]);
            variable_ge[group].push([var[0][0], var[1][1], var[0][1], var[1][0]]);
            constant_ge[group].push(Vector2i::new(cst[0][0] * cst[1][1], cst[0][1] * cst[1][0]));
        }

        // Groups share no variables, so they are solved in parallel (the
        // original runs them one after another).
        values.par_iter_mut().enumerate().for_each(|(i, value)| {
            solve_sat_problem(
                value.len(),
                value,
                &flexible_variables[i],
                &variable_eq[i],
                &constant_eq[i],
                &variable_ge[i],
                &constant_ge[i],
                8,
            );
        });

        for i in 0..edge_diff.len() {
            let g = groups[i];
            if g == -1 {
                continue;
            }
            let g = g as usize;
            edge_diff[i][0] = values[g][(2 * indices[i]) as usize];
            edge_diff[i][1] = values[g][(2 * indices[i] + 1) as usize];
        }
        let mut flip_after = 0;
        for i in 0..f2e.len() {
            if integer_area(edge_diff, f2e, fq, i) < 0 {
                flip_after += 1;
            }
        }
        flip_after
    }
}

/// Builds the directed-edge opposite map of an integer edge graph level.
pub fn build_e2e_from_e2f(f2e: &[Vector3i], e2f: &[[i32; 2]]) -> Vec<i32> {
    let mut e2e = vec![-1i32; f2e.len() * 3];
    for (i, ef) in e2f.iter().enumerate() {
        let (v1, v2) = (ef[0], ef[1]);
        let mut t1 = 0i32;
        let mut t2 = 2i32;
        if v1 != -1 {
            while f2e[v1 as usize][t1 as usize] != i as i32 {
                t1 += 1;
            }
        }
        if v2 != -1 {
            while f2e[v2 as usize][t2 as usize] != i as i32 {
                t2 -= 1;
            }
        }
        t1 += v1 * 3;
        t2 += v2 * 3;
        if v1 != -1 {
            e2e[t1 as usize] = if v2 == -1 { -1 } else { t2 };
        }
        if v2 != -1 {
            e2e[t2 as usize] = if v1 == -1 { -1 } else { t1 };
        }
    }
    e2e
}

/// Signed integer area of a face of the edge graph.
#[inline]
pub fn integer_area(edge_diff: &[Vector2i], f2e: &[Vector3i], fq: &[Vector3i], f: usize) -> i32 {
    let d1 = rshift90(edge_diff[f2e[f][0] as usize], fq[f][0]);
    let d2 = rshift90(edge_diff[f2e[f][1] as usize], fq[f][1]);
    d1[0] * d2[1] - d1[1] * d2[0]
}

/// Tries to shrink the edges around the start vertex of `deid` so that the
/// number of flipped faces decreases (`CheckShrink` in `FixFlip`).
fn check_shrink(
    deid: i32,
    allowed_edge_length: i32,
    e2e: &[i32],
    f2e: &[Vector3i],
    fq: &[Vector3i],
    allow_change: &[i32],
    edge_diff: &mut [Vector2i],
) -> bool {
    if deid == -1 {
        return false;
    }
    let mut corresponding_faces: Vec<usize> = Vec::new();
    let mut corresponding_edges: Vec<i32> = Vec::new();
    let mut corresponding_diff: Vec<Vector2i> = Vec::new();
    let deid0 = deid;
    let mut deid = deid;
    while deid != -1 {
        deid = deid / 3 * 3 + (deid + 2) % 3;
        if e2e[deid as usize] == -1 {
            break;
        }
        deid = e2e[deid as usize];
        if deid == deid0 {
            break;
        }
    }
    let mut diff = edge_diff[f2e[(deid / 3) as usize][(deid % 3) as usize] as usize];
    loop {
        corresponding_diff.push(diff);
        corresponding_edges.push(deid);
        corresponding_faces.push((deid / 3) as usize);

        // transform to the next face
        deid = e2e[deid as usize];
        if deid == -1 {
            return false;
        }
        // transform for the target incremental diff
        diff = -rshift90(diff, fq[(deid / 3) as usize][(deid % 3) as usize]);
        deid = deid / 3 * 3 + (deid + 1) % 3;
        // transform to local
        diff = rshift90(diff, (4 - fq[(deid / 3) as usize][(deid % 3) as usize]) % 4);
        if deid == corresponding_edges[0] {
            break;
        }
    }
    if diff != corresponding_diff[0] {
        return false;
    }
    let mut new_values: FxHashMap<usize, Vector2i> = FxHashMap::default();
    for &de in &corresponding_edges {
        let eid = f2e[(de / 3) as usize][(de % 3) as usize] as usize;
        new_values.insert(eid, edge_diff[eid]);
    }
    for i in 0..corresponding_diff.len() {
        let de = corresponding_edges[i];
        let eid = f2e[(de / 3) as usize][(de % 3) as usize] as usize;
        for j in 0..2 {
            if corresponding_diff[i][j] != 0 && allow_change[eid * 2 + j] == 0 {
                return false;
            }
        }
        let res = new_values.get_mut(&eid).expect("edge present");
        *res -= corresponding_diff[i];
        let edge_thres = allowed_edge_length;
        if res[0].abs() > edge_thres || res[1].abs() > edge_thres {
            return false;
        }
        if (res[0].abs() > 1 && res[1].abs() != 0) || (res[1].abs() > 1 && res[0].abs() != 0) {
            return false;
        }
    }
    let mut prev_area = 0;
    let mut current_area = 0;
    for &f in &corresponding_faces {
        if integer_area(edge_diff, f2e, fq, f) < 0 {
            prev_area += 1;
        }
    }
    for (&eid, val) in new_values.iter_mut() {
        std::mem::swap(&mut edge_diff[eid], val);
    }
    for &f in &corresponding_faces {
        if integer_area(edge_diff, f2e, fq, f) < 0 {
            current_area += 1;
        }
    }
    if current_area < prev_area {
        return true;
    }
    for (&eid, val) in new_values.iter_mut() {
        std::mem::swap(&mut edge_diff[eid], val);
    }
    false
}

/// Greedy graph coloring in vertex order (`generate_graph_coloring_deterministic`).
/// The original shuffles a permutation first, but its shuffle is a no-op, so the
/// identity order is used.
pub fn generate_graph_coloring_deterministic(adj: &AdjacentMatrix, size: usize) -> Vec<Vec<i32>> {
    let mut color = vec![-1i32; size];
    let mut possible_colors: Vec<bool> = Vec::new();
    let mut size_per_color: Vec<usize> = Vec::new();
    for ip in 0..size {
        possible_colors.fill(true);
        for link in &adj[ip] {
            let c = color[link.id as usize];
            if c >= 0 {
                possible_colors[c as usize] = false;
            }
        }
        let chosen = match possible_colors.iter().position(|&p| p) {
            Some(c) => c,
            None => {
                possible_colors.push(true);
                size_per_color.push(0);
                possible_colors.len() - 1
            }
        };
        color[ip] = chosen as i32;
        size_per_color[chosen] += 1;
    }
    let mut phases: Vec<Vec<i32>> = size_per_color
        .iter()
        .map(|&s| Vec::with_capacity(s))
        .collect();
    for (i, &c) in color.iter().enumerate() {
        phases[c as usize].push(i as i32);
    }
    phases
}

/// Collapses the vertex graph by pairing neighbours (`DownsampleGraph`).
#[allow(clippy::type_complexity)]
pub fn downsample_graph(
    adj: &AdjacentMatrix,
    v: &[Vector3],
    n: &[Vector3],
    a: &[f64],
) -> (
    Vec<Vector3>,
    Vec<Vector3>,
    Vec<f64>,
    Vec<[i32; 2]>,
    Vec<i32>,
    AdjacentMatrix,
) {
    struct Entry {
        i: usize,
        j: usize,
        order: f64,
    }
    let mut entries: Vec<Entry> = Vec::with_capacity(adj.iter().map(|x| x.len()).sum());
    for i in 0..v.len() {
        for link in &adj[i] {
            let k = link.id as usize;
            let dp = n[i].dot(n[k]);
            let ratio = if a[i] > a[k] {
                a[i] / a[k]
            } else {
                a[k] / a[i]
            };
            let mut order = dp * ratio;
            if order.is_nan() {
                order = f64::NEG_INFINITY;
            }
            entries.push(Entry { i, j: k, order });
        }
    }
    // descending, stable
    entries.sort_by(|x, y| y.order.total_cmp(&x.order));

    let mut merge_flag = vec![false; v.len()];
    let mut collapsed: Vec<(usize, usize)> = Vec::new();
    for e in &entries {
        if merge_flag[e.i] || merge_flag[e.j] {
            continue;
        }
        merge_flag[e.i] = true;
        merge_flag[e.j] = true;
        collapsed.push((e.i, e.j));
    }
    let n_collapsed = collapsed.len();
    let vertex_count = v.len() - n_collapsed;

    let mut v_p = vec![Vector3::ZERO; vertex_count];
    let mut n_p = vec![Vector3::ZERO; vertex_count];
    let mut a_p = vec![0.0; vertex_count];
    let mut to_upper = vec![[-1i32; 2]; vertex_count];
    let mut to_lower = vec![0i32; v.len()];

    for (i, &(ei, ej)) in collapsed.iter().enumerate() {
        let area1 = a[ei];
        let area2 = a[ej];
        let surface_area = area1 + area2;
        v_p[i] = if surface_area > RCPOVERFLOW {
            (v[ei] * area1 + v[ej] * area2) / surface_area
        } else {
            (v[ei] + v[ej]) * 0.5
        };
        let normal = n[ei] * area1 + n[ej] * area2;
        let norm = normal.norm();
        n_p[i] = if norm > RCPOVERFLOW {
            normal / norm
        } else {
            Vector3::UNIT_X
        };
        a_p[i] = surface_area;
        to_upper[i] = [ei as i32, ej as i32];
        to_lower[ei] = i as i32;
        to_lower[ej] = i as i32;
    }
    let mut offset = n_collapsed;
    for i in 0..v.len() {
        if !merge_flag[i] {
            let idx = offset;
            offset += 1;
            v_p[idx] = v[i];
            n_p[idx] = n[i];
            a_p[idx] = a[i];
            to_upper[idx] = [i as i32, -1];
            to_lower[i] = idx as i32;
        }
    }

    let mut adj_p: AdjacentMatrix = vec![Vec::new(); vertex_count];
    for (i, ad) in adj_p.iter_mut().enumerate() {
        let mut scratch: Vec<Link> = Vec::new();
        for j in 0..2 {
            let upper = to_upper[i][j];
            if upper == -1 {
                continue;
            }
            for link in &adj[upper as usize] {
                scratch.push(Link::new(to_lower[link.id as usize], link.weight));
            }
        }
        scratch.sort_by_key(|l| l.id);
        let mut id = -1;
        for link in scratch {
            if link.id != i as i32 {
                if id != link.id {
                    ad.push(link);
                    id = link.id;
                } else if let Some(last) = ad.last_mut() {
                    last.weight += link.weight;
                }
            }
        }
    }

    (v_p, n_p, a_p, to_upper, to_lower, adj_p)
}
