//! Integer grid map pipeline (`parametrizer.cpp`, `parametrizer-int.cpp`,
//! the flip fixing parts of `parametrizer-flip.cpp`).

use crate::disjoint::{DisjointOrientTree, DisjointTree};
use crate::hierarchy::Hierarchy;
use crate::math::*;
use crate::optimizer::{self, DynamicInput, SharpConstraints};
use crate::parametrizer::Parametrizer;
use crate::subdivide::{SubdivEdges, SubdivFields, SubdivMesh, subdivide_edge_diff};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

impl Parametrizer {
    fn subdivide_edge_diff(&mut self, max_len: i32) {
        let h = &mut self.hierarchy;
        subdivide_edge_diff(
            SubdivMesh {
                f: &mut h.f,
                v: &mut h.v[0],
                v2e: &mut self.v2e,
                e2e: &mut h.e2e,
                boundary: &mut self.boundary,
                nonmanifold: &mut self.non_manifold,
            },
            SubdivFields {
                n: &mut h.n[0],
                q: &mut h.q[0],
                o: &mut h.o[0],
                s: Some(&mut h.s[0]),
            },
            SubdivEdges {
                edge_diff: &mut self.edge_diff,
                edge_values: &mut self.edge_values,
                face_edge_orients: &mut self.face_edge_orients,
                face_edge_ids: &mut self.face_edge_ids,
                sharp_edges: &mut self.sharp_edges,
            },
            max_len,
        );
    }

    pub fn compute_index_map(&mut self, with_scale: bool) {
        self.build_edge_info();

        {
            let h = &self.hierarchy;
            let (o, q, n) = (&h.o[0], &h.q[0], &h.n[0]);
            for i in 0..self.sharp_edges.len() {
                if self.sharp_edges[i] != 0 {
                    let e = self.face_edge_ids[i / 3][i % 3] as usize;
                    if self.edge_diff[e][0] * self.edge_diff[e][1] != 0 {
                        let ev = self.edge_values[e];
                        let d = o[ev.y as usize] - o[ev.x as usize];
                        let qq = q[ev.x as usize];
                        let qy = n[ev.x as usize].cross(qq);
                        if qq.dot(d).abs() > qy.dot(d) {
                            self.edge_diff[e][1] = 0;
                        } else {
                            self.edge_diff[e][0] = 0;
                        }
                    }
                }
            }
        }
        let mut sharp_constraints: SharpConstraints = BTreeMap::new();
        let mut sharpvert: BTreeSet<i32> = BTreeSet::new();
        for i in 0..self.sharp_edges.len() {
            if self.sharp_edges[i] != 0 {
                let f = self.hierarchy.f[i / 3];
                sharpvert.insert(f[i % 3]);
                sharpvert.insert(f[(i + 1) % 3]);
            }
        }
        self.allow_changes = vec![1; self.edge_diff.len() * 2];
        for i in 0..self.sharp_edges.len() {
            let e = self.face_edge_ids[i / 3][i % 3] as usize;
            let ev = self.edge_values[e];
            if sharpvert.contains(&ev.x) && sharpvert.contains(&ev.y) && self.sharp_edges[i] != 0 {
                for k in 0..2 {
                    if self.edge_diff[e][k] == 0 {
                        self.allow_changes[e * 2 + k] = 0;
                    }
                }
            }
        }
        log::debug!("Build Integer Constraints...");
        self.build_integer_constraints();
        log::debug!("Max flow...");
        self.compute_max_flow();

        log::debug!("subdivide...");
        self.subdivide_edge_diff(1);

        self.allow_changes = vec![1; self.edge_diff.len() * 2];
        for i in 0..self.sharp_edges.len() {
            if self.sharp_edges[i] == 0 {
                continue;
            }
            let e = self.face_edge_ids[i / 3][i % 3] as usize;
            for k in 0..2 {
                if self.edge_diff[e][k] == 0 {
                    self.allow_changes[e * 2 + k] = 0;
                }
            }
        }

        log::debug!("Fix flip advance...");
        self.fix_flip_hierarchy();
        log::debug!("subdivide...");
        self.subdivide_edge_diff(1);
        self.fix_flip_sat();

        log::debug!("Post Linear Solver...");
        let mut sharp_vertices: BTreeSet<i32> = BTreeSet::new();
        for i in 0..self.sharp_edges.len() {
            if self.sharp_edges[i] == 1 {
                let f = self.hierarchy.f[i / 3];
                sharp_vertices.insert(f[i % 3]);
                sharp_vertices.insert(f[(i + 1) % 3]);
            }
        }

        optimizer::optimize_positions_sharp(
            &mut self.hierarchy,
            &self.edge_values,
            &self.edge_diff,
            &self.sharp_edges,
            &sharp_vertices,
            &mut sharp_constraints,
            with_scale,
        );
        log::debug!("Fixed positions...");
        optimizer::optimize_positions_fixed(
            &mut self.hierarchy,
            &self.edge_values,
            &self.edge_diff,
            &sharp_vertices,
            &sharp_constraints,
            self.flag_adaptive_scale,
        );

        log::debug!("Extract quads...");
        self.advanced_extract_quad();
        log::debug!("Fix valence...");
        self.fix_valence();
        log::debug!("Optimize quad positions...");

        let h = &self.hierarchy;
        let (v, f, q, n, o, s) = (&h.v[0], &h.f, &h.q[0], &h.n[0], &h.o[0], &h.s[0]);
        let mut sharp_o = vec![0i32; self.o_compact.len()];
        let mut compact_sharp_constraints: BTreeMap<i32, (Vector3, Vector3)> = BTreeMap::new();
        for i in 0..self.vset.len() {
            for &p in &self.vset[i] {
                if let Some(&c) = sharp_constraints.get(&p) {
                    sharp_o[i] = 1;
                    let key = i as i32;
                    let replace = match compact_sharp_constraints.get(&key) {
                        None => true,
                        Some(existing) => !existing.1.is_zero(),
                    };
                    if replace {
                        self.o_compact[i] = o[p as usize];
                        compact_sharp_constraints.insert(key, (self.o_compact[i], c.1));
                    }
                }
            }
        }

        let mut o2e: BTreeMap<(i32, i32), i32> = BTreeMap::new();
        for (i, face) in self.f_compact.iter().enumerate() {
            for j in 0..4 {
                o2e.insert((face[j], face[(j + 1) % 4]), (i * 4 + j) as i32);
            }
        }
        let mut v2o: Vec<Vec<i32>> = vec![Vec::new(); v.len()];
        for (i, set) in self.vset.iter().enumerate() {
            for &vv in set {
                v2o[vv as usize].push(i as i32);
            }
        }
        let mut diffs = vec![Vector3::ZERO; self.f_compact.len() * 4];
        let mut diff_count = vec![0i32; self.f_compact.len() * 4];
        for (i, face) in f.iter().enumerate() {
            for j in 0..3 {
                let v1 = face[j];
                let v2 = face[(j + 1) % 3];
                let fe = self.face_edge_ids[i][j] as usize;
                if v1 != self.edge_values[fe].x {
                    continue;
                }
                if self.edge_diff[fe].abs_sum() != 1 {
                    continue;
                }
                let (v1u, v2u) = (v1 as usize, v2 as usize);
                if v2o[v1u].len() > 1 || v2o[v2u].len() > 1 {
                    continue;
                }
                for &o1 in &v2o[v1u] {
                    for &o2 in &v2o[v2u] {
                        let Some(&dedge) = o2e.get(&(o1, o2)) else {
                            continue;
                        };
                        let q_1 = q[v1u];
                        let q_2 = q[v2u];
                        let n_1 = n[v1u];
                        let n_2 = n[v2u];
                        let q_1_y = n_1.cross(q_1);
                        let q_2_y = n_2.cross(q_2);
                        let index = compat_orientation_extrinsic_index_4(q_1, n_1, q_2, n_2);
                        let (s_x1, s_y1) = (s[v1u][0], s[v1u][1]);
                        let (mut s_x2, mut s_y2) = (s[v2u][0], s[v2u][1]);
                        let rank_diff = (index.1 + 4 - index.0) % 4;
                        if rank_diff % 2 == 1 {
                            std::mem::swap(&mut s_x2, &mut s_y2);
                        }
                        let qd_x = (rotate90_by(q_2, n_2, rank_diff) + q_1) * 0.5;
                        let qd_y = (rotate90_by(q_2_y, n_2, rank_diff) + q_1_y) * 0.5;
                        let scale_x =
                            (if with_scale { 0.5 * (s_x1 + s_x2) } else { 1.0 }) * h.scale;
                        let scale_y =
                            (if with_scale { 0.5 * (s_y1 + s_y2) } else { 1.0 }) * h.scale;
                        let diff = self.edge_diff[fe];
                        let c =
                            qd_x * (diff[0] as f64 * scale_x) + qd_y * (diff[1] as f64 * scale_y);
                        diff_count[dedge as usize] += 1;
                        diffs[dedge as usize] += c;
                        if let Some(&rd) = o2e.get(&(o2, o1)) {
                            diff_count[rd as usize] += 1;
                            diffs[rd as usize] -= c;
                        }
                    }
                }
            }
        }

        for (i, face) in f.iter().enumerate() {
            let d1 = rshift90(
                self.edge_diff[self.face_edge_ids[i][0] as usize],
                self.face_edge_orients[i][0],
            );
            let d2 = rshift90(
                self.edge_diff[self.face_edge_ids[i][1] as usize],
                self.face_edge_orients[i][1],
            );
            if d1[0] * d2[1] - d1[1] * d2[0] < 0 {
                for j in 0..3 {
                    let v1 = face[j] as usize;
                    let v2 = face[(j + 1) % 3] as usize;
                    for &o1 in &v2o[v1] {
                        for &o2 in &v2o[v2] {
                            if let Some(&dedge) = o2e.get(&(o1, o2)) {
                                diff_count[dedge as usize] = 0;
                                diffs[dedge as usize] = Vector3::ZERO;
                            }
                        }
                    }
                }
            }
        }
        for i in 0..diff_count.len() {
            if diff_count[i] != 0 {
                diffs[i] /= diff_count[i] as f64;
                diff_count[i] = 1;
            }
        }

        optimizer::optimize_positions_dynamic(
            DynamicInput {
                f,
                v,
                n,
                q,
                vset: &self.vset,
                f_compact: &self.f_compact,
                v2e_compact: &self.v2e_compact,
                e2e_compact: &self.e2e_compact,
                o2e: &o2e,
                sharp_o: &sharp_o,
                compact_sharp_constraints: &compact_sharp_constraints,
            },
            &mut self.o_compact,
            &mut diffs,
            &mut diff_count,
        );
    }

    pub fn build_edge_info(&mut self) {
        let f = &self.hierarchy.f;
        let e2e = &self.hierarchy.e2e;
        self.edge_diff.clear();
        self.edge_values.clear();
        self.face_edge_ids = vec![[-1; 3]; f.len()];
        for i in 0..f.len() {
            for j in 0..3 {
                let k1 = j;
                let k2 = (j + 1) % 3;
                let v1 = f[i][k1];
                let v2 = f[i][k2];
                let e2 = DEdge::new(v1, v2);
                let pi = &self.pos_index[i];
                let diff2 = if v1 > v2 {
                    let rank2 = self.pos_rank[i][k2];
                    rshift90(Vector2i::new(-pi[k1 * 2], -pi[k1 * 2 + 1]), rank2)
                } else {
                    let rank2 = self.pos_rank[i][k1];
                    rshift90(Vector2i::new(pi[k1 * 2], pi[k1 * 2 + 1]), rank2)
                };
                let current_eid = i * 3 + k1;
                let eid = e2e[current_eid];
                let e_id1 = self.face_edge_ids[i][k1];
                if e_id1 == -1 {
                    let e_id2 = self.edge_values.len() as i32;
                    self.edge_values.push(e2);
                    self.edge_diff.push(diff2);
                    self.face_edge_ids[i][k1] = e_id2;
                    if eid != -1 {
                        self.face_edge_ids[(eid / 3) as usize][(eid % 3) as usize] = e_id2;
                    }
                } else if !self.singularities.contains_key(&(i as i32)) && eid != -1 {
                    let e_id2 = self.face_edge_ids[(eid / 3) as usize][(eid % 3) as usize];
                    self.edge_diff[e_id2 as usize] = diff2;
                }
            }
        }
    }

    pub fn build_integer_constraints(&mut self) {
        let f = &self.hierarchy.f;
        let q = &self.hierarchy.q[0];
        let n = &self.hierarchy.n[0];
        self.face_edge_orients = vec![[0; 3]; f.len()];
        let mut rng = Pcg32::new(self.hierarchy.rng_seed, 0xda3e_39cb_94b9_5bdb);

        // undirected edge to directed edge
        let mut e2d: Vec<(i32, i32)> = vec![(-1, -1); self.edge_diff.len()];
        for i in 0..f.len() {
            let (v0, v1, v2) = (f[i][0], f[i][1], f[i][2]);
            let index1 = compat_orientation_extrinsic_index_4(
                q[v0 as usize],
                n[v0 as usize],
                q[v1 as usize],
                n[v1 as usize],
            );
            let index2 = compat_orientation_extrinsic_index_4(
                q[v0 as usize],
                n[v0 as usize],
                q[v2 as usize],
                n[v2 as usize],
            );
            let rank1 = (index1.0 - index1.1 + 4) % 4; // v1 -> v0
            let rank2 = (index2.0 - index2.1 + 4) % 4; // v2 -> v0
            let mut orients = [0i32; 3];
            orients[0] = if v1 < v0 { (rank1 + 2) % 4 } else { 0 };
            orients[1] = if v2 < v1 { (rank2 + 2) % 4 } else { rank1 };
            orients[2] = if v2 < v0 { rank2 } else { 2 };
            self.face_edge_orients[i] = orients;
            for j in 0..3 {
                let eid = self.face_edge_ids[i][j] as usize;
                if e2d[eid].0 == -1 {
                    e2d[eid].0 = (i * 3 + j) as i32;
                } else {
                    e2d[eid].1 = (i * 3 + j) as i32;
                }
            }
        }

        // A face disjoint tree: merge the whole face graph except for the
        // singularities, so that there exists a spanning tree with consistent
        // orientation.
        let mut disjoint_orient_tree = DisjointOrientTree::new(f.len());
        let mut sharp_ue = vec![0i32; e2d.len()];
        for i in 0..self.sharp_edges.len() {
            if self.sharp_edges[i] != 0 {
                sharp_ue[self.face_edge_ids[i / 3][i % 3] as usize] = 1;
            }
        }
        let feo = &self.face_edge_orients;
        let merge_edge = |tree: &mut DisjointOrientTree, edge_c: (i32, i32)| {
            let f0 = (edge_c.0 / 3) as usize;
            let f1 = (edge_c.1 / 3) as usize;
            let orient1 = feo[f0][(edge_c.0 % 3) as usize];
            let orient0 = (feo[f1][(edge_c.1 % 3) as usize] + 2) % 4;
            tree.merge(f0, f1, orient0, orient1);
        };
        for i in 0..e2d.len() {
            let edge_c = e2d[i];
            if edge_c.0 == -1 || edge_c.1 == -1 {
                continue;
            }
            let f0 = edge_c.0 / 3;
            let f1 = edge_c.1 / 3;
            if self.singularities.contains_key(&f0)
                || self.singularities.contains_key(&f1)
                || sharp_ue[i] != 0
            {
                continue;
            }
            merge_edge(&mut disjoint_orient_tree, edge_c);
        }
        // merge singularities later
        for &sf in self.singularities.keys() {
            for i in 0..3 {
                let ue = self.face_edge_ids[sf as usize][i] as usize;
                if sharp_ue[ue] != 0 {
                    continue;
                }
                let edge_c = e2d[ue];
                if edge_c.0 == -1 || edge_c.1 == -1 {
                    continue;
                }
                merge_edge(&mut disjoint_orient_tree, edge_c);
            }
        }
        for i in 0..sharp_ue.len() {
            if sharp_ue[i] == 0 {
                continue;
            }
            let edge_c = e2d[i];
            if edge_c.0 == -1 || edge_c.1 == -1 {
                continue;
            }
            merge_edge(&mut disjoint_orient_tree, edge_c);
        }
        // all faces have the same parent: rotate every face into its space.
        for i in 0..self.face_edge_orients.len() {
            let o = disjoint_orient_tree.orient(i);
            for j in 0..3 {
                self.face_edge_orients[i][j] = (self.face_edge_orients[i][j] + o) % 4;
            }
        }

        // Label the components connected by non-fixed edges: the sink flow
        // (demand) must equal the source flow (supply) per component.
        let nf = self.face_edge_ids.len();
        let mut sharp_colors = vec![-1i32; nf];
        let mut num_sharp_component = 0i32;
        for i in 0..nf {
            if sharp_colors[i] != -1 {
                continue;
            }
            sharp_colors[i] = num_sharp_component;
            let mut bfs = VecDeque::new();
            bfs.push_back(i);
            while let Some(vf) = bfs.pop_front() {
                for k in 0..3 {
                    let e = self.face_edge_ids[vf][k] as usize;
                    let (deid1, deid2) = e2d[e];
                    if deid1 == -1 || deid2 == -1 {
                        continue;
                    }
                    let o1 = self.face_edge_orients[(deid1 / 3) as usize][(deid1 % 3) as usize];
                    let o2 = self.face_edge_orients[(deid2 / 3) as usize][(deid2 % 3) as usize];
                    if (o1 - o2 + 4).abs() % 4 != 2 || sharp_ue[e] != 0 {
                        continue;
                    }
                    for fc in [(deid1 / 3) as usize, (deid2 / 3) as usize] {
                        if sharp_colors[fc] == -1 {
                            sharp_colors[fc] = num_sharp_component;
                            bfs.push_back(fc);
                        }
                    }
                }
            }
            num_sharp_component += 1;
        }
        {
            let mut total_flows = vec![0i32; num_sharp_component as usize];
            for i in 0..nf {
                let mut diff = Vector2i::ZERO;
                for j in 0..3 {
                    diff += rshift90(
                        self.edge_diff[self.face_edge_ids[i][j] as usize],
                        self.face_edge_orients[i][j],
                    );
                }
                total_flows[sharp_colors[i] as usize] += diff[0] + diff[1];
            }
            self.build_variables();
            let variables = &self.variables;
            let mut groups: Vec<i32> = vec![0; variables.len()];
            for (i, var) in variables.iter().enumerate() {
                groups[i] = sharp_colors[(var.0[0] / 2) as usize];
            }
            self.balance_flows(&mut total_flows, &groups, &mut rng);
        }

        let mut edge_to_constraints: Vec<[i32; 4]> = vec![[-1, 0, -1, 0]; e2d.len() * 2];
        for i in 0..nf {
            for j in 0..3 {
                let e = self.face_edge_ids[i][j];
                let index = rshift90(
                    Vector2i::new(e * 2 + 1, e * 2 + 2),
                    self.face_edge_orients[i][j],
                );
                for k in 0..2 {
                    let l = index[k].abs();
                    let s = index[k] / l;
                    let ind = (l - 1) as usize;
                    let equation_id = (i * 2 + k) as i32;
                    if edge_to_constraints[ind][0] == -1 {
                        edge_to_constraints[ind][0] = equation_id;
                        edge_to_constraints[ind][1] = s;
                    } else {
                        edge_to_constraints[ind][2] = equation_id;
                        edge_to_constraints[ind][3] = s;
                    }
                }
            }
        }
        let mut tree = DisjointTree::new(nf * 2);
        for (i, etc) in edge_to_constraints.iter().enumerate() {
            if self.allow_changes[i] == 0 {
                continue;
            }
            if etc[0] == -1 || etc[2] == -1 {
                continue;
            }
            if etc[1] == -etc[3] {
                tree.merge(etc[0] as usize, etc[2] as usize);
            }
        }
        tree.build_compact_parent();
        let mut total_flows = vec![0i32; tree.compact_num()];
        for i in 0..nf {
            let mut diff = Vector2i::ZERO;
            for j in 0..3 {
                diff += rshift90(
                    self.edge_diff[self.face_edge_ids[i][j] as usize],
                    self.face_edge_orients[i][j],
                );
            }
            for j in 0..2 {
                total_flows[tree.index(i * 2 + j)] += diff[j];
            }
        }
        self.build_variables();
        let groups: Vec<i32> = self
            .variables
            .iter()
            .map(|var| tree.index(var.0[0] as usize) as i32)
            .collect();
        self.balance_flows(&mut total_flows, &groups, &mut rng);
    }

    /// (Re)builds `variables`: for each variable the two equations it appears
    /// in and the sum of its signs.
    fn build_variables(&mut self) {
        self.variables = vec![([-1, -1], 0); self.edge_diff.len() * 2];
        for i in 0..self.face_edge_ids.len() {
            for j in 0..3 {
                let sign = rshift90(Vector2i::new(1, 1), self.face_edge_orients[i][j]);
                let eid = self.face_edge_ids[i][j];
                let index = rshift90(
                    Vector2i::new(eid * 2, eid * 2 + 1),
                    self.face_edge_orients[i][j],
                );
                for k in 0..2 {
                    let p = &mut self.variables[index[k].unsigned_abs() as usize];
                    if p.0[0] == -1 {
                        p.0[0] = (i * 2 + k) as i32;
                    } else {
                        p.0[1] = (i * 2 + k) as i32;
                    }
                    p.1 += sign[k];
                }
            }
        }
    }

    /// Randomly modifies boundary / unbalanced variables so that every
    /// component of the network can reach full flow.
    fn balance_flows(&mut self, total_flows: &mut [i32], groups: &[i32], rng: &mut Pcg32) {
        let n_comp = total_flows.len();
        // modified_variables[step][component] = (variable, delta)
        let mut modified_variables: [Vec<Vec<(usize, i32)>>; 2] =
            [vec![Vec::new(); n_comp], vec![Vec::new(); n_comp]];
        for i in 0..self.variables.len() {
            let var = self.variables[i];
            if (var.0[1] == -1 || var.1 != 0) && self.allow_changes[i] == 1 {
                let find = groups[i] as usize;
                let step = (var.1.abs() % 2) as usize;
                let ed = self.edge_diff[i / 2][i % 2];
                if total_flows[find] > 0 {
                    if var.1 > 0 && ed > -1 {
                        modified_variables[step][find].push((i, -1));
                    }
                    if var.1 < 0 && ed < 1 {
                        modified_variables[step][find].push((i, 1));
                    }
                } else if total_flows[find] < 0 {
                    if var.1 < 0 && ed > -1 {
                        modified_variables[step][find].push((i, -1));
                    }
                    if var.1 > 0 && ed < 1 {
                        modified_variables[step][find].push((i, 1));
                    }
                }
            }
        }
        for mv in modified_variables.iter_mut() {
            for list in mv.iter_mut() {
                rng.shuffle(list);
            }
        }
        for j in 0..n_comp {
            for ii in 0..2 {
                if total_flows[j] == 0 {
                    continue;
                }
                let max_num = if ii == 0 {
                    ((total_flows[j].abs() / 2) as usize).min(modified_variables[ii][j].len())
                } else {
                    (total_flows[j].unsigned_abs() as usize).min(modified_variables[ii][j].len())
                };
                let dir = if total_flows[j] > 0 { -1 } else { 1 };
                for k in 0..max_num {
                    let (var, delta) = modified_variables[ii][j][k];
                    self.edge_diff[var / 2][var % 2] += delta;
                    total_flows[j] += if ii == 0 { 2 * dir } else { dir };
                }
            }
        }
    }

    pub fn compute_max_flow(&mut self) {
        let fo = std::mem::take(&mut self.face_edge_orients);
        let fi = std::mem::take(&mut self.face_edge_ids);
        let ed = std::mem::take(&mut self.edge_diff);
        self.hierarchy
            .downsample_edge_graph(fo, fi, ed, &self.allow_changes, 1);
        optimizer::optimize_integer_constraints(&mut self.hierarchy, self.flag_minimum_cost_flow);
        let (fo, fi, ed) = self.hierarchy.update_graph_value();
        self.face_edge_orients = fo;
        self.face_edge_ids = fi;
        self.edge_diff = ed;
    }

    /// Builds a fresh edge hierarchy from the current integer state.
    pub(crate) fn take_edge_hierarchy(&mut self) -> Hierarchy {
        let mut fh = Hierarchy::default();
        let fo = std::mem::take(&mut self.face_edge_orients);
        let fi = std::mem::take(&mut self.face_edge_ids);
        let ed = std::mem::take(&mut self.edge_diff);
        fh.downsample_edge_graph(fo, fi, ed, &self.allow_changes, -1);
        fh
    }

    pub(crate) fn restore_edge_hierarchy(&mut self, fh: &mut Hierarchy) {
        let (fo, fi, ed) = fh.update_graph_value();
        self.face_edge_orients = fo;
        self.face_edge_ids = fi;
        self.edge_diff = ed;
    }

    pub fn fix_flip_hierarchy(&mut self) {
        let mut fh = self.take_edge_hierarchy();
        fh.fix_flip();
        self.restore_edge_hierarchy(&mut fh);
    }

    pub fn fix_flip_sat(&mut self) {
        if !self.flag_aggresive_sat {
            return;
        }
        log::debug!("Solving SAT!");
        for threshold in 1..=4 {
            let mut fh = self.take_edge_hierarchy();
            let mut nflip = 0;
            let start = 5.min(fh.fq.len() - 1);
            for depth in (0..=start).rev() {
                nflip = fh.fix_flip_sat(depth, threshold);
                if depth > 0 {
                    fh.push_downward_flip(depth);
                }
                if nflip == 0 {
                    break;
                }
            }
            self.restore_edge_hierarchy(&mut fh);
            if nflip == 0 {
                break;
            }
        }
    }
}
