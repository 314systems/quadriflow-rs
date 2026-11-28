//! Quad mesh extraction and clean-up (`AdvancedExtractQuad`,
//! `BuildTriangleManifold`, `FixHoles`, `FixValence`).

use crate::dedge::compute_direct_graph;
use crate::disjoint::DisjointTree;
use crate::hierarchy::build_e2e_from_e2f;
use crate::math::*;
use crate::parametrizer::Parametrizer;
use rustc_hash::FxHashMap;
use std::collections::{BTreeMap, BinaryHeap, VecDeque};

impl Parametrizer {
    pub(crate) fn rebuild_quad_graph(&mut self) {
        let g = compute_direct_graph::<4>(self.o_compact.len(), &self.f_compact);
        self.v2e_compact = g.v2e;
        self.e2e_compact = g.e2e;
        self.boundary_compact = g.boundary;
        self.non_manifold_compact = g.non_manifold;
    }

    pub fn advanced_extract_quad(&mut self) {
        let mut fh = self.take_edge_hierarchy();
        let nv = self.hierarchy.v[0].len();
        let mut tree = DisjointTree::new(nv);
        {
            let diffs = &fh.edge_diff[0];
            for (i, d) in diffs.iter().enumerate() {
                if d.is_zero() {
                    tree.merge(
                        self.edge_values[i].x as usize,
                        self.edge_values[i].y as usize,
                    );
                }
            }
        }
        tree.build_compact_parent();
        let last = fh.f2e.len() - 1;
        let f2e = fh.f2e[last].clone();
        let e2f = fh.e2f[last].clone();
        let edge_diff = fh.edge_diff[last].clone();

        let nfaces = self.hierarchy.f.len();
        let mut face = vec![0usize; f2e.len()];
        for i in 0..nfaces {
            let mut t = i as i32;
            for map in &fh.to_upper_faces {
                t = map[t as usize];
                if t < 0 {
                    break;
                }
            }
            if t >= 0 {
                face[t as usize] = i;
            }
        }
        self.restore_edge_hierarchy(&mut fh);

        let h = &self.hierarchy;
        let (o, q, n) = (&h.o[0], &h.q[0], &h.n[0]);
        let num_v = tree.compact_num();
        self.vset = vec![Vec::new(); num_v];
        self.o_compact = vec![Vector3::ZERO; num_v];
        self.q_compact = vec![Vector3::ZERO; num_v];
        self.n_compact = vec![Vector3::ZERO; num_v];
        let mut counter = vec![0.0f64; num_v];
        for i in 0..o.len() {
            let cv = tree.index(i);
            self.vset[cv].push(i as i32);
            self.o_compact[cv] += o[i];
            self.n_compact[cv] = (self.n_compact[cv] * counter[cv] + n[i]).normalized();
            if counter[cv] == 0.0 {
                self.q_compact[cv] = q[i];
            } else {
                let pairs = compat_orientation_extrinsic_4(
                    self.q_compact[cv],
                    self.n_compact[cv],
                    q[i],
                    n[i],
                );
                self.q_compact[cv] = (pairs.0 * counter[cv] + pairs.1).normalized();
            }
            counter[cv] += 1.0;
        }
        for i in 0..num_v {
            self.o_compact[i] /= counter[i];
        }
        self.disjoint_tree = tree;
        self.build_triangle_manifold(&face, &f2e, &e2f, &edge_diff);
    }

    fn build_triangle_manifold(
        &mut self,
        face: &[usize],
        f2e: &[Vector3i],
        e2f: &[[i32; 2]],
        edge_diff: &[Vector2i],
    ) {
        let f = &self.hierarchy.f;
        let mut e2e = build_e2e_from_e2f(f2e, e2f);

        let mut tv: Vec<[i32; 3]> = vec![[-1; 3]; f2e.len()];
        let mut num_v: i32 = 0;
        let mut nn: Vec<Vector3> = Vec::new();
        let mut qq: Vec<Vector3> = Vec::new();
        let mut oo: Vec<Vector3> = Vec::new();
        let mut vs: Vec<Vec<i32>> = Vec::new();
        for i in 0..f2e.len() {
            for j in 0..3 {
                if tv[i][j] != -1 {
                    continue;
                }
                let fi = face[i];
                let vtx = self.disjoint_tree.index(f[fi][j] as usize);
                vs.push(self.vset[vtx].clone());
                qq.push(self.q_compact[vtx]);
                nn.push(self.n_compact[vtx]);
                oo.push(self.o_compact[vtx]);
                let deid0 = (i * 3 + j) as i32;
                let mut deid = deid0;
                loop {
                    tv[(deid / 3) as usize][(deid % 3) as usize] = num_v;
                    deid = e2e[(deid / 3 * 3 + (deid + 2) % 3) as usize];
                    if deid == deid0 || deid == -1 {
                        break;
                    }
                }
                if deid == -1 {
                    deid = deid0;
                    loop {
                        deid = e2e[deid as usize];
                        if deid == -1 {
                            break;
                        }
                        deid = deid / 3 * 3 + (deid + 1) % 3;
                        tv[(deid / 3) as usize][(deid % 3) as usize] = num_v;
                    }
                }
                num_v += 1;
            }
        }

        let degenerate = |pt: &[i32; 3]| pt[0] == pt[1] || pt[1] == pt[2] || pt[2] == pt[0];
        loop {
            let num_v0 = num_v;
            let mut vert_to_dedge: Vec<Vec<i32>> = vec![Vec::new(); num_v as usize];
            for i in 0..tv.len() {
                if degenerate(&tv[i]) {
                    for j in 0..3 {
                        let t = e2e[i * 3 + j];
                        if t != -1 {
                            e2e[t as usize] = -1;
                        }
                    }
                    for j in 0..3 {
                        e2e[i * 3 + j] = -1;
                    }
                } else {
                    for j in 0..3 {
                        vert_to_dedge[tv[i][j] as usize].push((i * 3 + j) as i32);
                    }
                }
            }
            let mut colors = vec![-1i32; tv.len() * 3];
            for i in 0..vert_to_dedge.len() {
                let mut num_color: i32 = 0;
                for j in 0..vert_to_dedge[i].len() {
                    let deid_start = vert_to_dedge[i][j];
                    if colors[deid_start as usize] != -1 {
                        continue;
                    }
                    let mut l: VecDeque<i32> = VecDeque::new();
                    let deid0 = deid_start;
                    let mut deid = deid_start;
                    loop {
                        l.push_back(deid);
                        deid = deid / 3 * 3 + (deid + 2) % 3;
                        deid = e2e[deid as usize];
                        if deid == -1 || deid == deid0 {
                            break;
                        }
                    }
                    if deid == -1 {
                        deid = deid0;
                        loop {
                            deid = e2e[deid as usize];
                            if deid == -1 {
                                break;
                            }
                            deid = deid / 3 * 3 + (deid + 1) % 3;
                            if deid == deid0 {
                                break;
                            }
                            l.push_front(deid);
                        }
                    }
                    let dedges: Vec<i32> = l.into();
                    let mut loc: BTreeMap<(i32, i32), usize> = BTreeMap::new();
                    let mut deid_colors = vec![num_color; dedges.len()];
                    num_color += 1;
                    for jj in 0..dedges.len() {
                        let de = dedges[jj];
                        colors[de as usize] = 0;
                        let v1 = tv[(de / 3) as usize][(de % 3) as usize];
                        let v2 = tv[(de / 3) as usize][((de + 1) % 3) as usize];
                        let pt = (v1, v2);
                        if let Some(&s) = loc.get(&pt) {
                            for k in s..jj {
                                let de1 = dedges[k];
                                let v11 = tv[(de1 / 3) as usize][(de1 % 3) as usize];
                                let v12 = tv[(de1 / 3) as usize][((de1 + 1) % 3) as usize];
                                loc.remove(&(v11, v12));
                                deid_colors[k] = num_color;
                            }
                            num_color += 1;
                        }
                        loc.insert(pt, jj);
                    }
                    for (jj, &de) in dedges.iter().enumerate() {
                        let color = deid_colors[jj];
                        if color > 0 {
                            tv[(de / 3) as usize][(de % 3) as usize] = num_v + color - 1;
                        }
                    }
                }
                if num_color > 1 {
                    for _ in 0..num_color - 1 {
                        vs.push(vs[i].clone());
                        oo.push(oo[i]);
                        nn.push(nn[i]);
                        qq.push(qq[i]);
                    }
                    num_v += num_color - 1;
                }
            }
            if num_v == num_v0 {
                break;
            }
        }

        let mut triangle_edges: Vec<Vector3i> = Vec::new();
        let mut kept: Vec<[i32; 3]> = Vec::new();
        for i in 0..tv.len() {
            if degenerate(&tv[i]) {
                continue;
            }
            kept.push(tv[i]);
            triangle_edges.push(f2e[i]);
        }

        let mut quads: BTreeMap<DEdge, ([i32; 3], [i32; 3])> = BTreeMap::new();
        for i in 0..kept.len() {
            for j in 0..3 {
                let e = triangle_edges[i][j] as usize;
                let v1 = kept[i][j];
                let v2 = kept[i][(j + 1) % 3];
                let v3 = kept[i][(j + 2) % 3];
                if edge_diff[e][0].abs() == 1 && edge_diff[e][1].abs() == 1 {
                    let edge = DEdge::new(v1, v2);
                    match quads.get_mut(&edge) {
                        Some(entry) => entry.1 = [v1, v2, v3],
                        None => {
                            quads.insert(edge, ([v1, v2, v3], [-1, -1, -1]));
                        }
                    }
                }
            }
        }
        for p in quads.values() {
            if p.1[0] != -1 && p.0[2] != p.1[2] {
                self.f_compact.push([p.0[1], p.0[2], p.0[0], p.1[2]]);
            }
        }
        self.vset = vs;
        self.o_compact = oo;
        self.n_compact = nn;
        self.q_compact = qq;
        self.rebuild_quad_graph();

        loop {
            let before = self.f_compact.len();
            self.f_compact.retain(|q| {
                for j in 0..3 {
                    for k in j + 1..4 {
                        if q[j] == q[k] {
                            return false;
                        }
                    }
                }
                true
            });
            if self.f_compact.len() == before {
                break;
            }
            self.rebuild_quad_graph();
        }
        self.fix_holes();
        self.rebuild_quad_graph();
    }

    /// Minimum corner-angle energy over quadrangulations using the loop's
    /// vertices. Odd loops cannot be filled without introducing a vertex.
    /// Interval dynamic programming takes O(n^4) time and O(n^2) space.
    pub fn quad_energy(&self, loop_vertices: &[i32], res_quads: &mut Vec<Vector4i>) -> f64 {
        res_quads.clear();
        let len = loop_vertices.len();
        if len < 4 {
            return 0.0;
        }
        if !len.is_multiple_of(2) {
            return f64::INFINITY;
        }
        let quad_energy = |quad: [i32; 4]| {
            let mut energy = 0.0;
            for j in 0..4 {
                let v0 = quad[j] as usize;
                let v2 = quad[(j + 1) % 4] as usize;
                let v1 = quad[(j + 3) % 4] as usize;
                let pt1 = (self.o_compact[v1] - self.o_compact[v0]).normalized();
                let pt2 = (self.o_compact[v2] - self.o_compact[v0]).normalized();
                let n = pt1.cross(pt2);
                let mut sina = n.norm();
                if n.dot(self.n_compact[v0]) < 0.0 {
                    sina = -sina;
                }
                let cosa = pt1.dot(pt2);
                let mut angle = sina.atan2(cosa) / PI * 180.0;
                if angle < 0.0 {
                    angle += 360.0;
                }
                energy += angle * angle;
            }
            energy
        };
        // Each quad incident to the closing edge (end, start) leaves three
        // smaller intervals. Adjacent endpoints need no face and cost zero.
        let mut costs = vec![0.0; len * len];
        let mut splits = vec![None; len * len];
        for span in (3..len).step_by(2) {
            for start in 0..len - span {
                let end = start + span;
                let slot = start * len + end;
                costs[slot] = f64::INFINITY;
                for a in (start + 1..end - 1).step_by(2) {
                    for b in (a + 1..end).step_by(2) {
                        let energy = quad_energy([
                            loop_vertices[start],
                            loop_vertices[a],
                            loop_vertices[b],
                            loop_vertices[end],
                        ]) + costs[start * len + a]
                            + costs[a * len + b]
                            + costs[b * len + end];
                        if energy < costs[slot] {
                            costs[slot] = energy;
                            splits[slot] = Some((a, b));
                        }
                    }
                }
            }
        }
        let mut pending = vec![(0, len - 1)];
        while let Some((start, end)) = pending.pop() {
            if let Some((a, b)) = splits[start * len + end] {
                res_quads.push([
                    loop_vertices[start],
                    loop_vertices[end],
                    loop_vertices[b],
                    loop_vertices[a],
                ]);
                pending.extend([(b, end), (a, b), (start, a)]);
            }
        }
        costs[len - 1]
    }

    fn fix_holes_loop(&mut self, loop_vertices: &[i32]) {
        let mut loop_vertices_array: Vec<Vec<i32>> = Vec::new();
        let mut map_loops: FxHashMap<i32, usize> = FxHashMap::default();
        for i in 0..loop_vertices.len() {
            if let Some(&j) = map_loops.get(&loop_vertices[i]) {
                loop_vertices_array.push(Vec::new());
                if i - j > 3 && (i - j) % 2 == 0 {
                    for k in j..i {
                        if map_loops.remove(&loop_vertices[k]).is_some() {
                            loop_vertices_array
                                .last_mut()
                                .unwrap()
                                .push(loop_vertices[k]);
                        }
                    }
                }
            }
            map_loops.insert(loop_vertices[i], i);
        }
        if map_loops.len() >= 3 {
            let mut lv = Vec::new();
            for &v in loop_vertices {
                if map_loops.remove(&v).is_some() {
                    lv.push(v);
                }
            }
            loop_vertices_array.push(lv);
        }
        for lv in &loop_vertices_array {
            if lv.is_empty() {
                return;
            }
            let mut quads: Vec<Vector4i> = Vec::new();
            self.quad_energy(lv, &mut quads);
            for p in quads {
                let flag = (0..4).any(|j| self.quad_edges.contains(&(p[j], p[(j + 1) % 4])));
                if !flag {
                    for j in 0..4 {
                        self.quad_edges.insert((p[j], p[(j + 1) % 4]));
                    }
                    self.f_compact.push(p);
                }
            }
        }
    }

    pub fn fix_holes(&mut self) {
        // The sets retain provenance through edge collapse and vertex splits.
        // Protect any loop touching an input boundary; other extraction holes
        // on the same mesh can still be repaired.
        let protected: Vec<bool> = if self.flag_preserve_boundary {
            self.vset
                .iter()
                .map(|vertices| {
                    vertices.is_empty()
                        || vertices
                            .iter()
                            .any(|&v| self.boundary.get(v as usize).copied().unwrap_or(true))
                })
                .collect()
        } else {
            Vec::new()
        };
        for face in &self.f_compact {
            for j in 0..4 {
                self.quad_edges.insert((face[j], face[(j + 1) % 4]));
            }
        }
        let e2e = self.e2e_compact.clone();
        let mut detected_boundary = vec![false; e2e.len()];
        for i in 0..e2e.len() {
            if detected_boundary[i] || e2e[i] != -1 {
                continue;
            }
            let mut loop_edges: Vec<usize> = Vec::new();
            let mut current_e = i;
            let mut guard = 0usize;
            while !detected_boundary[current_e] {
                detected_boundary[current_e] = true;
                loop_edges.push(current_e);
                current_e = current_e / 4 * 4 + (current_e + 1) % 4;
                while e2e[current_e] != -1 {
                    current_e = e2e[current_e] as usize;
                    current_e = current_e / 4 * 4 + (current_e + 1) % 4;
                    guard += 1;
                    if guard > e2e.len() {
                        break;
                    }
                }
                if guard > e2e.len() {
                    break;
                }
            }
            if guard > e2e.len() {
                continue;
            }
            let loop_vertices: Vec<i32> = loop_edges
                .iter()
                .map(|&e| self.f_compact[e / 4][e % 4])
                .collect();
            if self.flag_preserve_boundary
                && (protected.len() != self.o_compact.len()
                    || loop_vertices.iter().any(|&v| protected[v as usize]))
            {
                continue;
            }
            if loop_vertices.len() < 25 {
                self.fix_holes_loop(&loop_vertices);
            }
        }
    }

    /// Walks the outgoing edges of vertex `deid0`'s origin, rotating with
    /// `(deid + 3) % 4` and E2E, until returning or reaching a boundary.
    fn quad_valence(&self, i: usize) -> i32 {
        let deid0 = self.v2e_compact[i];
        if deid0 == -1 {
            return 0;
        }
        let mut deid = deid0;
        let mut count = 0;
        loop {
            count += 1;
            let deid1 = self.e2e_compact[deid as usize];
            if deid1 == -1 {
                count += 1;
                break;
            }
            deid = deid1 / 4 * 4 + (deid1 + 1) % 4;
            if deid == deid0 {
                break;
            }
        }
        count
    }

    pub fn fix_valence(&mut self) {
        // Remove valence 2
        loop {
            let mut update = false;
            let nvc = self.v2e_compact.len();
            let mut marks = vec![false; nvc];
            let mut erased_f = vec![false; self.f_compact.len()];
            for i in 0..nvc {
                let deid0 = self.v2e_compact[i];
                if marks[i] || deid0 == -1 {
                    continue;
                }
                let mut deid = deid0;
                let mut dedges: Vec<i32> = Vec::new();
                loop {
                    dedges.push(deid);
                    let deid1 = deid / 4 * 4 + (deid + 3) % 4;
                    deid = self.e2e_compact[deid1 as usize];
                    if deid == deid0 || deid == -1 {
                        break;
                    }
                }
                if dedges.len() == 2 {
                    let fa = self.f_compact[(dedges[0] / 4) as usize];
                    let fb = self.f_compact[(dedges[1] / 4) as usize];
                    let v1 = fa[((dedges[0] + 1) % 4) as usize];
                    let v2 = fa[((dedges[0] + 2) % 4) as usize];
                    let v3 = fb[((dedges[1] + 1) % 4) as usize];
                    let v4 = fb[((dedges[1] + 2) % 4) as usize];
                    if marks[v1 as usize]
                        || marks[v2 as usize]
                        || marks[v3 as usize]
                        || marks[v4 as usize]
                    {
                        continue;
                    }
                    for vv in [v1, v2, v3, v4] {
                        marks[vv as usize] = true;
                    }
                    if v1 == v2 || v1 == v3 || v1 == v4 || v2 == v3 || v2 == v4 || v3 == v4 {
                        erased_f[(dedges[0] / 4) as usize] = true;
                    } else {
                        self.f_compact[(dedges[0] / 4) as usize] = [v1, v2, v3, v4];
                    }
                    erased_f[(dedges[1] / 4) as usize] = true;
                    update = true;
                }
            }
            if update {
                let mut k = 0;
                self.f_compact.retain(|_| {
                    let keep = !erased_f[k];
                    k += 1;
                    keep
                });
                self.rebuild_quad_graph();
            } else {
                break;
            }
        }

        // Split non-manifold vertices (vertices with several face fans).
        let mut v_dedges: Vec<Vec<usize>> = vec![Vec::new(); self.v2e_compact.len()];
        for (i, face) in self.f_compact.iter().enumerate() {
            for j in 0..4 {
                v_dedges[face[j] as usize].push(i * 4 + j);
            }
        }
        let mut top = self.v2e_compact.len();
        for i in 0..v_dedges.len() {
            let mut groups: BTreeMap<usize, usize> = BTreeMap::new();
            let mut group_id = 0;
            for &deid_start in &v_dedges[i] {
                if groups.contains_key(&deid_start) {
                    continue;
                }
                let deid0 = deid_start as i32;
                let mut deid = deid0;
                loop {
                    groups.insert(deid as usize, group_id);
                    deid = deid / 4 * 4 + (deid + 3) % 4;
                    deid = self.e2e_compact[deid as usize];
                    if deid == deid0 || deid == -1 {
                        break;
                    }
                }
                if deid == -1 {
                    deid = deid0;
                    while self.e2e_compact[deid as usize] != -1 {
                        deid = self.e2e_compact[deid as usize];
                        deid = deid / 4 * 4 + (deid + 1) % 4;
                        groups.insert(deid as usize, group_id);
                    }
                }
                group_id += 1;
            }
            if group_id > 1 {
                for (&de, &g) in &groups {
                    if g >= 1 {
                        self.f_compact[de / 4][de % 4] = (top - 1 + g) as i32;
                    }
                }
                for _ in 1..group_id {
                    self.vset.push(self.vset[i].clone());
                    self.n_compact.push(self.n_compact[i]);
                    self.q_compact.push(self.q_compact[i]);
                    self.o_compact.push(self.o_compact[i]);
                }
                top = self.o_compact.len();
            }
        }
        self.rebuild_quad_graph();

        // Decrease valence
        loop {
            let mut update = false;
            let nvc = self.v2e_compact.len();
            let mut marks = vec![false; nvc];
            let valences: Vec<i32> = (0..nvc).map(|i| self.quad_valence(i)).collect();
            let mut prior_queue: BinaryHeap<(i32, usize)> = BinaryHeap::new();
            for (i, &v) in valences.iter().enumerate() {
                if v > 5 {
                    prior_queue.push((v, i));
                }
            }
            while let Some((val, vi)) = prior_queue.pop() {
                if marks[vi] {
                    continue;
                }
                let deid0 = self.v2e_compact[vi];
                if deid0 == -1 {
                    continue;
                }
                let mut deid = deid0;
                let mut loop_vertices: Vec<i32> = Vec::new();
                let mut loop_dedges: Vec<i32> = Vec::new();
                let mut marked = false;
                loop {
                    let vv = self.f_compact[(deid / 4) as usize][((deid + 1) % 4) as usize];
                    loop_dedges.push(deid);
                    loop_vertices.push(vv);
                    if (vv as usize) < marks.len() && marks[vv as usize] {
                        marked = true;
                    }
                    let deid1 = self.e2e_compact[deid as usize];
                    if deid1 == -1 {
                        // Like the original, `deid` keeps the last dedge here, so
                        // boundary vertices also take the splitting branch below.
                        break;
                    }
                    deid = deid1 / 4 * 4 + (deid1 + 1) % 4;
                    if deid == deid0 {
                        break;
                    }
                }
                if marked {
                    continue;
                }
                let nlv = loop_vertices.len();
                let new_v = self.o_compact.len() as i32;
                {
                    let step = ((val + 1) / 2) as usize;
                    let mut min_val = (i32::MAX, i32::MAX);
                    let mut split_idx: usize = usize::MAX;
                    for k in 0..nlv {
                        if k + step >= nlv {
                            continue;
                        }
                        let mut v1 = valences[loop_vertices[k] as usize];
                        let mut v2 = valences[loop_vertices[k + step] as usize];
                        if v1 < v2 {
                            std::mem::swap(&mut v1, &mut v2);
                        }
                        let key = (v1, v2);
                        if key < min_val {
                            min_val = key;
                            split_idx = k + 1;
                        }
                    }
                    if split_idx == usize::MAX || min_val.0 >= val {
                        continue;
                    }
                    update = true;
                    for id in split_idx..split_idx + step {
                        let de = loop_dedges[id % nlv];
                        self.f_compact[(de / 4) as usize][(de % 4) as usize] = new_v;
                    }
                    self.f_compact.push([
                        new_v,
                        loop_vertices[(split_idx + nlv - 1) % nlv],
                        vi as i32,
                        loop_vertices[(split_idx + step - 1 + nlv) % nlv],
                    ]);
                }
                marks[vi] = true;
                for &lv in &loop_vertices {
                    if (lv as usize) < marks.len() {
                        marks[lv as usize] = true;
                    }
                }
                self.vset.push(self.vset[vi].clone());
                self.o_compact.push(self.o_compact[vi]);
                self.n_compact.push(self.n_compact[vi]);
                self.q_compact.push(self.q_compact[vi]);
            }
            if !update {
                break;
            }
            self.rebuild_quad_graph();
        }

        // Remove zero valence
        let mut used = vec![false; self.v2e_compact.len()];
        for face in &self.f_compact {
            for &vv in face {
                used[vv as usize] = true;
            }
        }
        let mut top = 0;
        let mut compact_indices = vec![0i32; used.len()];
        for i in 0..used.len() {
            if !used[i] {
                continue;
            }
            self.n_compact[top] = self.n_compact[i];
            self.o_compact[top] = self.o_compact[i];
            self.q_compact[top] = self.q_compact[i];
            self.vset.swap(top, i);
            compact_indices[i] = top as i32;
            top += 1;
        }
        for face in self.f_compact.iter_mut() {
            for vv in face.iter_mut() {
                *vv = compact_indices[*vv as usize];
            }
        }
        self.n_compact.truncate(top);
        self.o_compact.truncate(top);
        self.q_compact.truncate(top);
        self.vset.truncate(top);
        self.rebuild_quad_graph();
    }

    /// Output vertices in the original coordinate frame.
    pub fn output_vertices(&self) -> Vec<Vector3> {
        self.o_compact
            .iter()
            .map(|&o| o * self.normalize_scale + self.normalize_offset)
            .collect()
    }
}
