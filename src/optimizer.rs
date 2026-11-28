//! Field optimizers (`optimizer.cpp`).

use crate::disjoint::DisjointTree;
use crate::flow::{
    EcMaxFlowHelper, MaxFlowAlgorithm, MaxFlowHelper, MaxFlowSolver, MinCostFlowHelper,
};
use crate::hierarchy::Hierarchy;
use crate::math::*;
use crate::solver::{SymmetricSolver, solve_triplets};
use faer::sparse::Triplet;
use rayon::prelude::*;
use rustc_hash::FxHashMap;
use std::collections::{BTreeMap, BTreeSet, VecDeque};

/// Minimum number of vertices per parallel task.
const PAR_CHUNK: usize = 256;

pub type SharpConstraints = BTreeMap<i32, (Vector3, Vector3)>;

fn to_triplets(entries: &[FxHashMap<usize, f64>]) -> Vec<Triplet<usize, usize, f64>> {
    let mut t = Vec::with_capacity(entries.iter().map(|e| e.len()).sum());
    for (i, row) in entries.iter().enumerate() {
        for (&j, &v) in row {
            t.push(Triplet::new(i, j, v));
        }
    }
    t
}

fn add_entry(entries: &mut [FxHashMap<usize, f64>], i: usize, j: usize, v: f64) {
    *entries[i].entry(j).or_insert(0.0) += v;
}

pub fn optimize_orientations(h: &mut Hierarchy) {
    let level_iterations = 6;
    let levels = h.n.len();
    for level in (0..levels).rev() {
        {
            let adj = &h.adj[level];
            let n = &h.n[level];
            let cq = &h.cq[level];
            let cqw = &h.cqw[level];
            let q = &mut h.q[level];
            let phases = &h.phases[level];
            for _ in 0..level_iterations {
                for p in phases {
                    // Vertices of one phase are never adjacent, so they can be
                    // updated in parallel with the same result as sequentially.
                    let q_ref: &[Vector3] = q;
                    let updates: Vec<(usize, Vector3)> = p
                        .par_iter()
                        .with_min_len(PAR_CHUNK)
                        .filter_map(|&i| {
                            let q = q_ref;
                            let i = i as usize;
                            let n_i = n[i];
                            let mut weight_sum = 0.0f64;
                            let mut sum = q[i];
                            for link in &adj[i] {
                                let j = link.id as usize;
                                let weight = link.weight;
                                if weight == 0.0 {
                                    continue;
                                }
                                let (a, b) = compat_orientation_extrinsic_4(sum, n_i, q[j], n[j]);
                                sum = a * weight_sum + b * weight;
                                sum -= n_i * n_i.dot(sum);
                                weight_sum += weight;
                                let norm = sum.norm();
                                if norm > RCPOVERFLOW {
                                    sum /= norm;
                                }
                            }
                            if !cqw.is_empty() {
                                let cw = cqw[i];
                                if cw != 0.0 {
                                    let (a, b) =
                                        compat_orientation_extrinsic_4(sum, n_i, cq[i], n_i);
                                    sum = a * (1.0 - cw) + b * cw;
                                    sum -= n_i * n_i.dot(sum);
                                    // `float norm` in the original
                                    let norm = sum.norm() as f32 as f64;
                                    if norm > RCPOVERFLOW {
                                        sum /= norm;
                                    }
                                }
                            }
                            (weight_sum > 0.0).then_some((i, sum))
                        })
                        .collect();
                    for (i, v) in updates {
                        q[i] = v;
                    }
                }
            }
        }
        if level > 0 {
            let (lower, upper) = h.q.split_at_mut(level);
            let src = &upper[0];
            let dest = &mut lower[level - 1];
            let to_upper = &h.to_upper[level - 1];
            let n = &h.n[level - 1];
            for i in 0..src.len() {
                for k in 0..2 {
                    let d = to_upper[i][k];
                    if d == -1 {
                        continue;
                    }
                    let d = d as usize;
                    let q = src[i];
                    let nn = n[d];
                    dest[d] = q - nn * nn.dot(q);
                }
            }
        }
    }

    for l in 0..levels.saturating_sub(1) {
        let (lower, upper) = h.q.split_at_mut(l + 1);
        let q = &lower[l];
        let q_next = &mut upper[0];
        let n = &h.n[l];
        let n_next = &h.n[l + 1];
        for (i, upper) in h.to_upper[l].iter().enumerate() {
            let q0 = q[upper[0] as usize];
            let n0 = n[upper[0] as usize];
            let mut qq = if upper[1] != -1 {
                let q1 = q[upper[1] as usize];
                let n1 = n[upper[1] as usize];
                let (a, b) = compat_orientation_extrinsic_4(q0, n0, q1, n1);
                a + b
            } else {
                q0
            };
            let nn = n_next[i];
            qq -= nn * nn.dot(qq);
            if qq.squared_norm() > RCPOVERFLOW {
                qq.normalize();
            }
            q_next[i] = qq;
        }
    }
}

pub fn optimize_scale(h: &mut Hierarchy, rho: &[f64], adaptive: bool) {
    let nv = h.v[0].len();
    if adaptive {
        let n = &h.n[0];
        let q = &h.q[0];
        let v = &h.v[0];
        let k = &h.k[0];
        let f = &h.f;
        let s = &mut h.s[0];
        for i in 0..nv {
            for j in 0..2 {
                s[i][j] = 1.0;
                let sc1 = (0.75 * s[i][j]).max(rho[i] / h.scale);
                s[i][j] = s[i][j].min(sc1);
            }
        }
        let mut entries: Vec<BTreeMap<usize, f64>> = vec![BTreeMap::new(); nv * 2];
        let lambda = 1.0;
        for (i, e) in entries.iter_mut().enumerate() {
            e.insert(i, lambda);
        }
        for face in f {
            for j in 0..3 {
                let v1 = face[j] as usize;
                let v2 = face[(j + 1) % 3] as usize;
                let diff = v[v2] - v[v1];
                let q_1 = q[v1];
                let q_2 = q[v2];
                let n_1 = n[v1];
                let n_2 = n[v2];
                let q_1_y = n_1.cross(q_1);
                let index = compat_orientation_extrinsic_index_4(q_1, n_1, q_2, n_2);
                let v1_x = v1 * 2;
                let v1_y = v1 * 2 + 1;
                let (mut v2_x, mut v2_y) = (v2 * 2, v2 * 2 + 1);
                let dx = diff.dot(q_1);
                let dy = diff.dot(q_1_y);
                let kx_g = k[v1][0];
                let ky_g = k[v1][1];
                if index.0 % 2 != index.1 % 2 {
                    std::mem::swap(&mut v2_x, &mut v2_y);
                }
                // fmin(fmax(.)) like the original: NaN maps to the lower bound.
                #[allow(clippy::manual_clamp)]
                let scale_x = (1.0 + kx_g * dy).max(0.3).min(3.0);
                #[allow(clippy::manual_clamp)]
                let scale_y = (1.0 + ky_g * dx).max(0.3).min(3.0);
                *entries[v2_x].entry(v2_x).or_insert(0.0) += 1.0;
                *entries[v1_x].entry(v1_x).or_insert(0.0) += scale_x * scale_x;
                *entries[v2_y].entry(v2_y).or_insert(0.0) += 1.0;
                *entries[v1_y].entry(v1_y).or_insert(0.0) += scale_y * scale_y;
                if let std::collections::btree_map::Entry::Vacant(e) = entries[v1_x].entry(v2_x) {
                    e.insert(-scale_x);
                    entries[v2_x].insert(v1_x, -scale_x);
                    entries[v1_y].insert(v2_y, -scale_y);
                    entries[v2_y].insert(v1_y, -scale_y);
                } else {
                    *entries[v1_x].get_mut(&v2_x).unwrap() -= scale_x;
                    *entries[v2_x].entry(v1_x).or_insert(0.0) -= scale_x;
                    *entries[v1_y].entry(v2_y).or_insert(0.0) -= scale_y;
                    *entries[v2_y].entry(v1_y).or_insert(0.0) -= scale_y;
                }
            }
        }
        let mut triplets = Vec::new();
        let mut rhs = vec![0.0; nv * 2];
        for (i, row) in entries.iter().enumerate() {
            rhs[i] = lambda * s[i / 2][i % 2];
            for (&j, &val) in row {
                triplets.push(Triplet::new(i, j, val));
            }
        }
        let result = solve_triplets(nv * 2, &triplets, &rhs);
        for i in 0..nv {
            s[i][0] = result[i * 2];
            s[i][1] = result[i * 2 + 1];
        }
    } else {
        for s in h.s[0].iter_mut() {
            *s = [1.0, 1.0];
        }
    }

    for l in 0..h.s.len().saturating_sub(1) {
        let (lower, upper) = h.s.split_at_mut(l + 1);
        let s = &lower[l];
        let s_next = &mut upper[0];
        for (i, up) in h.to_upper[l].iter().enumerate() {
            let mut q0 = s[up[0] as usize];
            if up[1] != -1 {
                let q1 = s[up[1] as usize];
                q0 = [(q0[0] + q1[0]) * 0.5, (q0[1] + q1[1]) * 0.5];
            }
            s_next[i] = q0;
        }
    }
}

pub fn optimize_positions(h: &mut Hierarchy, with_scale: bool) {
    let level_iterations = 6;
    let levels = h.adj.len();
    let m_scale = h.scale;
    for level in (0..levels).rev() {
        {
            let adj = &h.adj[level];
            let n = &h.n[level];
            let q = &h.q[level];
            let v = &h.v[level];
            let cq = &h.cq[level];
            let co = &h.co[level];
            let cow = &h.cow[level];
            let s = &h.s[level];
            let o = &mut h.o[level];
            let phases = &h.phases[level];
            let scale_at = |i: usize| {
                if with_scale {
                    Scale::new(m_scale * s[i][0], m_scale * s[i][1])
                } else {
                    Scale::uniform(m_scale)
                }
            };
            for _ in 0..level_iterations {
                for p in phases {
                    let o_ref: &[Vector3] = o;
                    let updates: Vec<(usize, Vector3)> = p
                        .par_iter()
                        .with_min_len(PAR_CHUNK)
                        .filter_map(|&i| {
                            let o = o_ref;
                            let i = i as usize;
                            let scale = scale_at(i);
                            let n_i = n[i];
                            let v_i = v[i];
                            let q_i = q[i].normalized();
                            let mut sum = o[i];
                            let mut weight_sum = 0.0f64;
                            for link in &adj[i] {
                                let j = link.id as usize;
                                let weight = link.weight;
                                if weight == 0.0 {
                                    continue;
                                }
                                let scale_j = scale_at(j);
                                let n_j = n[j];
                                let v_j = v[j];
                                let q_j = q[j].normalized();
                                let o_j = o[j];
                                let (a, b) = compat_position_extrinsic_4(
                                    v_i, n_i, q_i, sum, v_j, n_j, q_j, o_j, scale, scale_j,
                                );
                                sum = a * weight_sum + b * weight;
                                weight_sum += weight;
                                if weight_sum > RCPOVERFLOW {
                                    sum /= weight_sum;
                                }
                                sum -= n_i * n_i.dot(sum - v_i);
                            }
                            if !cow.is_empty() {
                                let cw = cow[i];
                                if cw != 0.0 {
                                    let c_o = co[i];
                                    let c_q = cq[i];
                                    let mut d = c_o - sum;
                                    d -= c_q * c_q.dot(d);
                                    sum += d * cw;
                                    sum -= n_i * n_i.dot(sum - v_i);
                                }
                            }
                            (weight_sum > 0.0)
                                .then(|| (i, position_round_4(sum, q_i, n_i, v_i, scale)))
                        })
                        .collect();
                    for (i, v) in updates {
                        o[i] = v;
                    }
                }
            }
        }
        if level > 0 {
            let (lower, upper) = h.o.split_at_mut(level);
            let src = &upper[0];
            let dest = &mut lower[level - 1];
            let to_upper = &h.to_upper[level - 1];
            let n = &h.n[level - 1];
            let v = &h.v[level - 1];
            for i in 0..src.len() {
                for k in 0..2 {
                    let d = to_upper[i][k];
                    if d == -1 {
                        continue;
                    }
                    let d = d as usize;
                    let mut o = src[i];
                    let nn = n[d];
                    o -= nn * nn.dot(o - v[d]);
                    dest[d] = o;
                }
            }
        }
    }
}

/// Inputs of `optimize_positions_dynamic` that describe the extracted quad mesh.
pub struct DynamicInput<'a> {
    pub f: &'a [[i32; 3]],
    pub v: &'a [Vector3],
    pub n: &'a [Vector3],
    pub q: &'a [Vector3],
    pub vset: &'a [Vec<i32>],
    pub f_compact: &'a [Vector4i],
    pub v2e_compact: &'a [i32],
    pub e2e_compact: &'a [i32],
    pub o2e: &'a BTreeMap<(i32, i32), i32>,
    pub sharp_o: &'a [i32],
    pub compact_sharp_constraints: &'a BTreeMap<i32, (Vector3, Vector3)>,
}

/// Final least-squares placement of the quad mesh vertices.
pub fn optimize_positions_dynamic(
    input: DynamicInput<'_>,
    o_compact: &mut [Vector3],
    diffs: &mut [Vector3],
    diff_count: &mut [i32],
) {
    let DynamicInput {
        f,
        v,
        n,
        q,
        vset,
        f_compact,
        v2e_compact,
        e2e_compact,
        o2e,
        sharp_o,
        compact_sharp_constraints,
    } = input;
    let o2e_get =
        |a: usize, b: usize| -> usize { *o2e.get(&(a as i32, b as i32)).unwrap_or(&0) as usize };

    let mut uncertain: BTreeSet<i32> = BTreeSet::new();
    for (&(a, b), &de) in o2e {
        if diff_count[de as usize] == 0 {
            uncertain.insert(a);
            uncertain.insert(b);
        }
    }
    let nc = o_compact.len();
    let mut vind = vec![-1i32; nc];
    let mut links: Vec<Vec<usize>> = vec![Vec::new(); nc];
    let mut dedges: Vec<Vec<usize>> = vec![Vec::new(); nc];
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); v.len()];
    for face in f {
        for j in 0..3 {
            adj[face[j] as usize].push(face[(j + 1) % 3] as usize);
        }
    }

    // BuildConnection
    for i in 0..nc {
        let deid0 = v2e_compact[i];
        if deid0 == -1 {
            continue;
        }
        let mut connection: VecDeque<usize> = VecDeque::new();
        let mut dedge: VecDeque<usize> = VecDeque::new();
        let mut deid = deid0;
        loop {
            connection
                .push_back(f_compact[(deid / 4) as usize][((deid + 1) % 4) as usize] as usize);
            dedge.push_back(deid as usize);
            deid = e2e_compact[(deid / 4 * 4 + (deid + 3) % 4) as usize];
            if deid == -1 || deid == deid0 {
                break;
            }
        }
        if deid == -1 {
            deid = deid0;
            loop {
                deid = e2e_compact[deid as usize];
                if deid == -1 {
                    break;
                }
                deid = deid / 4 * 4 + (deid + 1) % 4;
                connection
                    .push_front(f_compact[(deid / 4) as usize][((deid + 1) % 4) as usize] as usize);
                dedge.push_front(deid as usize);
            }
        }
        links[i] = connection.into();
        dedges[i] = dedge.into();
    }

    let mut solver = SymmetricSolver::default();
    let mut entries: Vec<FxHashMap<usize, f64>> = vec![FxHashMap::default(); nc * 2];
    let mut fixed_dim = vec![0i32; nc * 2];
    for (&idx, info) in compact_sharp_constraints {
        let idx = idx as usize;
        fixed_dim[idx * 2 + 1] = 1;
        if info.1.norm() < 0.5 {
            fixed_dim[idx * 2] = 1;
        }
    }
    let mut b = vec![0.0f64; nc * 2];
    let mut x = vec![0.0f64; nc * 2];
    let mut q_compact = vec![Vector3::ZERO; nc];
    let mut n_compact = vec![Vector3::ZERO; nc];
    let mut v_compact = vec![Vector3::ZERO; nc];

    let cos10 = (10.0f64 / 180.0 * PI).cos();
    let max_iter = 10;
    for iter in 0..max_iter {
        // FindNearest
        for i in 0..nc {
            if vind[i] == -1 {
                let mut min_dis = 1e30;
                let mut min_ind = -1i32;
                for &vv in &vset[i] {
                    let dis = (v[vv as usize] - o_compact[i]).squared_norm();
                    if dis < min_dis {
                        min_dis = dis;
                        min_ind = vv;
                    }
                }
                if min_ind > -1 {
                    vind[i] = min_ind;
                    let mi = min_ind as usize;
                    let x = (o_compact[i] - v[mi]).dot(n[mi]);
                    o_compact[i] -= n[mi] * x;
                }
            } else {
                let mut current_v = vind[i] as usize;
                let nn = n[current_v];
                let mut current_dis = (o_compact[i] - v[current_v]).squared_norm();
                loop {
                    let mut next_v: i32 = -1;
                    for &vv in &adj[current_v] {
                        if n[vv].dot(nn) < cos10 {
                            continue;
                        }
                        let dis = (o_compact[i] - v[vv]).squared_norm();
                        if dis < current_dis {
                            current_dis = dis;
                            next_v = vv as i32;
                        }
                    }
                    if next_v == -1 {
                        break;
                    }
                    // rotate ideal distance
                    let n1 = n[current_v];
                    let n2 = n[next_v as usize];
                    let axis = n1.cross(n2);
                    let len = axis.norm();
                    let angle = len.atan2(n1.dot(n2));
                    let m = Matrix3::angle_axis(angle, axis.normalized());
                    for &e in &dedges[i] {
                        diffs[e] = m.mul_vec(diffs[e]);
                    }
                    current_v = next_v as usize;
                }
                vind[i] = current_v as i32;
            }
        }

        // ComputeDistance
        {
            let mut unobserved: BTreeSet<i32> = BTreeSet::new();
            for (&(a, _), &de) in o2e {
                if diff_count[de as usize] == 0 {
                    unobserved.insert(a);
                }
            }
            loop {
                let mut update = false;
                let mut observed: BTreeSet<i32> = BTreeSet::new();
                for &p in &unobserved {
                    let pu = p as usize;
                    let edges: Vec<usize> = dedges[pu].clone();
                    let mut observations: Vec<i32> = Vec::with_capacity(edges.len());
                    let mut count = 0;
                    for &e in &edges {
                        if diff_count[e] != 0 {
                            count += 1;
                            observations.push(1);
                        } else {
                            observations.push(0);
                        }
                    }
                    if count <= 1 {
                        continue;
                    }
                    update = true;
                    observed.insert(p);
                    let len_e = edges.len();
                    for i in 0..observations.len() {
                        if observations[i] == 1 {
                            continue;
                        }
                        let mut j = i as isize;
                        let mut interp: VecDeque<usize> = VecDeque::new();
                        while observations[j as usize] == 0 {
                            interp.push_front(j as usize);
                            j -= 1;
                            if j < 0 {
                                j = len_e as isize - 1;
                            }
                        }
                        let mut j = (i + 1) % len_e;
                        while observations[j] == 0 {
                            interp.push_back(j);
                            j += 1;
                            if j == len_e {
                                j = 0;
                            }
                        }
                        let front = *interp.front().unwrap();
                        let back = *interp.back().unwrap();
                        let mut dl = diffs[edges[(front + len_e - 1) % len_e]];
                        let lenl = dl.norm();
                        let mut dr = diffs[edges[(back + 1) % len_e]];
                        let lenr = dr.norm();
                        dl /= lenl;
                        dr /= lenr;
                        let nrm = dl.cross(dr).normalized();
                        let mut angle = dl.cross(dr).norm().atan2(dl.dot(dr));
                        if angle < 0.0 {
                            angle += 2.0 * PI;
                        }
                        let nc_ = n[vind[pu] as usize];
                        if nrm.dot(nc_) < 0.0 {
                            angle = 2.0 * PI - angle;
                        }
                        let step = (lenr - lenl) / (interp.len() as f64 + 1.0);
                        angle /= interp.len() as f64 + 1.0;
                        let dlp = nc_.cross(dl).normalized();
                        let mut t = 0;
                        for &qi in &interp {
                            t += 1;
                            observations[qi] = 1;
                            let ad = angle * t as f64;
                            let e = edges[qi];
                            let re = e2e_compact[e];
                            diff_count[e] = 2;
                            diffs[e] = (dl * ad.cos() + dlp * ad.sin()) * (lenl + step * t as f64);
                            if re != -1 {
                                diff_count[re as usize] = 2;
                                diffs[re as usize] = -diffs[e];
                            }
                        }
                    }
                }
                if !update {
                    break;
                }
                for p in &observed {
                    unobserved.remove(p);
                }
            }
        }

        for row in &mut entries {
            row.clear();
        }
        b.fill(0.0);
        for i in 0..nc {
            let vi = vind[i] as usize;
            q_compact[i] = q[vi];
            n_compact[i] = n[vi];
            v_compact[i] = v[vi];
            if fixed_dim[i * 2 + 1] != 0
                && fixed_dim[i * 2] == 0
                && let Some(c) = compact_sharp_constraints.get(&(i as i32))
            {
                q_compact[i] = c.1;
                v_compact[i] = c.0;
            }
        }
        for i in 0..nc {
            let qq = q_compact[i];
            let q_y = n_compact[i].cross(qq);
            let d = o_compact[i] - v_compact[i];
            x[i * 2] = d.dot(qq);
            x[i * 2 + 1] = d.dot(q_y);
        }
        for i in 0..nc {
            let qx = q_compact[i];
            let qy = n_compact[i].cross(qx);
            for &j in &links[i] {
                let qx2 = q_compact[j];
                let qy2 = n_compact[j].cross(qx2);
                let de = o2e_get(i, j);
                let lambda = 1.0;
                let target_offset = diffs[de];
                let offset = v_compact[j] - v_compact[i];
                let c = target_offset - offset;
                let vid = [j * 2, j * 2 + 1, i * 2, i * 2 + 1];
                let weights = [qx2, qy2, -qx, -qy];
                for ii in 0..4 {
                    for jj in 0..4 {
                        add_entry(
                            &mut entries,
                            vid[ii],
                            vid[jj],
                            lambda * weights[ii].dot(weights[jj]),
                        );
                    }
                    b[vid[ii]] += lambda * weights[ii].dot(c);
                }
            }
        }

        // fix sharp edges
        for i in 0..entries.len() {
            if entries[i].is_empty() {
                entries[i].insert(i, 1.0);
                b[i] = x[i];
            }
            if fixed_dim[i] != 0 {
                b[i] = x[i];
                entries[i].clear();
                entries[i].insert(i, 1.0);
            } else {
                entries[i].retain(|&j, val| {
                    if fixed_dim[j] != 0 {
                        b[i] -= *val * x[j];
                        false
                    } else {
                        true
                    }
                });
            }
        }
        let triplets = to_triplets(&entries);
        let x_new = solver.solve(nc * 2, &triplets, &b);
        for i in 0..nc {
            let qq = q_compact[i];
            let q_y = n_compact[i].cross(qq);
            o_compact[i] = v_compact[i] + qq * x_new[i * 2] + q_y * x_new[i * 2 + 1];
        }

        // forgive my hack...
        if iter + 1 == max_iter {
            for _ in 0..5 {
                for i in 0..nc {
                    if sharp_o[i] != 0 {
                        continue;
                    }
                    if dedges[i].len() != 4 || uncertain.contains(&(i as i32)) {
                        let mut nrm = Vector3::ZERO;
                        let mut vsum = Vector3::ZERO;
                        let v0 = o_compact[i];
                        for &e in &dedges[i] {
                            let fe = f_compact[e / 4];
                            let v1 = o_compact[fe[(e + 1) % 4] as usize];
                            let v2 = o_compact[fe[(e + 3) % 4] as usize];
                            nrm += (v1 - v0).cross(v2 - v0);
                            vsum += v1;
                        }
                        nrm.normalize();
                        let mut offset = vsum / dedges[i].len() as f64 - v0;
                        offset -= nrm * offset.dot(nrm);
                        o_compact[i] += offset;
                    }
                }
            }
        }
    }
}

/// Positions along sharp feature curves (`optimize_positions_sharp`).
#[allow(clippy::too_many_arguments)]
pub fn optimize_positions_sharp(
    h: &mut Hierarchy,
    edge_values: &[DEdge],
    edge_diff: &[Vector2i],
    sharp_edges: &[i32],
    sharp_vertices: &BTreeSet<i32>,
    sharp_constraints: &mut SharpConstraints,
    with_scale: bool,
) {
    let v = &h.v[0];
    let f = &h.f;
    let q = &h.q[0];
    let n = &h.n[0];
    let s = &h.s[0];

    let mut tree = DisjointTree::new(v.len());
    for (i, d) in edge_diff.iter().enumerate() {
        if d.abs_sum() == 0 {
            tree.merge(edge_values[i].x as usize, edge_values[i].y as usize);
        }
    }
    tree.build_compact_parent();
    let mut compact_sharp_indices: BTreeMap<usize, usize> = BTreeMap::new();
    let mut compact_sharp_edges: BTreeSet<DEdge> = BTreeSet::new();
    for i in 0..sharp_edges.len() {
        if sharp_edges[i] == 1 {
            let v1 = tree.index(f[i / 3][i % 3] as usize);
            let v2 = tree.index(f[i / 3][(i + 1) % 3] as usize);
            compact_sharp_edges.insert(DEdge::new(v1 as i32, v2 as i32));
        }
    }
    for &vv in sharp_vertices {
        let p = tree.index(vv as usize);
        if !compact_sharp_indices.contains_key(&p) {
            let len = compact_sharp_indices.len();
            compact_sharp_indices.insert(p, len);
        }
    }
    let mut sharp_vertices_links: BTreeMap<i32, BTreeSet<i32>> = BTreeMap::new();
    for i in 0..sharp_edges.len() {
        if sharp_edges[i] != 0 {
            let v1 = f[i / 3][i % 3];
            let v2 = f[i / 3][(i + 1) % 3];
            sharp_vertices_links.entry(v1).or_default().insert(v2);
        }
    }
    let mut sharp_to_original_indices: Vec<Vec<i32>> =
        vec![Vec::new(); compact_sharp_indices.len()];
    for (&vv, set) in &sharp_vertices_links {
        if set.len() == 2 {
            continue;
        }
        let p = tree.index(vv as usize);
        if let Some(&c) = compact_sharp_indices.get(&p) {
            sharp_to_original_indices[c].push(vv);
        }
    }
    for (&vv, set) in &sharp_vertices_links {
        if set.len() != 2 {
            continue;
        }
        let p = tree.index(vv as usize);
        if let Some(&c) = compact_sharp_indices.get(&p) {
            sharp_to_original_indices[c].push(vv);
        }
    }
    for i in 0..v.len() {
        if sharp_vertices.contains(&(i as i32)) {
            continue;
        }
        let p = tree.index(i);
        if let Some(&c) = compact_sharp_indices.get(&p) {
            sharp_to_original_indices[c].push(i as i32);
        }
    }

    let num = sharp_to_original_indices.len();
    let mut links: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); num];
    for ev in edge_values.iter().take(edge_diff.len()) {
        let p1 = tree.index(ev.x as usize);
        let p2 = tree.index(ev.y as usize);
        if p1 == p2 || !compact_sharp_edges.contains(&DEdge::new(p1 as i32, p2 as i32)) {
            continue;
        }
        let (Some(&p1), Some(&p2)) = (
            compact_sharp_indices.get(&p1),
            compact_sharp_indices.get(&p2),
        ) else {
            continue;
        };
        links[p1].insert(p2);
        links[p2].insert(p1);
    }

    let mut new_positions: Vec<(i32, Vector3)> = Vec::new();
    let o = &h.o[0];
    let mut hash = vec![false; num];
    'chains: for i in 0..num {
        if hash[i] {
            continue;
        }
        if links[i].len() != 2 {
            continue;
        }
        let next_of = |vv: usize, prev_v: Option<usize>| -> usize {
            let mut next_v = usize::MAX;
            for &nv in &links[vv] {
                if Some(nv) != prev_v {
                    next_v = nv;
                }
            }
            next_v
        };
        let mut qv: Vec<usize> = vec![i];
        hash[i] = true;
        let mut vv = i;
        let mut prev_v: Option<usize> = None;
        let mut is_loop = false;
        while links[vv].len() == 2 {
            let next_v = next_of(vv, prev_v);
            if hash[next_v] {
                is_loop = true;
                break;
            }
            if links[next_v].len() == 2 {
                hash[next_v] = true;
            }
            qv.push(next_v);
            prev_v = Some(vv);
            vv = next_v;
        }
        if !is_loop && qv.len() >= 2 {
            let mut q1: Vec<usize> = Vec::new();
            let mut vv = i;
            let mut prev_v = Some(qv[1]);
            while links[vv].len() == 2 {
                let next_v = next_of(vv, prev_v);
                if hash[next_v] {
                    is_loop = true;
                    break;
                }
                if links[next_v].len() == 2 {
                    hash[next_v] = true;
                }
                q1.push(next_v);
                prev_v = Some(vv);
                vv = next_v;
            }
            q1.reverse();
            q1.extend_from_slice(&qv);
            qv = q1;
        }
        if qv.len() < 3 {
            continue;
        }
        if is_loop {
            qv.push(qv[0]);
        }
        for k in 0..qv.len() - 1 {
            if !links[qv[k]].contains(&qv[k + 1]) {
                log::warn!("optimize_positions_sharp: broken sharp chain");
                continue 'chains;
            }
        }
        let m = qv.len();
        let mut ov = vec![Vector3::ZERO; m];
        let mut new_o = vec![Vector3::ZERO; m];
        let mut sc = vec![0.0f64; m];
        for k in 0..m {
            let orig = &sharp_to_original_indices[qv[k]];
            if orig.is_empty() {
                continue;
            }
            let i0 = orig[0] as usize;
            ov[k] = o[i0];
            let qx = q[i0];
            let qy = n[i0].cross(qx);
            let dis = if k == 0 {
                match sharp_to_original_indices[qv[1]].first() {
                    Some(&fst) => o[fst as usize] - ov[k],
                    None => Vector3::ZERO,
                }
            } else {
                ov[k] - ov[k - 1]
            };
            sc[k] = if with_scale {
                if qx.dot(dis).abs() > qy.dot(dis).abs() {
                    s[i0][0]
                } else {
                    s[i0][1]
                }
            } else {
                1.0
            };
            new_o[k] = ov[k];
        }

        if is_loop {
            for k in 0..m {
                let dir = (ov[(k + 1) % m] - ov[(k + m - 1) % m]).normalized();
                for &ind in &sharp_to_original_indices[qv[k]] {
                    sharp_constraints.insert(ind, (ov[k], dir));
                }
            }
        } else {
            for k in 0..m {
                let mut dir = Vector3::ZERO;
                if k != 0 && k + 1 != m {
                    dir = (ov[k + 1] - ov[k - 1]).normalized();
                } else if links[qv[k]].len() == 1 {
                    dir = if k == 0 {
                        (ov[k + 1] - ov[k]).normalized()
                    } else {
                        (ov[k] - ov[k - 1]).normalized()
                    };
                }
                for &ind in &sharp_to_original_indices[qv[k]] {
                    sharp_constraints.insert(ind, (ov[k], dir));
                }
            }
        }

        let mut len = 0.0;
        let mut scale = 0.0;
        for k in 0..m - 1 {
            len += (ov[k + 1] - ov[k]).norm();
            scale += sc[k];
        }
        let next_m = m - 1;
        let mut left_norm = len * sc[0] / scale;
        let mut current_v = 0usize;
        let mut current_norm = (ov[1] - ov[0]).norm();
        for k in 1..next_m {
            while left_norm >= current_norm && current_v + 2 < m {
                left_norm -= current_norm;
                current_v += 1;
                current_norm = (ov[current_v + 1] - ov[current_v]).norm();
            }
            new_o[k] = (ov[current_v + 1] * left_norm + ov[current_v] * (current_norm - left_norm))
                / current_norm;
            ov[current_v] = new_o[k];
            current_norm -= left_norm;
            left_norm = len * sc[current_v] / scale;
        }
        for k in 0..m {
            for &vv in &sharp_to_original_indices[qv[k]] {
                new_positions.push((vv, new_o[k]));
            }
        }
    }
    let o = &mut h.o[0];
    for (vv, p) in new_positions {
        o[vv as usize] = p;
    }
}

/// Least-squares positions with fixed integer edge vectors
/// (`optimize_positions_fixed`).
pub fn optimize_positions_fixed(
    h: &mut Hierarchy,
    edge_values: &[DEdge],
    edge_diff: &[Vector2i],
    sharp_vertices: &BTreeSet<i32>,
    sharp_constraints: &SharpConstraints,
    with_scale: bool,
) {
    let m_scale = h.scale;
    let nv = h.v[0].len();
    let mut tree = DisjointTree::new(nv);
    for (i, d) in edge_diff.iter().enumerate() {
        if d.abs_sum() == 0 {
            tree.merge(edge_values[i].x as usize, edge_values[i].y as usize);
        }
    }
    tree.build_compact_parent();
    let num = tree.compact_num();

    let mut v_positions = vec![Vector3::ZERO; num];
    let mut v_count = vec![0i32; num];
    let mut v_distance = vec![1e30f64; num];
    let mut v_index = vec![-1i32; num];
    {
        let o = &h.o[0];
        let v = &h.v[0];
        for i in 0..nv {
            v_positions[tree.index(i)] += o[i];
            v_count[tree.index(i)] += 1;
        }
        for i in 0..num {
            if v_count[i] > 0 {
                v_positions[i] /= v_count[i] as f64;
            }
        }
        for i in 0..nv {
            let p = tree.index(i);
            let dis = (v_positions[p] - v[i]).squared_norm();
            if dis < v_distance[p] {
                v_distance[p] = dis;
                v_index[p] = i as i32;
            }
        }
    }
    for &sv in sharp_vertices {
        let sv = sv as usize;
        let p = tree.index(sv);
        v_positions[p] = h.o[0][sv];
        v_index[p] = sv as i32;
        h.v[0][sv] = h.o[0][sv];
    }

    let v = &h.v[0];
    let q = &h.q[0];
    let n = &h.n[0];
    let s = &h.s[0];

    let mut ideal_distances: Vec<BTreeMap<usize, (i32, Vector3)>> = vec![BTreeMap::new(); num];
    for (e, &diff) in edge_diff.iter().enumerate() {
        let v1 = edge_values[e].x as usize;
        let v2 = edge_values[e].y as usize;
        let p1 = tree.index(v1);
        let p2 = tree.index(v2);
        let q1 = v_index[p1] as usize;
        let q2 = v_index[p2] as usize;

        let q_1 = q[v1];
        let q_2 = q[v2];
        let n_1 = n[v1];
        let n_2 = n[v2];
        let q_1_y = n_1.cross(q_1);
        let q_2_y = n_2.cross(q_2);
        let index = compat_orientation_extrinsic_index_4(q_1, n_1, q_2, n_2);
        let (s_x1, s_y1) = (s[v1][0], s[v1][1]);
        let (mut s_x2, mut s_y2) = (s[v2][0], s[v2][1]);
        let rank_diff = (index.1 + 4 - index.0) % 4;
        if rank_diff % 2 == 1 {
            std::mem::swap(&mut s_x2, &mut s_y2);
        }
        let qd_x = (rotate90_by(q_2, n_2, rank_diff) + q_1) * 0.5;
        let qd_y = (rotate90_by(q_2_y, n_2, rank_diff) + q_1_y) * 0.5;
        let scale_x = (if with_scale { 0.5 * (s_x1 + s_x2) } else { 1.0 }) * m_scale;
        let scale_y = (if with_scale { 0.5 * (s_y1 + s_y2) } else { 1.0 }) * m_scale;

        let origin1 = v[q1];
        let origin2 = v[q2];
        let c = qd_x * (diff[0] as f64 * scale_x) + qd_y * (diff[1] as f64 * scale_y) + origin1
            - origin2;
        let entry = ideal_distances[p1].entry(p2).or_insert((0, Vector3::ZERO));
        entry.0 += 1;
        entry.1 += c;
    }

    let mut entries: Vec<FxHashMap<usize, f64>> = vec![FxHashMap::default(); num * 2];
    let mut b = vec![0.0f64; num * 2];
    for m in 0..num {
        let v1 = v_index[m] as usize;
        for (&other, info) in &ideal_distances[m] {
            let v2 = v_index[other] as usize;
            let mut q_1 = q[v1];
            let mut q_2 = q[v2];
            if let Some(c) = sharp_constraints.get(&(v1 as i32))
                && !c.1.is_zero()
            {
                q_1 = c.1;
            }
            if let Some(c) = sharp_constraints.get(&(v2 as i32))
                && !c.1.is_zero()
            {
                q_2 = c.1;
            }
            let n_1 = n[v1];
            let n_2 = n[v2];
            let q_1_y = n_1.cross(q_1);
            let q_2_y = n_2.cross(q_2);
            let weights = [q_2, q_2_y, -q_1, -q_1_y];
            let vid = [other * 2, other * 2 + 1, m * 2, m * 2 + 1];
            let dis = info.1 / info.0 as f64;
            let lambda = 1.0;
            for i in 0..4 {
                for j in 0..4 {
                    add_entry(
                        &mut entries,
                        vid[i],
                        vid[j],
                        weights[i].dot(weights[j]) * lambda,
                    );
                }
                b[vid[i]] += weights[i].dot(dis) * lambda;
            }
        }
    }

    let mut fixed_dim = vec![0i32; num * 2];
    let mut x = vec![0.0f64; num * 2];
    for i in 0..num {
        let p = v_index[i] as usize;
        let mut qq = q[p];
        if let Some(c) = sharp_constraints.get(&(p as i32)) {
            let dir = c.1;
            fixed_dim[i * 2 + 1] = 1;
            if !dir.is_zero() {
                qq = dir;
            } else {
                fixed_dim[i * 2] = 1;
            }
        }
        let q_y = n[p].cross(qq);
        x[i * 2] = (v_positions[i] - v[p]).dot(qq);
        x[i * 2 + 1] = (v_positions[i] - v[p]).dot(q_y);
    }

    // fix sharp edges
    for i in 0..entries.len() {
        if fixed_dim[i] != 0 {
            b[i] = x[i];
            entries[i].clear();
            entries[i].insert(i, 1.0);
        } else {
            let row = std::mem::take(&mut entries[i]);
            let mut newmap = FxHashMap::with_capacity_and_hasher(row.len(), Default::default());
            for (j, val) in row {
                if fixed_dim[j] != 0 {
                    b[i] -= val * x[j];
                } else {
                    newmap.insert(j, val);
                }
            }
            entries[i] = newmap;
        }
    }
    for (i, e) in entries.iter_mut().enumerate() {
        if e.is_empty() {
            e.insert(i, 1.0);
        }
    }
    if b.iter().any(|v| v.is_nan()) || entries.iter().any(|e| e.values().any(|v| v.is_nan())) {
        log::warn!("Equation has nan!");
    }
    let triplets = to_triplets(&entries);
    let x_new = solve_triplets(num * 2, &triplets, &b);
    for i in 0..x.len() {
        if !x_new[i].is_nan() {
            x[i] = x_new[i];
        }
    }

    let mut new_o = vec![Vector3::ZERO; nv];
    for (i, out) in new_o.iter_mut().enumerate() {
        let p = tree.index(i);
        let c = v_index[p] as usize;
        let mut qq = q[c];
        if fixed_dim[p * 2 + 1] != 0
            && let Some(sc) = sharp_constraints.get(&(c as i32))
            && !sc.1.is_zero()
        {
            qq = sc.1;
        }
        let q_y = n[c].cross(qq);
        *out = v[c] + qq * x[p * 2] + q_y * x[p * 2 + 1];
    }
    h.o[0] = new_o;
}

/// Solves the integer constraints on the edge hierarchy with max flow
/// (`optimize_integer_constraints`).
pub fn optimize_integer_constraints(h: &mut Hierarchy, use_minimum_cost_flow: bool) {
    let mut edge_capacity = 2;
    let mut full_flow = false;
    let top = h.to_upper_edges.len();
    for level in (0..=top).rev() {
        {
            let fq = &h.fq[level];
            let f2e = &h.f2e[level];
            let e2f = &h.e2f[level];
            let allow = &h.allow_changes[level];
            let edge_diff = &mut h.edge_diff[level];
            let mut iter = 0;
            while !full_flow {
                let mut edge_to_constraints: Vec<[i32; 4]> = vec![[-1, 0, -1, 0]; e2f.len() * 2];
                let mut initial = vec![0i32; f2e.len() * 2];
                for i in 0..f2e.len() {
                    for j in 0..3 {
                        let e = f2e[i][j];
                        let index = rshift90(Vector2i::new(e * 2 + 1, e * 2 + 2), fq[i][j]);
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
                            initial[equation_id as usize] += s * edge_diff[ind / 2][ind % 2];
                        }
                    }
                }
                let mut arcs: Vec<([i32; 2], i32)> = Vec::new();
                let mut arc_ids: Vec<i32> = Vec::new();
                for (i, etc) in edge_to_constraints.iter().enumerate() {
                    if allow[i] == 0 {
                        continue;
                    }
                    if etc[0] == -1 || etc[2] == -1 {
                        continue;
                    }
                    if etc[1] == -etc[3] {
                        let (mut v1, mut v2) = (etc[0], etc[2]);
                        if etc[1] < 0 {
                            std::mem::swap(&mut v1, &mut v2);
                        }
                        let current_v = edge_diff[i / 2][i % 2];
                        arcs.push(([v1, v2], current_v));
                        if allow[i] == 1 {
                            arc_ids.push(i as i32 + 1);
                        } else {
                            arc_ids.push(-(i as i32 + 1));
                        }
                    }
                }
                let mut supply = 0;
                for (i, &init_val) in initial.iter().enumerate() {
                    if init_val > 0 {
                        arcs.push(([-1, i as i32], init_val));
                        supply += init_val;
                    } else if init_val < 0 {
                        arcs.push(([i as i32, initial.len() as i32], -init_val));
                    }
                }

                let mut solver: Box<dyn MaxFlowHelper> = if use_minimum_cost_flow && level == top {
                    Box::new(MinCostFlowHelper::default())
                } else if supply < 20 {
                    Box::new(EcMaxFlowHelper::default())
                } else {
                    Box::new(MaxFlowSolver::new(MaxFlowAlgorithm::BoykovKolmogorov))
                };
                solver.resize(initial.len() + 2, arc_ids.len());
                for (i, &(a, c)) in arcs.iter().enumerate() {
                    let v1 = (a[0] + 1) as usize;
                    let v2 = (a[1] + 1) as usize;
                    if v1 == 0 || v2 == initial.len() + 1 {
                        solver.add_edge(v1, v2, c, 0, -1);
                    } else if arc_ids[i] > 0 {
                        solver.add_edge(
                            v1,
                            v2,
                            (c + edge_capacity).max(0),
                            (-c + edge_capacity).max(0),
                            arc_ids[i] - 1,
                        );
                    } else if c > 0 {
                        solver.add_edge(
                            v1,
                            v2,
                            (c - 1).max(0),
                            (-c + edge_capacity).max(0),
                            -1 - arc_ids[i],
                        );
                    } else {
                        solver.add_edge(
                            v1,
                            v2,
                            (c + edge_capacity).max(0),
                            (-c - 1).max(0),
                            -1 - arc_ids[i],
                        );
                    }
                }
                let flow_count = solver.compute();
                solver.apply_to(edge_diff);
                if flow_count == supply {
                    full_flow = true;
                }
                if level != 0 || full_flow {
                    break;
                }
                edge_capacity += 1;
                iter += 1;
                if iter == 10 {
                    // Probably won't converge.
                    break;
                }
            }
        }
        if level != 0 {
            let (lower, upper) = h.edge_diff.split_at_mut(level);
            let edge_diff = &upper[0];
            let n_edge_diff = &mut lower[level - 1];
            let to_upper = &h.to_upper_edges[level - 1];
            let to_upper_orients = &h.to_upper_orients[level - 1];
            for i in 0..to_upper.len() {
                if to_upper[i] >= 0 {
                    let orient = (4 - to_upper_orients[i]) % 4;
                    n_edge_diff[i] = rshift90(edge_diff[to_upper[i] as usize], orient);
                }
            }
        }
    }
}
