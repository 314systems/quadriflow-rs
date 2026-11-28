//! Max-flow / min-cost-flow helpers used to solve the integer constraints
//! (`flow.hpp`).
//!
//! The original implementation used Boost's Boykov-Kolmogorov max flow, a
//! small BFS based augmenting-path solver, and LEMON's network simplex for the
//! minimum cost flow. Here they are replaced by a Boykov-Kolmogorov
//! implementation (Dinic is also available), a faithful port of the BFS solver
//! and a primal-dual min cost flow respectively.

use crate::math::Vector2i;
use std::collections::VecDeque;

pub trait MaxFlowHelper {
    /// Starts a new problem, discarding all previous arcs and flows.
    fn resize(&mut self, n: usize, m: usize);
    /// Adds an arc `x -> y` with capacity `c` and the reverse arc with capacity
    /// `rc`. Flow along `x -> y` decreases variable `v`, flow along `y -> x`
    /// increases it (`v == -1` means no variable).
    fn add_edge(&mut self, x: usize, y: usize, c: i32, rc: i32, v: i32);
    fn compute(&mut self) -> i32;
    fn apply_to(&self, edge_diff: &mut [Vector2i]);
}

fn apply_variable(edge_diff: &mut [Vector2i], v: i32, delta: i32) {
    edge_diff[(v / 2) as usize][(v % 2) as usize] += delta;
}

// ---------------------------------------------------------------------------
// Dinic
// ---------------------------------------------------------------------------

/// Residual graph where arc `e` and `e ^ 1` are each other's reverse.
#[derive(Default)]
struct ResidualGraph {
    head: Vec<usize>,
    to: Vec<u32>,
    cap: Vec<i32>,
    next: Vec<usize>,
}

const NIL: usize = usize::MAX;

impl ResidualGraph {
    fn resize(&mut self, n: usize) {
        self.head.clear();
        self.head.resize(n, NIL);
        self.to.clear();
        self.cap.clear();
        self.next.clear();
    }
    fn add_arc_pair(&mut self, x: usize, y: usize, c: i32, rc: i32) -> usize {
        let e = self.to.len();
        self.to.push(y as u32);
        self.cap.push(c);
        self.next.push(self.head[x]);
        self.head[x] = e;
        self.to.push(x as u32);
        self.cap.push(rc);
        self.next.push(self.head[y]);
        self.head[y] = e + 1;
        e
    }
}

/// Dinic's algorithm on the arcs accepted by `admissible`. Returns the
/// amount of flow pushed from `s` to `t`.
fn dinic(
    g: &mut ResidualGraph,
    s: usize,
    t: usize,
    admissible: impl Fn(usize, usize, usize) -> bool,
) -> i64 {
    let n = g.head.len();
    let mut level = vec![-1i32; n];
    let mut iter = vec![NIL; n];
    let mut total: i64 = 0;
    let mut queue = VecDeque::new();
    let mut path: Vec<usize> = Vec::new();
    loop {
        level.fill(-1);
        level[s] = 0;
        queue.clear();
        queue.push_back(s);
        while let Some(u) = queue.pop_front() {
            // Nodes at or beyond the sink's level cannot be on a shortest path.
            if level[t] >= 0 && level[u] >= level[t] {
                break;
            }
            let mut e = g.head[u];
            while e != NIL {
                let w = g.to[e] as usize;
                if g.cap[e] > 0 && level[w] < 0 && admissible(e, u, w) {
                    level[w] = level[u] + 1;
                    queue.push_back(w);
                }
                e = g.next[e];
            }
        }
        if level[t] < 0 {
            break;
        }
        iter.copy_from_slice(&g.head);
        // Iterative blocking-flow DFS.
        loop {
            path.clear();
            let mut u = s;
            let found = loop {
                if u == t {
                    break true;
                }
                let mut advanced = false;
                while iter[u] != NIL {
                    let e = iter[u];
                    let w = g.to[e] as usize;
                    if g.cap[e] > 0 && level[w] == level[u] + 1 && admissible(e, u, w) {
                        path.push(e);
                        u = w;
                        advanced = true;
                        break;
                    }
                    iter[u] = g.next[e];
                }
                if !advanced {
                    // dead end: retreat
                    level[u] = -1;
                    match path.pop() {
                        Some(e) => {
                            u = g.to[e ^ 1] as usize;
                            iter[u] = g.next[iter[u]];
                        }
                        None => break false,
                    }
                }
            };
            if !found {
                break;
            }
            let bottleneck = path.iter().map(|&e| g.cap[e]).min().unwrap_or(0);
            for &e in &path {
                g.cap[e] -= bottleneck;
                g.cap[e ^ 1] += bottleneck;
            }
            total += bottleneck as i64;
        }
    }
    total
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum MaxFlowAlgorithm {
    /// Boykov-Kolmogorov (the algorithm used by the original implementation).
    #[default]
    BoykovKolmogorov,
    Dinic,
}

/// Max flow on a graph of paired arcs (replacement for `BoykovMaxFlowHelper`).
#[derive(Default)]
pub struct MaxFlowSolver {
    algorithm: MaxFlowAlgorithm,
    g: ResidualGraph,
    initial_cap: Vec<i32>,
    /// variable id for each arc pair
    variables: Vec<i32>,
    n: usize,
}

impl MaxFlowSolver {
    pub fn new(algorithm: MaxFlowAlgorithm) -> Self {
        Self {
            algorithm,
            ..Default::default()
        }
    }
}

impl MaxFlowHelper for MaxFlowSolver {
    fn resize(&mut self, n: usize, m: usize) {
        self.n = n;
        self.g.resize(n);
        self.initial_cap.clear();
        self.variables.clear();
        self.variables.reserve(m);
    }

    fn add_edge(&mut self, x: usize, y: usize, c: i32, rc: i32, v: i32) {
        self.g.add_arc_pair(x, y, c, rc);
        self.initial_cap.push(c);
        self.initial_cap.push(rc);
        self.variables.push(v);
    }

    fn compute(&mut self) -> i32 {
        if self.n < 2 {
            return 0;
        }
        let (s, t) = (0, self.n - 1);
        match self.algorithm {
            MaxFlowAlgorithm::Dinic => dinic(&mut self.g, s, t, |_, _, _| true) as i32,
            MaxFlowAlgorithm::BoykovKolmogorov => boykov_kolmogorov(&mut self.g, s, t) as i32,
        }
    }

    fn apply_to(&self, edge_diff: &mut [Vector2i]) {
        for (k, &v) in self.variables.iter().enumerate() {
            if v == -1 {
                continue;
            }
            let e = 2 * k;
            // positive flow on either arc of the pair, as in the original
            let flow_fwd = self.initial_cap[e] - self.g.cap[e];
            let flow_bwd = self.initial_cap[e + 1] - self.g.cap[e + 1];
            if flow_fwd > 0 && self.initial_cap[e] > 0 {
                apply_variable(edge_diff, v, -flow_fwd);
            }
            if flow_bwd > 0 && self.initial_cap[e + 1] > 0 {
                apply_variable(edge_diff, v, flow_bwd);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Boykov-Kolmogorov
// ---------------------------------------------------------------------------

const FREE: u8 = 0;
const SOURCE_TREE: u8 = 1;
const SINK_TREE: u8 = 2;
/// parent marker of the two tree roots
const ROOT: usize = usize::MAX - 1;
/// parent marker of orphans
const ORPHAN: usize = usize::MAX - 2;

/// Boykov-Kolmogorov max flow ("An Experimental Comparison of Min-Cut/Max-Flow
/// Algorithms for Energy Minimization in Vision", PAMI 2004), with the
/// timestamp/distance heuristic of the reference implementation.
///
/// `parent[v]` is the arc that connects `v` to its tree: for the source tree
/// it points from the parent to `v`, for the sink tree from `v` to the parent.
fn boykov_kolmogorov(g: &mut ResidualGraph, s: usize, t: usize) -> i64 {
    let n = g.head.len();
    let mut tree = vec![FREE; n];
    let mut parent = vec![NIL; n];
    let mut ts = vec![0u64; n];
    let mut dist = vec![0u32; n];
    let mut is_active = vec![false; n];
    let mut active: VecDeque<usize> = VecDeque::new();
    let mut orphans: VecDeque<usize> = VecDeque::new();
    let mut time: u64 = 1;

    tree[s] = SOURCE_TREE;
    tree[t] = SINK_TREE;
    parent[s] = ROOT;
    parent[t] = ROOT;
    ts[s] = time;
    ts[t] = time;
    for r in [s, t] {
        is_active[r] = true;
        active.push_back(r);
    }

    // node that `v` hangs from
    let parent_node = |to: &[u32], parent: &[usize], tree: &[u8], v: usize| -> usize {
        let a = parent[v];
        if tree[v] == SOURCE_TREE {
            to[a ^ 1] as usize
        } else {
            to[a] as usize
        }
    };

    let mut total: i64 = 0;
    loop {
        // ---- growth ----
        let mut bridge = NIL;
        while let Some(&p) = active.front() {
            if tree[p] == FREE {
                active.pop_front();
                is_active[p] = false;
                continue;
            }
            let mut e = g.head[p];
            while e != NIL {
                let q = g.to[e] as usize;
                if tree[p] == SOURCE_TREE {
                    if g.cap[e] > 0 {
                        if tree[q] == FREE {
                            tree[q] = SOURCE_TREE;
                            parent[q] = e;
                            ts[q] = ts[p];
                            dist[q] = dist[p] + 1;
                            if !is_active[q] {
                                is_active[q] = true;
                                active.push_back(q);
                            }
                        } else if tree[q] == SINK_TREE {
                            bridge = e;
                            break;
                        }
                    }
                } else if g.cap[e ^ 1] > 0 {
                    if tree[q] == FREE {
                        tree[q] = SINK_TREE;
                        parent[q] = e ^ 1;
                        ts[q] = ts[p];
                        dist[q] = dist[p] + 1;
                        if !is_active[q] {
                            is_active[q] = true;
                            active.push_back(q);
                        }
                    } else if tree[q] == SOURCE_TREE {
                        bridge = e ^ 1;
                        break;
                    }
                }
                e = g.next[e];
            }
            if bridge != NIL {
                break; // keep p active, continue from it next time
            }
            active.pop_front();
            is_active[p] = false;
        }
        if bridge == NIL {
            break;
        }

        time += 1;
        ts[s] = time;
        ts[t] = time;

        // ---- augmentation ----
        let u = g.to[bridge ^ 1] as usize; // source side
        let w = g.to[bridge] as usize; // sink side
        let mut bottleneck = g.cap[bridge];
        let mut v = u;
        while parent[v] != ROOT {
            let a = parent[v];
            bottleneck = bottleneck.min(g.cap[a]);
            v = g.to[a ^ 1] as usize;
        }
        let mut v = w;
        while parent[v] != ROOT {
            let a = parent[v];
            bottleneck = bottleneck.min(g.cap[a]);
            v = g.to[a] as usize;
        }
        g.cap[bridge] -= bottleneck;
        g.cap[bridge ^ 1] += bottleneck;
        let mut v = u;
        while parent[v] != ROOT {
            let a = parent[v];
            let next = g.to[a ^ 1] as usize;
            g.cap[a] -= bottleneck;
            g.cap[a ^ 1] += bottleneck;
            if g.cap[a] == 0 {
                parent[v] = ORPHAN;
                orphans.push_back(v);
            }
            v = next;
        }
        let mut v = w;
        while parent[v] != ROOT {
            let a = parent[v];
            let next = g.to[a] as usize;
            g.cap[a] -= bottleneck;
            g.cap[a ^ 1] += bottleneck;
            if g.cap[a] == 0 {
                parent[v] = ORPHAN;
                orphans.push_back(v);
            }
            v = next;
        }
        total += bottleneck as i64;

        // ---- adoption ----
        while let Some(p) = orphans.pop_front() {
            let side = tree[p];
            let mut best = NIL;
            let mut d_min = u32::MAX;
            let mut e = g.head[p];
            while e != NIL {
                let q = g.to[e] as usize;
                // arc connecting q -> p (source tree) or p -> q (sink tree)
                let a = if side == SOURCE_TREE { e ^ 1 } else { e };
                if tree[q] == side && g.cap[a] > 0 {
                    // check that q is rooted, computing its distance
                    let mut d: u32 = 0;
                    let mut j = q;
                    let rooted = loop {
                        if ts[j] == time {
                            d += dist[j];
                            break true;
                        }
                        let pa = parent[j];
                        if pa == ORPHAN || pa == NIL {
                            break false;
                        }
                        d += 1;
                        j = parent_node(&g.to, &parent, &tree, j);
                    };
                    if rooted {
                        if d < d_min {
                            best = a;
                            d_min = d;
                        }
                        // mark the path to the root with the current time
                        let mut j = q;
                        let mut dd = d;
                        while ts[j] != time {
                            ts[j] = time;
                            dist[j] = dd;
                            dd -= 1;
                            j = parent_node(&g.to, &parent, &tree, j);
                        }
                    }
                }
                e = g.next[e];
            }
            if best != NIL {
                parent[p] = best;
                ts[p] = time;
                dist[p] = d_min + 1;
                continue;
            }
            // no new parent: free p and process its neighbours
            let mut e = g.head[p];
            while e != NIL {
                let q = g.to[e] as usize;
                if tree[q] == side {
                    let a = if side == SOURCE_TREE { e ^ 1 } else { e };
                    if g.cap[a] > 0 && !is_active[q] {
                        is_active[q] = true;
                        active.push_back(q);
                    }
                    let pa = parent[q];
                    if pa != ROOT
                        && pa != ORPHAN
                        && pa != NIL
                        && parent_node(&g.to, &parent, &tree, q) == p
                    {
                        parent[q] = ORPHAN;
                        orphans.push_back(q);
                    }
                }
                e = g.next[e];
            }
            tree[p] = FREE;
            parent[p] = NIL;
        }
    }
    total
}

// ---------------------------------------------------------------------------
// Simple BFS augmenting path solver (ECMaxFlowHelper)
// ---------------------------------------------------------------------------

#[derive(Default)]
pub struct EcMaxFlowHelper {
    to: Vec<usize>,
    capacity: Vec<i32>,
    flow: Vec<i32>,
    var: Vec<i32>,
    dir: Vec<i32>,
    adj: Vec<Vec<usize>>,
    num: usize,
}

impl MaxFlowHelper for EcMaxFlowHelper {
    fn resize(&mut self, n: usize, _m: usize) {
        self.adj = vec![Vec::new(); n];
        self.num = n;
        self.to.clear();
        self.capacity.clear();
        self.flow.clear();
        self.var.clear();
        self.dir.clear();
    }

    fn add_edge(&mut self, x: usize, y: usize, c: i32, rc: i32, v: i32) {
        let e = self.to.len();
        self.to.extend_from_slice(&[y, x]);
        self.capacity.extend_from_slice(&[c, rc]);
        self.flow.extend_from_slice(&[0, 0]);
        self.var.extend_from_slice(&[v, v]);
        self.dir.extend_from_slice(&[-1, 1]);
        self.adj[x].push(e);
        self.adj[y].push(e + 1);
    }

    fn compute(&mut self) -> i32 {
        let num = self.num;
        if num < 2 {
            return 0;
        }
        let mut total_flow = 0;
        loop {
            let mut vhash = vec![false; num];
            // (vertex, index of predecessor entry, arc used)
            let mut q: Vec<(usize, usize, usize)> = vec![(0, usize::MAX, usize::MAX)];
            vhash[0] = true;
            let mut q_front = 0;
            let mut found = false;
            while q_front < q.len() {
                let vert = q[q_front].0;
                for &e in &self.adj[vert] {
                    let id = self.to[e];
                    if vhash[id] || self.capacity[e] <= self.flow[e] {
                        continue;
                    }
                    q.push((id, q_front, e));
                    vhash[id] = true;
                    if id == num - 1 {
                        found = true;
                        break;
                    }
                }
                if found {
                    break;
                }
                q_front += 1;
            }
            if q_front == q.len() {
                break;
            }
            let mut loc = q.len() - 1;
            while q[loc].1 != usize::MAX {
                let e = q[loc].2;
                self.flow[e] += 1;
                self.flow[e ^ 1] -= 1;
                loc = q[loc].1;
            }
            total_flow += 1;
        }
        total_flow
    }

    fn apply_to(&self, edge_diff: &mut [Vector2i]) {
        for e in 0..self.to.len() {
            if self.flow[e] > 0 && self.var[e] != -1 {
                apply_variable(edge_diff, self.var[e], self.dir[e] * self.flow[e]);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Minimum cost maximum flow (replacement for the network simplex helper)
// ---------------------------------------------------------------------------

#[derive(Default)]
pub struct MinCostFlowHelper {
    g: ResidualGraph,
    cost: Vec<i64>,
    initial_cap: Vec<i32>,
    /// (variable, sign) for each forward arc of a pair
    arc_vars: Vec<(i32, i32)>,
    n: usize,
}

impl MinCostFlowHelper {
    fn add_arc(&mut self, x: usize, y: usize, c: i32, cost: i64, var: i32, sign: i32) {
        self.g.add_arc_pair(x, y, c, 0);
        self.cost.push(cost);
        self.cost.push(-cost);
        self.initial_cap.push(c);
        self.initial_cap.push(0);
        self.arc_vars.push((var, sign));
    }
}

impl MaxFlowHelper for MinCostFlowHelper {
    fn resize(&mut self, n: usize, _m: usize) {
        self.n = n;
        self.g.resize(n);
        self.cost.clear();
        self.initial_cap.clear();
        self.arc_vars.clear();
    }

    fn add_edge(&mut self, x: usize, y: usize, c: i32, rc: i32, v: i32) {
        if c != 0 {
            self.add_arc(x, y, c, 1, v, 1);
        }
        if rc != 0 {
            self.add_arc(y, x, rc, 1, v, -1);
        }
    }

    /// Primal-dual min cost max flow: Dijkstra with potentials, then a
    /// blocking flow on the zero reduced cost subgraph.
    fn compute(&mut self) -> i32 {
        let n = self.n;
        if n < 2 {
            return 0;
        }
        let (s, t) = (0usize, n - 1);
        // All arc costs are non-negative initially, so zero potentials are valid.
        let mut potential = vec![0i64; n];
        let mut dist = vec![i64::MAX; n];
        let mut total: i64 = 0;
        loop {
            let g = &self.g;
            let cost = &self.cost;
            dist.fill(i64::MAX);
            dist[s] = 0;
            // Reduced costs are small non-negative integers: use a bucket queue
            // (Dial's algorithm) and stop as soon as the sink is settled.
            let mut buckets: Vec<Vec<usize>> = vec![vec![s]];
            let mut d = 0usize;
            let mut reached = false;
            while d < buckets.len() {
                let Some(u) = buckets[d].pop() else {
                    d += 1;
                    continue;
                };
                if dist[u] != d as i64 {
                    continue;
                }
                if u == t {
                    reached = true;
                    break;
                }
                let mut e = g.head[u];
                while e != NIL {
                    if g.cap[e] > 0 {
                        let w = g.to[e] as usize;
                        let nd = d as i64 + cost[e] + potential[u] - potential[w];
                        if nd < dist[w] {
                            dist[w] = nd;
                            let b = nd as usize;
                            if b >= buckets.len() {
                                buckets.resize_with(b + 1, Vec::new);
                            }
                            buckets[b].push(w);
                        }
                    }
                    e = g.next[e];
                }
            }
            if !reached {
                break;
            }
            // Capping at dist[t] keeps all residual reduced costs non-negative
            // (also for nodes that were not settled).
            let dt = dist[t];
            for v in 0..n {
                potential[v] += dist[v].min(dt);
            }
            let pot = &potential;
            let cost = &self.cost;
            let pushed = dinic(&mut self.g, s, t, |e, u, w| cost[e] + pot[u] - pot[w] == 0);
            if pushed == 0 {
                break;
            }
            total += pushed;
        }
        total as i32
    }

    fn apply_to(&self, edge_diff: &mut [Vector2i]) {
        for (k, &(var, sign)) in self.arc_vars.iter().enumerate() {
            if var == -1 {
                continue;
            }
            let e = 2 * k;
            let flow = self.initial_cap[e] - self.g.cap[e];
            if flow != 0 {
                apply_variable(edge_diff, var, -sign * flow);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build(h: &mut dyn MaxFlowHelper) {
        h.resize(4, 0);
        h.add_edge(0, 1, 2, 0, -1);
        h.add_edge(0, 2, 1, 0, -1);
        h.add_edge(1, 2, 1, 1, 0);
        h.add_edge(1, 3, 1, 0, -1);
        h.add_edge(2, 3, 2, 0, -1);
    }

    #[test]
    fn all_solvers_agree_on_flow_value() {
        let mut a = MaxFlowSolver::new(MaxFlowAlgorithm::BoykovKolmogorov);
        let mut a2 = MaxFlowSolver::new(MaxFlowAlgorithm::Dinic);
        let mut b = EcMaxFlowHelper::default();
        let mut c = MinCostFlowHelper::default();
        build(&mut a);
        build(&mut a2);
        build(&mut b);
        build(&mut c);
        assert_eq!(a.compute(), 3);
        assert_eq!(a2.compute(), 3);
        assert_eq!(b.compute(), 3);
        assert_eq!(c.compute(), 3);
        let mut d = vec![Vector2i::ZERO; 1];
        a.apply_to(&mut d);
        assert_eq!(d[0], Vector2i::new(-1, 0));
    }

    #[test]
    fn random_graphs_agree() {
        let mut rng = crate::math::Pcg32::new(42, 1);
        for case in 0..300 {
            let n = 2 + (rng.next_u32() % 40) as usize;
            let m = (rng.next_u32() % 160) as usize;
            let edges: Vec<(usize, usize, i32, i32)> = (0..m)
                .map(|_| {
                    let x = (rng.next_u32() as usize) % n;
                    let mut y = (rng.next_u32() as usize) % n;
                    if x == y {
                        y = (y + 1) % n;
                    }
                    (
                        x,
                        y,
                        (rng.next_u32() % 4) as i32,
                        (rng.next_u32() % 3) as i32,
                    )
                })
                .collect();
            let mut solvers: Vec<Box<dyn MaxFlowHelper>> = vec![
                Box::new(MaxFlowSolver::new(MaxFlowAlgorithm::BoykovKolmogorov)),
                Box::new(MaxFlowSolver::new(MaxFlowAlgorithm::Dinic)),
                Box::new(EcMaxFlowHelper::default()),
                Box::new(MinCostFlowHelper::default()),
            ];
            let mut values = Vec::new();
            for sol in solvers.iter_mut() {
                sol.resize(n, m);
                for (k, &(x, y, c, rc)) in edges.iter().enumerate() {
                    sol.add_edge(x, y, c, rc, k as i32);
                }
                values.push(sol.compute());
                // flow conservation: the net change of every node is zero
                let mut d = vec![Vector2i::ZERO; m.div_ceil(2) + 1];
                sol.apply_to(&mut d);
                let mut balance = vec![0i32; n];
                for (k, &(x, y, _, _)) in edges.iter().enumerate() {
                    // variable k decreases by the flow x -> y
                    let f = -d[k / 2][k % 2];
                    balance[x] -= f;
                    balance[y] += f;
                }
                for v in 1..n - 1 {
                    assert_eq!(balance[v], 0, "case {case}: conservation at {v}");
                }
                assert_eq!(
                    balance[n - 1],
                    *values.last().unwrap(),
                    "case {case}: sink inflow"
                );
            }
            assert!(
                values.iter().all(|&v| v == values[0]),
                "case {case}: {values:?}"
            );
        }
    }
}
