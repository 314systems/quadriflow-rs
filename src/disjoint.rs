//! Union-find structures (`disajoint-tree.hpp`).

/// Disjoint set with union by rank and a compact re-indexing of the roots.
#[derive(Clone, Debug, Default)]
pub struct DisjointTree {
    parent: Vec<usize>,
    rank: Vec<usize>,
    indices: Vec<usize>,
    compact_num: usize,
}

impl DisjointTree {
    pub fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
            rank: vec![1; n],
            indices: Vec::new(),
            compact_num: 0,
        }
    }

    pub fn parent(&mut self, x: usize) -> usize {
        let mut root = x;
        while self.parent[root] != root {
            root = self.parent[root];
        }
        let mut cur = x;
        while self.parent[cur] != root {
            let next = self.parent[cur];
            self.parent[cur] = root;
            cur = next;
        }
        root
    }

    pub fn merge(&mut self, x: usize, y: usize) {
        let px = self.parent(x);
        let py = self.parent(y);
        if px == py {
            return;
        }
        if self.rank[px] < self.rank[py] {
            self.rank[py] += self.rank[px];
            self.parent[px] = py;
        } else {
            self.rank[px] += self.rank[py];
            self.parent[py] = px;
        }
    }

    /// Renumbers the roots so that they are consecutive.
    pub fn build_compact_parent(&mut self) {
        let n = self.parent.len();
        let mut compact_parent = vec![0usize; n];
        self.compact_num = 0;
        for i in 0..n {
            if self.parent[i] == i {
                compact_parent[i] = self.compact_num;
                self.compact_num += 1;
            }
        }
        self.indices = vec![0; n];
        for i in 0..n {
            let p = self.parent(i);
            self.indices[i] = compact_parent[p];
        }
    }

    #[inline]
    pub fn index(&self, x: usize) -> usize {
        self.indices[x]
    }

    #[inline]
    pub fn compact_num(&self) -> usize {
        self.compact_num
    }
}

/// Disjoint set that additionally tracks a rotation (mod 4) to the root.
#[derive(Clone, Debug, Default)]
pub struct DisjointOrientTree {
    parent: Vec<(usize, i32)>,
    rank: Vec<usize>,
}

impl DisjointOrientTree {
    pub fn new(n: usize) -> Self {
        Self {
            parent: (0..n).map(|i| (i, 0)).collect(),
            rank: vec![1; n],
        }
    }

    pub fn parent(&mut self, j: usize) -> usize {
        // Collect the path, then compress from the top down so that each
        // node's orientation becomes relative to the root.
        let mut path = Vec::new();
        let mut cur = j;
        while self.parent[cur].0 != cur {
            path.push(cur);
            cur = self.parent[cur].0;
        }
        let root = cur;
        for &node in path.iter().rev() {
            let p = self.parent[node].0;
            if p != root {
                self.parent[node].1 = (self.parent[node].1 + self.parent[p].1) % 4;
            }
            self.parent[node].0 = root;
        }
        root
    }

    pub fn orient(&self, j: usize) -> i32 {
        let mut total = 0;
        let mut cur = j;
        loop {
            total += self.parent[cur].1;
            if self.parent[cur].0 == cur {
                break;
            }
            cur = self.parent[cur].0;
        }
        total % 4
    }

    pub fn merge(&mut self, v0: usize, v1: usize, orient0: i32, orient1: i32) {
        let p0 = self.parent(v0);
        let p1 = self.parent(v1);
        if p0 == p1 {
            return;
        }
        let orientp0 = self.orient(v0);
        let orientp1 = self.orient(v1);
        if self.rank[p1] < self.rank[p0] {
            self.rank[p0] += self.rank[p1];
            self.parent[p1] = (p0, (orient1 - orient0 + orientp0 - orientp1 + 8) % 4);
        } else {
            self.rank[p1] += self.rank[p0];
            self.parent[p0] = (p1, (orient0 - orient1 + orientp1 - orientp0 + 8) % 4);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn orient_tree_is_consistent() {
        let mut t = DisjointOrientTree::new(4);
        t.merge(0, 1, 1, 0);
        t.merge(1, 2, 3, 1);
        t.merge(3, 2, 2, 0);
        let o: Vec<i32> = (0..4).map(|i| t.orient(i)).collect();
        // relative orientations must be preserved after compression
        for i in 0..4 {
            t.parent(i);
        }
        let o2: Vec<i32> = (0..4).map(|i| t.orient(i)).collect();
        assert_eq!(o, o2);
    }
}
