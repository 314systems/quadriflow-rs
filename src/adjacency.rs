//! Vertex adjacency lists (`adjacent-matrix.cpp`).

use crate::math::dedge_next_3;

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Link {
    pub id: i32,
    pub weight: f64,
}

impl Link {
    pub fn new(id: i32, weight: f64) -> Self {
        Self { id, weight }
    }
}

pub type AdjacentMatrix = Vec<Vec<Link>>;

/// One-ring adjacency with uniform weights, walking around each vertex
/// using the directed-edge structure.
pub fn generate_adjacency_matrix_uniform(
    f: &[[i32; 3]],
    v2e: &[i32],
    e2e: &[i32],
) -> AdjacentMatrix {
    let mut adj: AdjacentMatrix = vec![Vec::new(); v2e.len()];
    for (i, adj_i) in adj.iter_mut().enumerate() {
        let start = v2e[i];
        if start == -1 {
            continue;
        }
        let mut edge = start;
        loop {
            let base = (edge % 3) as usize;
            let face = (edge / 3) as usize;
            let opp = e2e[edge as usize];
            let next = if opp == -1 { -1 } else { dedge_next_3(opp) };
            if adj_i.is_empty() {
                adj_i.push(Link::new(f[face][(base + 2) % 3], 1.0));
            }
            if opp == -1 || next != start {
                adj_i.push(Link::new(f[face][(base + 1) % 3], 1.0));
                if opp == -1 {
                    break;
                }
            }
            edge = next;
            if edge == start {
                break;
            }
        }
    }
    adj
}
