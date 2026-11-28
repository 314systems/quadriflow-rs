//! Directed-edge (half-edge) data structure construction (`dedge.cpp`).

use crate::math::dedge_prev;

pub const INVALID: i32 = -1;

/// Result of building the directed-edge structure of a mesh with `N`-gons.
#[derive(Clone, Debug, Default)]
pub struct DirectedGraph {
    pub v2e: Vec<i32>,
    pub e2e: Vec<i32>,
    pub boundary: Vec<bool>,
    pub non_manifold: Vec<bool>,
}

/// Builds `V2E`, `E2E`, the boundary flags and the non-manifold flags for a
/// mesh whose faces all have `N` vertices.
pub fn compute_direct_graph<const N: usize>(num_v: usize, faces: &[[i32; N]]) -> DirectedGraph {
    let deg = N as i32;
    let mut v2e = vec![INVALID; num_v];
    // tmp[edge] = (next vertex, next edge with the same start vertex)
    let mut tmp: Vec<(i32, i32)> = vec![(0, INVALID); faces.len() * N];

    for (f, face) in faces.iter().enumerate() {
        for i in 0..N {
            let idx_cur = face[i];
            let idx_next = face[(i + 1) % N];
            let edge_id = deg * f as i32 + i as i32;
            if idx_cur < 0
                || idx_next < 0
                || idx_cur as usize >= num_v
                || idx_next as usize >= num_v
            {
                panic!("Mesh data contains an out-of-bounds vertex reference!");
            }
            if idx_cur == idx_next {
                continue;
            }
            tmp[edge_id as usize] = (idx_next, INVALID);
            if v2e[idx_cur as usize] == INVALID {
                v2e[idx_cur as usize] = edge_id;
            } else {
                let mut idx = v2e[idx_cur as usize];
                while tmp[idx as usize].1 != INVALID {
                    idx = tmp[idx as usize].1;
                }
                tmp[idx as usize].1 = edge_id;
            }
        }
    }

    let mut non_manifold = vec![false; num_v];
    let mut e2e = vec![INVALID; faces.len() * N];

    for (f, face) in faces.iter().enumerate() {
        for i in 0..N {
            let idx_cur = face[i];
            let idx_next = face[(i + 1) % N];
            let edge_id_cur = deg * f as i32 + i as i32;
            if idx_cur == idx_next {
                continue;
            }
            let mut it = v2e[idx_next as usize];
            let mut edge_id_opp = INVALID;
            while it != INVALID {
                if tmp[it as usize].0 == idx_cur {
                    if edge_id_opp == INVALID {
                        edge_id_opp = it;
                    } else {
                        non_manifold[idx_cur as usize] = true;
                        non_manifold[idx_next as usize] = true;
                        edge_id_opp = INVALID;
                        break;
                    }
                }
                it = tmp[it as usize].1;
            }
            if edge_id_opp != INVALID && edge_id_cur < edge_id_opp {
                e2e[edge_id_cur as usize] = edge_id_opp;
                e2e[edge_id_opp as usize] = edge_id_cur;
            }
        }
    }

    let mut boundary = vec![false; num_v];
    for i in 0..num_v {
        let mut edge = v2e[i];
        if edge == INVALID {
            continue;
        }
        if non_manifold[i] {
            v2e[i] = INVALID;
            continue;
        }
        // Walk backwards to the first boundary edge (if any)
        let start = edge;
        let mut v2e_i = i32::MAX;
        loop {
            v2e_i = v2e_i.min(edge);
            let prev_edge = e2e[dedge_prev(edge, deg) as usize];
            if prev_edge == INVALID {
                // Reached boundary -- update the vertex->edge link
                v2e_i = edge;
                boundary[i] = true;
                break;
            }
            edge = prev_edge;
            if edge == start {
                break;
            }
        }
        v2e[i] = v2e_i;
    }

    DirectedGraph {
        v2e,
        e2e,
        boundary,
        non_manifold,
    }
}
