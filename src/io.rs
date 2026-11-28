//! Wavefront OBJ input/output (`loader.cpp`, `Parametrizer::OutputMesh`).

use crate::math::Vector3;
use rustc_hash::FxHashMap;
use std::fmt::Write as _;
use std::fs;
use std::io;
use std::path::Path;

/// Triangle mesh as read from an OBJ file.
#[derive(Clone, Debug, Default)]
pub struct TriMesh {
    pub vertices: Vec<Vector3>,
    pub faces: Vec<[i32; 3]>,
}

fn invalid(msg: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg)
}

/// Loads an OBJ file. Polygons are fan-triangulated (quads are split the same
/// way as the original loader). Only vertices referenced by faces are kept,
/// in order of first reference.
pub fn load_obj(path: &Path) -> io::Result<TriMesh> {
    let text = fs::read_to_string(path)?;
    parse_obj(&text)
}

pub fn parse_obj(text: &str) -> io::Result<TriMesh> {
    let mut positions: Vec<Vector3> = Vec::new();
    let mut indices: Vec<i32> = Vec::new();
    let mut vertex_map: FxHashMap<usize, i32> = FxHashMap::default();
    let mut vertices: Vec<usize> = Vec::new();

    for (line_no, line) in text.lines().enumerate() {
        let mut tokens = line.split_whitespace();
        let Some(prefix) = tokens.next() else {
            continue;
        };
        match prefix {
            "v" => {
                let mut p = [0.0f64; 3];
                for c in &mut p {
                    let tok = tokens.next().ok_or_else(|| {
                        invalid(format!("line {}: incomplete vertex", line_no + 1))
                    })?;
                    *c = tok.parse().map_err(|_| {
                        invalid(format!(
                            "line {}: invalid coordinate \"{tok}\"",
                            line_no + 1
                        ))
                    })?;
                }
                positions.push(Vector3::new(p[0], p[1], p[2]));
            }
            "f" => {
                let mut poly: Vec<usize> = Vec::new();
                for tok in tokens {
                    let first = tok.split('/').next().unwrap_or("");
                    let idx: i64 = first.parse().map_err(|_| {
                        invalid(format!(
                            "line {}: invalid vertex data \"{tok}\"",
                            line_no + 1
                        ))
                    })?;
                    let resolved = if idx > 0 {
                        idx - 1
                    } else if idx < 0 {
                        positions.len() as i64 + idx
                    } else {
                        -1
                    };
                    if resolved < 0 {
                        return Err(invalid(format!(
                            "line {}: invalid vertex index {idx}",
                            line_no + 1
                        )));
                    }
                    poly.push(resolved as usize);
                }
                if poly.len() < 3 {
                    continue;
                }
                let mut tri_list: Vec<usize> = vec![poly[0], poly[1], poly[2]];
                for k in 3..poly.len() {
                    tri_list.extend_from_slice(&[poly[k], poly[0], poly[k - 1]]);
                }
                for p in tri_list {
                    let id = *vertex_map.entry(p).or_insert_with(|| {
                        vertices.push(p);
                        (vertices.len() - 1) as i32
                    });
                    indices.push(id);
                }
            }
            _ => {}
        }
    }

    let mut mesh = TriMesh::default();
    mesh.vertices.reserve(vertices.len());
    for &p in &vertices {
        let v = positions
            .get(p)
            .ok_or_else(|| invalid(format!("vertex index {} out of range", p + 1)))?;
        mesh.vertices.push(*v);
    }
    mesh.faces = indices
        .as_chunks::<3>()
        .0
        .iter()
        .map(|c| [c[0], c[1], c[2]])
        .collect();
    Ok(mesh)
}

/// Formats a quad mesh as OBJ text.
pub fn quad_obj_string(vertices: &[Vector3], faces: &[[i32; 4]]) -> String {
    let mut out = String::with_capacity(vertices.len() * 40 + faces.len() * 30);
    for v in vertices {
        let _ = writeln!(out, "v {} {} {}", v.x, v.y, v.z);
    }
    for f in faces {
        let _ = writeln!(out, "f {} {} {} {}", f[0] + 1, f[1] + 1, f[2] + 1, f[3] + 1);
    }
    out
}

/// Writes a quad mesh as OBJ.
pub fn write_quad_obj(path: &Path, vertices: &[Vector3], faces: &[[i32; 4]]) -> io::Result<()> {
    fs::write(path, quad_obj_string(vertices, faces))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_triangles_and_quads() {
        let src = "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nf 1 2 3 4\nf 1/1/1 3/2/2 4\n";
        let m = parse_obj(src).unwrap();
        assert_eq!(m.vertices.len(), 4);
        assert_eq!(m.faces, vec![[0, 1, 2], [3, 0, 2], [0, 2, 3]]);
    }
}
