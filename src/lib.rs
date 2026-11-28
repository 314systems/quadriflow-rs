//! A Rust port of QuadriFlow: "QuadriFlow: A Scalable and Robust Method for
//! Quadrangulation" (Huang, Zhou, Niessner, Shewchuk, Guibas; SGP 2018).

pub mod adjacency;
pub mod dedge;
pub mod disjoint;
pub mod extract;
pub mod flow;
pub mod hierarchy;
pub mod integer;
pub mod io;
pub mod localsat;
pub mod math;
pub mod optimizer;
pub mod parametrizer;
pub mod solver;
pub mod subdivide;
#[cfg(all(target_family = "wasm", target_os = "unknown"))]
pub mod wasm;

pub use io::{TriMesh, load_obj, parse_obj, quad_obj_string, write_quad_obj};
pub use parametrizer::Parametrizer;

use math::{Vector3, Vector4i};
use web_time::Instant;

/// Options of the remeshing pipeline (the command line flags of the original).
#[derive(Clone, Debug)]
pub struct Options {
    /// Target number of quads (`-f`); `<= 0` uses the input vertex count.
    pub target_faces: i32,
    /// Preserve sharp features (`-sharp`).
    pub preserve_sharp: bool,
    /// Preserve the mesh boundary (`-boundary`).
    pub preserve_boundary: bool,
    /// Adaptive scale (`-adaptive`).
    pub adaptive_scale: bool,
    /// Use minimum cost flow at the coarsest level (`-mcf`).
    pub minimum_cost_flow: bool,
    /// Aggressive SAT flip removal (`-sat`).
    pub aggressive_sat: bool,
    /// Random seed (`-seed`).
    pub seed: u64,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            target_faces: -1,
            preserve_sharp: false,
            preserve_boundary: false,
            adaptive_scale: false,
            minimum_cost_flow: false,
            aggressive_sat: false,
            seed: 0,
        }
    }
}

/// Why [`remesh`] rejected its input.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RemeshError {
    /// The mesh has no faces.
    NoFaces,
    /// A face refers to a vertex that does not exist.
    InvalidIndex { face: usize, index: i32 },
    /// A vertex coordinate is NaN or infinite.
    NonFiniteVertex(usize),
    /// Every face has (numerically) zero area, e.g. all vertices coincide or
    /// lie on a line. The surface area sets the quad size, so nothing can be
    /// remeshed.
    ZeroArea,
}

impl std::fmt::Display for RemeshError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoFaces => write!(f, "the mesh has no faces"),
            Self::InvalidIndex { face, index } => {
                write!(f, "face {face} refers to missing vertex {index}")
            }
            Self::NonFiniteVertex(v) => write!(f, "vertex {v} has a NaN or infinite coordinate"),
            Self::ZeroArea => write!(f, "every face of the mesh has zero area"),
        }
    }
}

impl std::error::Error for RemeshError {}

/// A face counts as degenerate when its doubled area is below this fraction
/// of its longest edge squared, i.e. its vertices are collinear up to
/// rounding.
const DEGENERATE_FACE_RATIO: f64 = 1e-12;

/// Checks that `mesh` can be remeshed: the original program divides by the
/// bounding box size and by the surface area, so a mesh whose faces all have
/// zero area made it divide by zero (NaN positions) or subdivide forever.
fn validate(mesh: &TriMesh) -> Result<(), RemeshError> {
    if mesh.faces.is_empty() {
        return Err(RemeshError::NoFaces);
    }
    if let Some(v) = mesh
        .vertices
        .iter()
        .position(|p| !(p.x.is_finite() && p.y.is_finite() && p.z.is_finite()))
    {
        return Err(RemeshError::NonFiniteVertex(v));
    }
    let mut has_area = false;
    for (fi, face) in mesh.faces.iter().enumerate() {
        let mut p = [Vector3::ZERO; 3];
        for (k, &index) in face.iter().enumerate() {
            p[k] = *usize::try_from(index)
                .ok()
                .and_then(|i| mesh.vertices.get(i))
                .ok_or(RemeshError::InvalidIndex { face: fi, index })?;
        }
        let (e0, e1, e2) = (p[1] - p[0], p[2] - p[1], p[0] - p[2]);
        let longest = e0
            .squared_norm()
            .max(e1.squared_norm())
            .max(e2.squared_norm());
        has_area |= e0.cross(-e2).norm() > DEGENERATE_FACE_RATIO * longest;
    }
    if has_area {
        Ok(())
    } else {
        Err(RemeshError::ZeroArea)
    }
}

/// Quad mesh produced by [`remesh`].
#[derive(Clone, Debug, Default)]
pub struct QuadMesh {
    pub vertices: Vec<Vector3>,
    pub faces: Vec<Vector4i>,
}

/// Runs one pipeline stage, logging its name and duration at `Info` level.
fn timed<T>(label: &str, f: impl FnOnce() -> T) -> T {
    log::info!("{label}...");
    let t = Instant::now();
    let r = f();
    log::info!("Use {:.3} seconds", t.elapsed().as_secs_f64());
    r
}

/// Runs the full QuadriFlow pipeline on a triangle mesh.
///
/// Progress is reported through the [`log`] crate: stage names and timings at
/// `Info`, details of the integer solve at `Debug`, and inconsistencies that
/// the pipeline works around at `Warn`. Nothing is printed unless the caller
/// installs a logger.
///
/// The pipeline runs on the calling thread and needs little stack (tens of
/// KiB): nothing in it recurses with the size of the mesh.
pub fn remesh(mesh: TriMesh, options: &Options) -> Result<QuadMesh, RemeshError> {
    validate(&mesh)?;
    Ok(remesh_impl(mesh, options))
}

fn remesh_impl(mesh: TriMesh, options: &Options) -> QuadMesh {
    let mut field = Parametrizer::new();
    field.flag_preserve_sharp = options.preserve_sharp;
    field.flag_preserve_boundary = options.preserve_boundary;
    field.flag_adaptive_scale = options.adaptive_scale;
    field.flag_minimum_cost_flow = options.minimum_cost_flow;
    field.flag_aggresive_sat = options.aggressive_sat;
    field.hierarchy.rng_seed = options.seed;
    field.load_mesh(mesh);

    timed("Initialize", || field.initialize(options.target_faces));

    if field.flag_preserve_boundary {
        log::info!("Add boundary constrains...");
        field.add_boundary_constraints();
    }

    timed("Solve Orientation Field", || {
        optimizer::optimize_orientations(&mut field.hierarchy);
        field.compute_orientation_singularities();
    });

    if field.flag_adaptive_scale {
        timed("Estimate Slop", || field.estimate_slope());
    }
    timed("Solve for scale", || {
        let rho = std::mem::take(&mut field.rho);
        optimizer::optimize_scale(&mut field.hierarchy, &rho, field.flag_adaptive_scale);
        field.rho = rho;
    });
    field.flag_adaptive_scale = true;

    timed("Solve for position field", || {
        optimizer::optimize_positions(&mut field.hierarchy, field.flag_adaptive_scale);
        field.compute_position_singularities();
    });

    timed("Solve index map", || field.compute_index_map(false));

    QuadMesh {
        vertices: field.output_vertices(),
        faces: std::mem::take(&mut field.f_compact),
    }
}
