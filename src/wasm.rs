//! JavaScript bindings for the WebAssembly build (`wasm-bindgen`).
//!
//! ```js
//! import init, { RemeshOptions, remeshObj } from "./pkg/quadriflow_rs.js";
//! await init();
//! const options = new RemeshOptions();
//! options.targetFaces = 4000;
//! const quadObj = remeshObj(triangleObjText, options);
//! ```

use crate::{Options, parse_obj, quad_obj_string, remesh};
use wasm_bindgen::prelude::*;

/// Runs when the module is instantiated: report Rust panics with their message
/// on the browser console instead of a bare `unreachable` trap, and send the
/// pipeline's warnings there too.
#[wasm_bindgen(start)]
fn start() {
    console_error_panic_hook::set_once();
    // Fails only if a logger is already installed, which is fine.
    let _ = console_log::init_with_level(log::Level::Warn);
}

/// Options of [`remesh_obj`], mirroring the command line flags.
#[wasm_bindgen]
#[derive(Clone, Copy, Debug)]
pub struct RemeshOptions {
    /// Target number of quads; `<= 0` uses the input vertex count.
    #[wasm_bindgen(js_name = targetFaces)]
    pub target_faces: i32,
    #[wasm_bindgen(js_name = preserveSharp)]
    pub preserve_sharp: bool,
    #[wasm_bindgen(js_name = preserveBoundary)]
    pub preserve_boundary: bool,
    #[wasm_bindgen(js_name = adaptiveScale)]
    pub adaptive_scale: bool,
    #[wasm_bindgen(js_name = minimumCostFlow)]
    pub minimum_cost_flow: bool,
    #[wasm_bindgen(js_name = aggressiveSat)]
    pub aggressive_sat: bool,
    pub seed: u32,
}

#[wasm_bindgen]
impl RemeshOptions {
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        Self::default()
    }
}

impl Default for RemeshOptions {
    fn default() -> Self {
        let o = Options::default();
        Self {
            target_faces: o.target_faces,
            preserve_sharp: o.preserve_sharp,
            preserve_boundary: o.preserve_boundary,
            adaptive_scale: o.adaptive_scale,
            minimum_cost_flow: o.minimum_cost_flow,
            aggressive_sat: o.aggressive_sat,
            seed: o.seed as u32,
        }
    }
}

/// Remeshes a triangle mesh given as OBJ text and returns the quad mesh as
/// OBJ text.
#[wasm_bindgen(js_name = remeshObj)]
pub fn remesh_obj(obj: &str, options: &RemeshOptions) -> Result<String, JsError> {
    let mesh = parse_obj(obj).map_err(|e| JsError::new(&e.to_string()))?;
    let quads = remesh(
        mesh,
        &Options {
            target_faces: options.target_faces,
            preserve_sharp: options.preserve_sharp,
            preserve_boundary: options.preserve_boundary,
            adaptive_scale: options.adaptive_scale,
            minimum_cost_flow: options.minimum_cost_flow,
            aggressive_sat: options.aggressive_sat,
            seed: u64::from(options.seed),
        },
    )
    .map_err(|e| JsError::new(&e.to_string()))?;
    Ok(quad_obj_string(&quads.vertices, &quads.faces))
}
