# quadriflow-rs

A Rust port of [QuadriFlow](https://github.com/hjwdzh/QuadriFlow):

> Jingwei Huang, Yichao Zhou, Matthias Niessner, Jonathan Shewchuk and Leonidas Guibas.
> **QuadriFlow: A Scalable and Robust Method for Quadrangulation**,
> The Eurographics Symposium on Geometry Processing (SGP) 2018.

It converts a triangle mesh into a quad mesh: an orientation field and a position
field are optimized on a multi-resolution hierarchy, the integer constraints of the
parametrization are solved as a network flow problem, flipped triangles are fixed,
and the quad mesh is extracted and cleaned up.

![Gargoyle: Rust port vs. original output](docs/gargoyle.svg)

## Usage

```bash
cargo run --release -- -i input.obj -o output.obj -f 4000
```

The command line is compatible with the original program:

| flag        | meaning                                                                          |
| ----------- | -------------------------------------------------------------------------------- |
| `-i <file>` | input triangle mesh (OBJ; polygons are triangulated)                             |
| `-o <file>` | output quad mesh (OBJ)                                                           |
| `-f <n>`    | target number of faces                                                           |
| `-sharp`    | preserve sharp features (dihedral angle > 60°)                                   |
| `-boundary` | preserve the mesh boundary                                                       |
| `-adaptive` | adaptive scale                                                                   |
| `-mcf`      | minimum cost flow for the integer constraints                                    |
| `-sat`      | aggressive SAT flip removal (slow: each SAT problem may run for up to 8 seconds) |
| `-seed <n>` | random seed                                                                      |
| `-v`        | verbose log with timings                                                         |

As a library:

```rust
use quadriflow_rs::{Options, load_obj, remesh, write_quad_obj};

let mesh = load_obj("input.obj".as_ref())?;
let quads = remesh(mesh, &Options { target_faces: 4000, ..Default::default() })?;
write_quad_obj("output.obj".as_ref(), &quads.vertices, &quads.faces)?;
```

The library prints nothing itself. It reports through the [log](https://crates.io/crates/log)
crate: stage names and timings at `Info`, details of the integer solve at `Debug`, and
inconsistencies it works around at `Warn`. Install any logger to see them.

## WebAssembly

The library builds for `wasm32-unknown-unknown` and exposes a small JavaScript API through
[wasm-bindgen](https://rustwasm.github.io/docs/wasm-bindgen/):

```bash
wasm-pack build --profile wasm-release --target web --no-pack
```

```js
import init, { RemeshOptions, remeshObj } from "./pkg/quadriflow_rs.js";

await init();
const options = new RemeshOptions();
options.targetFaces = 4000;
options.preserveSharp = true; // also preserveBoundary, adaptiveScale, minimumCostFlow, aggressiveSat, seed
const quadObj = remeshObj(triangleObjText, options); // OBJ text in, OBJ text out
```

## Structure

| module                               | original                           | contents                                                                                         |
| ------------------------------------ | ---------------------------------- | ------------------------------------------------------------------------------------------------ |
| `math`                               | `field-math.hpp`                   | vector types, rotations, orientation/position compatibility, PCG32                               |
| `dedge`, `adjacency`                 | `dedge.cpp`, `adjacent-matrix.cpp` | half-edge structure and one-ring adjacency                                                       |
| `subdivide`                          | `subdivide.cpp`                    | edge-length and edge-vector driven subdivision                                                   |
| `hierarchy`                          | `hierarchy.cpp`                    | vertex hierarchy, integer edge hierarchy, flip fixing                                            |
| `optimizer`                          | `optimizer.cpp`                    | orientation, scale and position fields, integer constraints, final least squares                 |
| `flow`                               | `flow.hpp`                         | Boykov-Kolmogorov / Dinic max flow, BFS max flow, min cost flow                                  |
| `parametrizer`, `integer`, `extract` | `parametrizer*.cpp`                | mesh preparation, singularities, integer grid map, quad extraction, hole filling, valence fixing |
| `localsat`                           | `localsat.cpp`                     | SAT formulation, solved with [batsat](https://crates.io/crates/batsat)                           |
| `solver`                             | Eigen `SimplicialLLT`              | sparse Cholesky via [faer](https://crates.io/crates/faer)                                        |
| `wasm`                               | –                                  | JavaScript bindings for the WebAssembly build                                                    |

## Differences from the original

- The external `minisat` program used by `-sat` is replaced by batsat, a Rust
  reimplementation of MiniSat 2.2 that runs in process with the same 8-second limit per
  problem. The independent SAT problems are solved in parallel.
- Eigen, Boost and LEMON are replaced by plain Rust code and `faer`: Boykov-Kolmogorov
  max flow is reimplemented, and LEMON's network simplex is replaced by a primal-dual
  minimum cost flow. Max flows are not unique, so results differ in detail from the C++
  program while having the same structure.
- Random numbers come from PCG32 seeded by `-seed`, so results are deterministic but do not
  match the C++ program's `rand()`.
- The orientation and position smoothing of each graph-coloring phase runs in parallel
  (rayon). Vertices of one phase are never adjacent, so this gives the same result as the
  sequential code.
- `remesh` returns an error for input it cannot handle: no faces, missing vertices,
  NaN coordinates, or faces that all have zero area (coincident or collinear vertices, which
  otherwise lead to a division by zero or to endless subdivision).
- A few out-of-bounds accesses and infinite loops of the original are guarded; places where
  `exit()` was called on inconsistent data print a warning and continue.
- Input boundary loops are protected during hole filling when `-boundary` is enabled.
  SAT fixes respect each fixed edge component; boundary constraint projection and normal
  transport also correct mistakes inherited from the original implementation.
- Hole filling uses interval dynamic programming, with O(n⁴) time and O(n²) memory,
  instead of exponential recursion. Holes with an odd number of vertices cannot be
  quadrangulated and are left open; the original filled them partially and left a
  triangular hole.

## Comparison with the C++ implementation

The initial port was checked against the original program (Eigen 3.4.0, Boost, Apple clang) by
feeding both the same intermediate states:

- Given the same initial hierarchy (including the random initialization), the optimized
  orientation and position fields agree to about 1e-15, with the same singularities.
- Flip removal, quad extraction and valence fixing produce bit-identical results from the
  same input.
- Compiled without floating-point contraction (`-ffp-contract=off`), the C++ program builds
  the same multi-resolution hierarchy as this port.

The number of output faces is sensitive to rounding: building the C++ program with
`-ffp-contract=off` alone changes its Gargoyle result from 3432 to 3762 quads (`-f 4000`).
Over six seeds on the Gargoyle example, the C++ averages are:

| target               | C++ (default) | C++ (`-ffp-contract=off`) |
| -------------------- | ------------- | ------------------------- |
| `-f 1200`            | 1045          | 1045                      |
| `-f 4000`            | 3493          | 3864                      |
| `-f 30000` (3 seeds) | 26867         | 26150                     |

## License

The license of the original QuadriFlow, a BSD-3-Clause style license with an additional
clause about enhancements; see [LICENSE](LICENSE). It is not plain SPDX `BSD-3-Clause`, so
`Cargo.toml` uses `license-file`.

The PCG32 generator is ported from code under the Apache License, Version 2.0; see
[NOTICE](NOTICE).
