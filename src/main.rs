use log::{Level, LevelFilter, Log, Metadata, Record};
use quadriflow_rs::{Options, load_obj, remesh, write_quad_obj};
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::OnceLock;
use std::time::Instant;

// mimalloc is faster than the system allocator for the many small vectors the
// pipeline allocates.
#[cfg(not(target_family = "wasm"))]
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

/// Prints the library's log: progress on stdout, the verbose log (`-v`) with
/// the elapsed time, and warnings on stderr.
struct CliLogger {
    start: OnceLock<Instant>,
}

static LOGGER: CliLogger = CliLogger {
    start: OnceLock::new(),
};

impl Log for CliLogger {
    fn enabled(&self, _: &Metadata) -> bool {
        true
    }

    fn log(&self, record: &Record) {
        match record.level() {
            Level::Error | Level::Warn => eprintln!("{}", record.args()),
            Level::Info => println!("{}", record.args()),
            Level::Debug | Level::Trace => {
                let t = self.start.get_or_init(Instant::now).elapsed().as_secs_f64();
                println!("[{t:8.3}s] {}", record.args());
            }
        }
    }

    fn flush(&self) {}
}

const USAGE: &str = "\
Usage: quadriflow -i <input.obj> -o <output.obj> [options]

Options:
  -i <file>      input triangle mesh (OBJ)
  -o <file>      output quad mesh (OBJ)
  -f <n>         target number of faces
  -sharp         preserve sharp features
  -boundary      preserve the mesh boundary
  -adaptive      adaptive scale
  -mcf           minimum cost flow at the coarsest level
  -sat           aggressive SAT flip removal
  -seed <n>      random seed
  -v             verbose log
  -h             show this help";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut options = Options::default();
    let mut verbose = false;
    let mut input: Option<PathBuf> = None;
    let mut output: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        let value = |i: usize| args.get(i + 1).cloned();
        match args[i].as_str() {
            "-f" => {
                options.target_faces = value(i).and_then(|v| v.parse().ok()).unwrap_or(-1);
                i += 1;
            }
            "-i" => {
                input = value(i).map(PathBuf::from);
                i += 1;
            }
            "-o" => {
                output = value(i).map(PathBuf::from);
                i += 1;
            }
            "-sharp" => options.preserve_sharp = true,
            "-boundary" => options.preserve_boundary = true,
            "-adaptive" => options.adaptive_scale = true,
            "-mcf" => options.minimum_cost_flow = true,
            "-sat" => options.aggressive_sat = true,
            "-seed" => {
                options.seed = value(i).and_then(|v| v.parse().ok()).unwrap_or(0);
                i += 1;
            }
            "-v" => verbose = true,
            "-h" | "--help" => {
                println!("{USAGE}");
                return ExitCode::SUCCESS;
            }
            other => {
                eprintln!("unknown argument: {other}\n\n{USAGE}");
                return ExitCode::FAILURE;
            }
        }
        i += 1;
    }

    let (Some(input), Some(output)) = (input, output) else {
        eprintln!("{USAGE}");
        return ExitCode::FAILURE;
    };

    LOGGER.start.get_or_init(Instant::now);
    // Cannot fail: no other logger is installed in this program.
    let _ = log::set_logger(&LOGGER);
    log::set_max_level(if verbose {
        LevelFilter::Debug
    } else {
        LevelFilter::Info
    });

    let mesh = match load_obj(&input) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("failed to read {}: {e}", input.display());
            return ExitCode::FAILURE;
        }
    };
    println!(
        "{} {} {}",
        options.target_faces,
        input.display(),
        output.display()
    );

    let result = match remesh(mesh, &options) {
        Ok(result) => result,
        Err(e) => {
            eprintln!("cannot remesh {}: {e}", input.display());
            return ExitCode::FAILURE;
        }
    };

    println!("Writing the file...");
    if let Err(e) = write_quad_obj(&output, &result.vertices, &result.faces) {
        eprintln!("failed to write {}: {e}", output.display());
        return ExitCode::FAILURE;
    }
    println!(
        "finish... ({} vertices, {} quads)",
        result.vertices.len(),
        result.faces.len()
    );
    ExitCode::SUCCESS
}
