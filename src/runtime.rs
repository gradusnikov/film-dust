//! The ONNX Runtime shared library, opened at run time and never linked.
//!
//! The library is looked for in this order: a path the caller gives (the CLI's
//! `--runtime`), the file [`RUNTIME_ENV`] names, then [`LEGACY_RUNTIME_ENV`]'s (the
//! variable RAWmakase reads), then the library file names in the folders beside
//! the executable ([`dirs_beside`]). The first that opens is kept for the life of the
//! process: ONNX Runtime cannot be unloaded safely, and `ort` allows one environment
//! per process. A missing runtime is an [`Error::RuntimeUnavailable`] value that
//! says how to provide one.
use crate::{Cancel, Error};
use ort::environment::Environment;
use ort::ep;
use ort::session::builder::GraphOptimizationLevel;
use ort::session::{RunOptions, Session};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

/// The environment variable naming the ONNX Runtime library file.
pub const RUNTIME_ENV: &str = "FILM_DUST_ORT_LIB";
/// RAWmakase's variable for the same, read after [`RUNTIME_ENV`].
pub const LEGACY_RUNTIME_ENV: &str = "RAWMAKASE_ORT_LIB";
/// The ONNX Runtime release this crate is built and tested against.
pub const ORT_VERSION: &str = "1.23.2";

const CANCEL_POLL: Duration = Duration::from_millis(15);
const MAX_THREADS: usize = 8;

static ENVIRONMENT: Mutex<Option<(PathBuf, Environment)>> = Mutex::new(None);

/// The library file names to look for, most specific first.
pub fn runtime_file_names() -> &'static [&'static str] {
    if cfg!(target_os = "windows") {
        &["onnxruntime.dll"]
    } else if cfg!(target_vendor = "apple") {
        &["libonnxruntime.dylib"]
    } else {
        &["libonnxruntime.so", "libonnxruntime.so.1"]
    }
}

/// The folders beside the executable at `exe` a package may place the runtime in.
/// System search paths are deliberately absent: on Windows a bare `onnxruntime.dll`
/// resolves to an older copy in System32.
pub fn dirs_beside(exe: &Path) -> Vec<PathBuf> {
    let Some(dir) = exe.parent().map(Path::to_path_buf) else {
        return Vec::new();
    };
    let mut dirs = vec![dir.clone(), dir.join("lib")];
    if cfg!(target_os = "macos") {
        dirs.insert(0, dir.join("../Frameworks"));
    } else if cfg!(target_os = "linux") {
        dirs.push(dir.join("../lib"));
    }
    dirs
}

/// The libraries to try, in order: `given`, then the files the variables name
/// (empty ones skipped), then the runtime files that exist in `dirs`. Reads no
/// environment itself and opens nothing.
pub fn candidates(
    given: Option<&Path>,
    variables: &[Option<std::ffi::OsString>],
    dirs: &[PathBuf],
) -> Vec<PathBuf> {
    let mut out: Vec<PathBuf> = given.map(Path::to_path_buf).into_iter().collect();
    out.extend(
        variables
            .iter()
            .flatten()
            .filter(|v| !v.is_empty())
            .map(PathBuf::from),
    );
    out.extend(
        dirs.iter()
            .flat_map(|d| runtime_file_names().iter().map(move |n| d.join(n)))
            .filter(|p| p.is_file()),
    );
    out
}

/// [`candidates`] from this process: `given`, the two variables, and the folders
/// beside the running executable.
pub fn process_candidates(given: Option<&Path>) -> Vec<PathBuf> {
    let dirs = std::env::current_exe()
        .map(|exe| dirs_beside(&exe))
        .unwrap_or_default();
    candidates(
        given,
        &[
            std::env::var_os(RUNTIME_ENV),
            std::env::var_os(LEGACY_RUNTIME_ENV),
        ],
        &dirs,
    )
}

fn how_to_provide() -> String {
    format!(
        "download ONNX Runtime {ORT_VERSION} for your platform (github.com/microsoft/onnxruntime/releases) \
         and pass --runtime /absolute/path/to/{name}, set {RUNTIME_ENV}, or place {name} beside the film-dust executable",
        name = runtime_file_names()[0]
    )
}

/// Opens the first of `candidates` that loads as an ONNX Runtime library, unless
/// one is already open, and returns the environment sessions are built in. Once
/// one has opened, a load naming it again gets it; one naming only others is
/// refused, since it would not be the one that runs.
pub fn load(candidates: &[PathBuf]) -> Result<Environment, Error> {
    if candidates.is_empty() {
        return Err(Error::RuntimeUnavailable(format!(
            "no ONNX Runtime library was given or found: {}",
            how_to_provide()
        )));
    }
    let mut loaded = ENVIRONMENT.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((from, environment)) = loaded.as_ref() {
        if candidates.iter().any(|p| same_file(from, p)) {
            return Ok(environment.clone());
        }
        return Err(Error::RuntimeUnavailable(format!(
            "this process already runs the ONNX Runtime loaded from {}",
            from.display()
        )));
    }
    let mut tried = Vec::new();
    for path in candidates {
        match open(path) {
            Ok(environment) => {
                *loaded = Some((path.clone(), environment.clone()));
                return Ok(environment);
            }
            Err(why) => tried.push(format!("{}: {why}", path.display())),
        }
    }
    Err(Error::RuntimeUnavailable(format!(
        "{}; {}",
        tried.join("; "),
        how_to_provide()
    )))
}

/// The path the process's ONNX Runtime was loaded from, once one has been.
pub fn loaded() -> Option<PathBuf> {
    let loaded = ENVIRONMENT.lock().unwrap_or_else(|e| e.into_inner());
    loaded.as_ref().map(|(p, _)| p.clone())
}

fn same_file(a: &Path, b: &Path) -> bool {
    match (std::fs::canonicalize(a), std::fs::canonicalize(b)) {
        (Ok(a), Ok(b)) => a == b,
        _ => a == b,
    }
}

fn open(path: &Path) -> Result<Environment, String> {
    if !path.is_absolute() {
        return Err("the runtime path must be absolute".into());
    }
    if !path.is_file() {
        return Err("no such file".into());
    }
    catch_unwind(AssertUnwindSafe(|| {
        ort::init_from(path)
            .map_err(|e| e.to_string())?
            .with_name("film-dust")
            // Nothing about the models or their runs is reported anywhere.
            .with_telemetry(false)
            .build()
            .map_err(|e| e.to_string())
    }))
    .map_err(|_| "loading the library panicked".to_string())?
}

/// Intra-op threads by default: the available parallelism, at most 8.
pub fn default_threads() -> usize {
    std::thread::available_parallelism()
        .map_or(4, usize::from)
        .clamp(1, MAX_THREADS)
}

/// A CPU session for the model at `path`.
pub fn session(environment: &Environment, path: &Path, threads: usize) -> Result<Session, Error> {
    let mut builder = Session::builder(environment)
        .map_err(failed)?
        .with_optimization_level(GraphOptimizationLevel::All)
        .map_err(failed)?
        .with_intra_threads(threads.max(1))
        .map_err(failed)?
        .with_inter_threads(1)
        .map_err(failed)?
        .with_intra_op_spinning(false)
        .map_err(failed)?
        // Fixed 512×512 tile inputs benefit from ORT's memory pattern and CPU arena
        // (~25% faster tiled CPU inference); the arena is released when the session drops.
        .with_memory_pattern(true)
        .map_err(failed)?
        .with_execution_providers([ep::CPU::default().with_arena_allocator(true).build()])
        .map_err(failed)?;
    builder
        .commit_from_file(path)
        .map_err(|e| Error::ModelInvalid(format!("cannot load {}: {e}", path.display())))
}

/// A runtime error as [`Error::Failed`].
pub fn failed(error: impl std::fmt::Display) -> Error {
    Error::Failed(error.to_string())
}

/// Runs `work` with a watcher that terminates the run when `cancel` is raised, and
/// a panic in the runtime turned into an error.
pub fn guarded<T>(
    cancel: Cancel<'_>,
    work: impl FnOnce(&RunOptions) -> Result<T, Error>,
) -> Result<T, Error> {
    let options = RunOptions::new().map_err(|e| Error::Failed(e.to_string()))?;
    let done = AtomicBool::new(false);
    let result = std::thread::scope(|scope| {
        if let Some(flag) = cancel {
            let (options, done) = (&options, &done);
            scope.spawn(move || {
                while !done.load(Ordering::Acquire) {
                    if flag.load(Ordering::Relaxed) {
                        let _ = options.terminate();
                        return;
                    }
                    std::thread::sleep(CANCEL_POLL);
                }
            });
        }
        let result = catch_unwind(AssertUnwindSafe(|| work(&options)));
        done.store(true, Ordering::Release);
        result
    });
    crate::cancelled(cancel)?;
    result.unwrap_or_else(|_| {
        Err(Error::Failed(
            "ONNX Runtime panicked during inference".into(),
        ))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn candidates_keep_their_order_and_skip_empty_variables() {
        let dir = tempfile::tempdir().unwrap();
        let beside = dir.path().join(runtime_file_names()[0]);
        std::fs::write(&beside, b"x").unwrap();
        let got = candidates(
            Some(Path::new("/given/lib")),
            &[
                Some("/from/variable".into()),
                Some("".into()),
                None,
                Some("/from/legacy".into()),
            ],
            &[dir.path().to_path_buf(), PathBuf::from("/nonexistent")],
        );
        assert_eq!(
            got,
            [
                PathBuf::from("/given/lib"),
                PathBuf::from("/from/variable"),
                PathBuf::from("/from/legacy"),
                beside
            ]
        );
    }

    #[test]
    fn a_missing_or_unusable_runtime_says_how_to_provide_one() {
        let dir = tempfile::tempdir().unwrap();
        let fake = dir.path().join(runtime_file_names()[0]);
        std::fs::write(&fake, b"not a library").unwrap();
        for list in [
            vec![],
            vec![PathBuf::from("relative/libonnxruntime.so")],
            vec![fake],
        ] {
            let Err(Error::RuntimeUnavailable(why)) = load(&list) else {
                panic!("{list:?} loaded")
            };
            assert!(
                why.contains(ORT_VERSION) && why.contains("--runtime"),
                "{why}"
            );
            assert!(!why.to_lowercase().contains("python"), "{why}");
        }
    }
}
