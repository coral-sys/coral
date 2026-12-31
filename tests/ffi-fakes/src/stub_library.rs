//! **A stub vendor library for the FFI crates' loader tests** (coral-ffi-fakes, outside the trusted
//! base, never in a serving build). A binding's symbol loader runs its every [`LoadedLibrary::get`]
//! only when a vendor library is present, so a symbol the loader refuses
//! ([`coral_driver_ffi::CAPTURE_BRANCHING`]) or a name the table misspells would show first on GPU
//! hardware. These helpers let a CPU test run the real loader instead:
//!
//! - [`bound_symbols`] reads the names a crate's own source passes to `get`, so the stub's list is
//!   derived from the binding's table, never copied by hand;
//! - [`stub_library`] compiles one no-op C function per name into a shared library with the system
//!   C compiler (`cc`, the linker cargo already needs) and opens it with [`LoadedLibrary::open`].
//!
//! The stub's functions are never called: a test resolves symbols from it and drops it.
use std::ffi::c_int;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{PoisonError, RwLock, RwLockReadGuard, RwLockWriteGuard};

use coral_driver_ffi::{FfiErr, LoadedLibrary};

/// Held by each test that starts a process, and alone by one that a starting process would disturb.
static CHILDREN: RwLock<()> = RwLock::new(());

/// **To hold while a test starts a process.** Until its program begins, the child has a copy of
/// every socket of this process, so a GPU's claim that a test beside it has just given up is still
/// taken (common-ffi's `gpu_claim`).
pub fn starts_a_child() -> RwLockReadGuard<'static, ()> {
    CHILDREN.read().unwrap_or_else(PoisonError::into_inner)
}

/// **To hold while a test asks that a GPU is free again**: no test of this program starts a process
/// meanwhile ([`starts_a_child`]).
pub fn no_child_starts() -> RwLockWriteGuard<'static, ()> {
    CHILDREN.write().unwrap_or_else(PoisonError::into_inner)
}

/// **The symbol names a crate's source resolves** ([`get_args`]: a string literal passed to a `get`
/// call, or a `const` name or name table passed to one) in the non-test `.rs` files under `src_dir`
/// (a file named `tests.rs` or `*_tests.rs`, or under a `tests` directory, is skipped: negative
/// controls there name refused symbols on purpose). Sorted, without repeats.
///
/// A name this misses fails a stub load closed: the stub lacks it, so the loader's `get` reports it
/// missing.
pub fn bound_symbols(src_dir: &Path) -> Result<Vec<String>, String> {
    let mut names = Vec::new();
    for file in rust_files(src_dir)? {
        let text =
            std::fs::read_to_string(&file).map_err(|e| format!("{}: {e}", file.display()))?;
        names.extend(get_args(&text));
    }
    names.sort();
    names.dedup();
    Ok(names)
}

/// The non-test `.rs` files under `dir`, recursively.
fn rust_files(dir: &Path) -> Result<Vec<PathBuf>, String> {
    let mut out = Vec::new();
    let entries = std::fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    for entry in entries {
        let path = entry.map_err(|e| format!("{}: {e}", dir.display()))?.path();
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or_default();
        if path.is_dir() {
            if name != "tests" {
                out.extend(rust_files(&path)?);
            }
        } else if name.ends_with(".rs") && name != "tests.rs" && !name.ends_with("_tests.rs") {
            out.push(path);
        }
    }
    Ok(out)
}

/// The names one source text passes to `get` (one call per line, as rustfmt lays them out): a
/// string literal argument, or an upper-case identifier, alone or indexed, that the same text
/// defines as a `const IDENT: &str = "..."` (that name) or a `const IDENT: [&str; N] = [...]`
/// (every name in the table).
pub fn get_args(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for (at, _) in text.match_indices(".get") {
        let rest = &text[at + ".get".len()..];
        let line = &rest[..rest.find(['\n', ';']).unwrap_or(rest.len())];
        // The argument list opens right after `.get`, or after a turbofish, which closes at its
        // first `>(` (a `->` inside it, as in `::<unsafe extern "C" fn(*mut P) -> c_int>`, is
        // followed by a space).
        let open = if line.starts_with('(') {
            Some(0)
        } else if line.starts_with("::<") {
            line.find(">(").map(|i| i + 1)
        } else {
            None
        };
        let Some(arg) = open.map(|i| &line[i + 1..]) else {
            continue;
        };
        if let Some(lit) = arg.strip_prefix('"') {
            out.extend(lit.split('"').next().map(String::from));
            continue;
        }
        let ident = arg.split(|c: char| !is_ident(c)).next().unwrap_or_default();
        if !ident.starts_with(|c: char| c.is_ascii_uppercase()) {
            continue;
        }
        let scalar = format!("const {ident}: &str = \"");
        let table = format!("const {ident}: [&str; ");
        if let Some(d) = text.find(&scalar) {
            out.extend(text[d + scalar.len()..].split('"').next().map(String::from));
        } else if let Some(d) = text.find(&table) {
            let body = &text[d + table.len()..];
            let body = &body[..body.find("];").unwrap_or(body.len())];
            out.extend(body.split('"').skip(1).step_by(2).map(String::from));
        }
    }
    out
}

fn is_ident(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}

/// **A shared library exporting `names`**, each a no-op C function returning 0, built with `cc` in
/// a fresh temporary directory, opened with [`LoadedLibrary::open`] and then deleted from disk (the
/// open handle keeps it mapped). Each call builds a new file, so the loader never hands back an
/// earlier stub.
pub fn stub_library(names: &[&str]) -> Result<LoadedLibrary, String> {
    built(names, |so| {
        LoadedLibrary::open(&so.to_string_lossy()).map_err(|e| e.to_string())
    })
}

/// **The bytes of a [`stub_library`]'s file**, for a loader that takes a library by its bytes.
///
/// # Errors
/// As [`stub_library`].
pub fn stub_bytes(names: &[&str]) -> Result<Vec<u8>, String> {
    built(names, |so| {
        std::fs::read(so).map_err(|e| format!("{}: {e}", so.display()))
    })
}

/// What `take` makes of the file of a stub that exports `names`, which is deleted after it.
fn built<T>(names: &[&str], take: impl FnOnce(&Path) -> Result<T, String>) -> Result<T, String> {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    if let Some(bad) = names
        .iter()
        .find(|n| n.is_empty() || !n.chars().all(is_ident) || n.starts_with(char::is_numeric))
    {
        return Err(format!("{bad:?} is not a C identifier"));
    }
    let n = NEXT.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("coral-ffi-stub-{}-{n}", std::process::id()));
    std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let taken = build(&dir, names).and_then(|so| take(&so));
    let removed = std::fs::remove_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()));
    let taken = taken?;
    removed?;
    Ok(taken)
}

/// **Look up every name in `names` from `lib`** with [`LoadedLibrary::get`], the one symbol lookup
/// every binding uses: the first refused or missing name is the error. On a [`stub_library`]
/// exporting `names`, an error can only be the lookup's own name filter.
pub fn get_each(lib: &LoadedLibrary, names: &[String]) -> Result<(), FfiErr> {
    for name in names {
        // SAFETY: every stub function is `int name(void)`, which is this type; it is never called.
        unsafe { lib.get::<unsafe extern "C" fn() -> c_int>(name)? };
    }
    Ok(())
}

/// Write `stub.c` (one `int name(void) { return 0; }` per name) in `dir` and compile it into
/// `dir/libstub.so`.
fn build(dir: &Path, names: &[&str]) -> Result<PathBuf, String> {
    let src = dir.join("stub.c");
    let body: String = names
        .iter()
        .map(|n| format!("int {n}(void) {{ return 0; }}\n"))
        .collect();
    std::fs::write(&src, body).map_err(|e| format!("{}: {e}", src.display()))?;
    let so = dir.join("libstub.so");
    let _child = starts_a_child();
    let out = Command::new("cc")
        .args(["-shared", "-fPIC", "-o"])
        .arg(&so)
        .arg(&src)
        .output()
        .map_err(|e| format!("cc: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "cc failed ({}): {}",
            out.status,
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    Ok(so)
}
