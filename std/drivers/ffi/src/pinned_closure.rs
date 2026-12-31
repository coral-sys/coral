//! **A vendor runtime's whole shared-library closure loaded only from pinned bytes**
//! ([`PinnedClosure`]): every shared object the runtime and its libraries load (the HIP runtime,
//! its HSA and compiler libraries and their system dependencies, a collective library's own
//! dependencies), each checked against its SHA-256 pin and sealed in its own memory file
//! ([`PinnedTree`]), then preloaded from that file (`/proc/self/fd/N`) by absolute path,
//! dependencies first. The order is derived from the pinned bytes themselves: each file's
//! `DT_NEEDED` names and `DT_SONAME`, read and ordered by checked code (module `checks`, `elf`;
//! [`names_of`] and [`load_plan`] put its refusals in words). Before any load, every `DT_NEEDED`
//! name of every closure file must be the `DT_SONAME` of another closure file or a name of the OS C
//! and C++ runtime ([`OS_RUNTIME`]), so the loader never searches for a closure library: each one
//! it needs is already loaded under that soname, and the loader matches a needed name against the
//! sonames of loaded objects before it searches any path. A needed name no closure file carries as
//! its soname (an unversioned `libx.so` against a closure file whose soname is `libx.so.6`) is
//! refused, never patched with a link. After the load the process is checked
//! ([`PinnedClosure::check_process`]): each closure file is loaded from its own sealed memory file,
//! and no object outside the pinned files carries the name of a closure library (a second runtime
//! copy, a system copy found by search).

use crate::checks::loaded::{check_closure, stem_range, FileId};
use crate::pinned_tree::{in_words, loaded_ids, sealed_ids};
use crate::{FfiErr, LoadedLibrary, LoaderEnv, PinnedBytes, PinnedTree};
use crate::checks::elf::{dynamic_names, load_order, loadable_here, DynamicNames, ElfRefusal};
use crate::checks::text::RawText;

/// **The OS C and C++ runtime's sonames** (x86-64 glibc, libgcc and libstdc++): the only
/// `DT_NEEDED` names a closure file may carry that the closure does not pin. They are the process's
/// own runtime, loaded with the executable or from the system by soname (assumption
/// `std/drivers/hip`, premise rocm-closure).
pub const OS_RUNTIME: &[&str] = &[
    "libc.so.6",
    "libm.so.6",
    "libdl.so.2",
    "libpthread.so.0",
    "librt.so.1",
    "libgcc_s.so.1",
    "libstdc++.so.6",
    "ld-linux-x86-64.so.2",
];

/// **The names that file `rel` says of itself** (the checked `dynamic_names`): its own and those of
/// the libraries it needs. A refusal says why in words.
pub fn names_of(rel: &str, code: &[u8]) -> Result<DynamicNames, String> {
    dynamic_names(code).map_err(|why| {
        let why = match why {
            ElfRefusal::NotAnObject => "not a shared object (ELF64, little-endian, ET_DYN)".into(),
            ElfRefusal::NoDynamicSection => "no PT_DYNAMIC segment".into(),
            ElfRefusal::Tag(t) => {
                format!("dynamic tag {t:#x}: refused (not known to leave loading unchanged)")
            }
            ElfRefusal::RunPath => "a run path entry is not $ORIGIN-relative: refused".into(),
            // Only an order of loading is refused for the last four.
            ElfRefusal::Malformed
            | ElfRefusal::NoNameTable
            | ElfRefusal::Name
            | ElfRefusal::Unnamed(_)
            | ElfRefusal::SameName(..)
            | ElfRefusal::Unmet(..)
            | ElfRefusal::Circle => format!("malformed ELF: {why:?}"),
        };
        format!("{rel}: {why}")
    })
}

/// The file name of path `p` (after its last `/`).
fn base(p: &str) -> &str {
    p.rsplit('/').next().unwrap_or(p)
}

/// **The library stem of file name `name`**: its `.`-separated components up to and including the
/// last component that is exactly `so` (`libamdhip64.so` for `libamdhip64.so.6` and
/// `libamdhip64.so.7`, `libfoo.sort.so` for `libfoo.sort.so.1`), or `None` for a name with no such
/// component (a `/proc/self/fd/N` name, `Kernels.so-000-gfx90a.hsaco`). Compared only for equality
/// with another stem, never as a prefix: it names the family a second copy of a library belongs to
/// (another version of it), and is never what admits an object.
pub fn lib_stem(name: &str) -> Option<&str> {
    let (a, e) = stem_range(name.as_bytes())?;
    name.get(a..e)
}

/// **In what order a closure is loaded**, and what of the operating system goes before it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoadPlan {
    /// The number of each file, each after every file that it needs.
    pub order: Vec<usize>,
    /// The names of [`OS_RUNTIME`] that some file needs.
    pub system: Vec<&'static str>,
}

/// **The preload order of a closure, pure**: `files` are the paths and `names` what each file says
/// of itself, in one order. The checked `load_order` places each file after all that it needs
/// (among files ready together, list order) and refuses a file with no soname, two with one, a
/// needed name that is neither a closure soname nor in [`OS_RUNTIME`] (the loader would search for
/// it) and a dependency cycle. Refused here: a soname that is not its path's file name, by which
/// the closure's owner asks for the library.
pub fn load_plan(files: &[&str], names: &[DynamicNames]) -> Result<LoadPlan, String> {
    if files.len() != names.len() {
        return Err("each closure file needs its names".into());
    }
    let shown = |n: &RawText| String::from_utf8_lossy(&n.0).into_owned();
    for (rel, d) in files.iter().zip(names) {
        let own = d.soname.as_ref();
        if let Some(so) = own.filter(|so| so.0 != base(rel).as_bytes()) {
            let so = shown(so);
            return Err(format!("{rel}: its DT_SONAME {so} is not its file name"));
        }
    }
    let outside: Vec<RawText> = OS_RUNTIME
        .iter()
        .map(|n| RawText(n.as_bytes().to_vec()))
        .collect();
    let order = load_order(names, &outside).map_err(|why| match why {
        ElfRefusal::Unnamed(i) => format!("{} has no DT_SONAME", files[i]),
        ElfRefusal::SameName(_, i) => {
            format!("two closure files carry the soname {}", base(files[i]))
        }
        ElfRefusal::Unmet(i, k) => format!(
            "{} needs {}, which no closure file carries as its soname",
            files[i],
            shown(&names[i].needed[k])
        ),
        ElfRefusal::Circle => "the closure's DT_NEEDED graph has a cycle".into(),
        // A file alone is refused for these, before its names are here.
        ElfRefusal::NotAnObject
        | ElfRefusal::Malformed
        | ElfRefusal::NoDynamicSection
        | ElfRefusal::Tag(_)
        | ElfRefusal::NoNameTable
        | ElfRefusal::Name
        | ElfRefusal::RunPath => format!("no order: {why:?}"),
    })?;
    let system = OS_RUNTIME
        .iter()
        .copied()
        .filter(|n| {
            let mut needed = names.iter().flat_map(|d| &d.needed);
            needed.any(|w| w.0 == n.as_bytes())
        })
        .collect();
    Ok(LoadPlan { order, system })
}

/// One loaded closure library: its soname, its handle and the SHA-256 it was checked against.
struct ClosureLib {
    soname: String,
    lib: LoadedLibrary,
    digest: [u8; 32],
}

/// **The threads this process runs now**: the entries of `/proc/self/task` but for those that are
/// ending. The kernel lists a thread for a moment after it was joined; it marks the thread as
/// ending before the join returns, and a thread so marked runs no more code of the process.
pub fn process_threads() -> Result<usize, FfiErr> {
    let mut running = 0;
    for task in std::fs::read_dir("/proc/self/task").map_err(FfiErr::Io)? {
        // A thread whose entry is gone by now has ended; one whose entry cannot be read counts.
        let ended = match std::fs::read_to_string(task.map_err(FfiErr::Io)?.path().join("stat")) {
            Ok(stat) => is_ending(&stat),
            Err(e) => e.kind() == std::io::ErrorKind::NotFound || e.raw_os_error() == Some(ESRCH),
        };
        running += usize::from(!ended);
    }
    Ok(running)
}

/// **Refuses a process with more than one thread** ([`FfiErr::EnvThreads`]), before a variable is
/// set: C code on another thread could read the environment, without the lock of Rust's standard
/// library, while it is written. With one thread, only the caller's own could start another.
pub fn check_single_thread() -> Result<(), FfiErr> {
    match process_threads()? {
        1 => Ok(()),
        n => Err(FfiErr::EnvThreads(n)),
    }
}

/// Linux's error for a thread that is gone.
const ESRCH: i32 = 3;

/// Whether a thread's `stat` line shows it ending: Linux's `PF_EXITING` in the ninth field, the
/// seventh after the thread's name, which stands in parentheses and may hold any character. A line
/// of another form is a running thread's.
pub(crate) fn is_ending(stat: &str) -> bool {
    let after = stat.rsplit_once(')').map(|(_, rest)| rest);
    let flags = after
        .and_then(|rest| rest.split_ascii_whitespace().nth(6))
        .and_then(|f| f.parse::<u32>().ok());
    flags.is_some_and(|f| f & 0x4 != 0)
}

/// **A loaded pinned closure**: its sealed tree (directory removed, memory files open for its life)
/// and each library's handle, in preload order. Kept for the process's life by its owner (each
/// handle keeps its object loaded).
pub struct PinnedClosure {
    // Field order is drop order: the handles close before the tree's memory files.
    libs: Vec<ClosureLib>,
    /// The OS runtime libraries the closure needs, loaded by soname before it (held so they stay
    /// loaded).
    _os: Vec<LoadedLibrary>,
    tree: std::sync::Mutex<PinnedTree>,
    digest: [u8; 32],
}

impl PinnedClosure {
    /// **Check and load a closure**: each file `(path, bytes, pin)` checked against its SHA-256 pin
    /// (a changed byte is [`FfiErr::PinMismatch`]), then [`PinnedClosure::open_with_env`] with the
    /// process's loader variables.
    pub fn require(
        files: &[(&str, &[u8], [u8; 32])],
        data_var: Option<&str>,
    ) -> Result<Self, FfiErr> {
        PinnedClosure::require_with_env(files, &LoaderEnv::of_process(), data_var)
    }

    /// [`PinnedClosure::require`] judged against the loader variables `env` (rule
    /// `loader-env-callsite`).
    pub fn require_with_env(
        files: &[(&str, &[u8], [u8; 32])],
        env: &LoaderEnv,
        data_var: Option<&str>,
    ) -> Result<Self, FfiErr> {
        let checked = files
            .iter()
            .map(|(rel, code, pin)| {
                PinnedBytes::check(code, pin)
                    .map(|c| (*rel, c))
                    .map_err(|got| FfiErr::PinMismatch {
                        expected: *pin,
                        got,
                    })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let refs: Vec<(&str, &PinnedBytes<'_>)> =
            checked.iter().map(|(rel, c)| (*rel, c)).collect();
        PinnedClosure::open_with_env(&refs, env, data_var)
    }

    /// **Load a closure from checked bytes**: refused while a loader variable is set; the preload
    /// order derived from the shared objects' bytes (`loadable_here`, [`load_plan`], refused before
    /// any load when a needed name is not covered); every file sealed ([`PinnedTree`]); the
    /// closure's data files (every file that is not a shared object: device code archives the
    /// vendor runtime reads by path) named, each by its sealed memory file's own `/proc/self/fd/N`
    /// name ([`PinnedTree::fd_path`]: no directory or link a process could swap), joined with `:`,
    /// in the process variable `data_var`, set by this code before any library loads, only while
    /// the process runs one thread ([`FfiErr::EnvThreads`]; the vendor's own way to find them; a
    /// closure with data files and no such variable is refused); each library loaded from its own
    /// memory file in that order ([`PinnedTree::open_library_fd`], which checks the object loaded
    /// under that name maps the file); the directory removed at once; then the process checked
    /// ([`PinnedClosure::check_process`]).
    pub fn open_with_env(
        files: &[(&str, &PinnedBytes<'_>)],
        env: &LoaderEnv,
        data_var: Option<&str>,
    ) -> Result<Self, FfiErr> {
        if let Some(name) = env.refused() {
            return Err(FfiErr::EnvRefused(name.to_string()));
        }
        let (mut objects, mut names, mut data) = (Vec::new(), Vec::new(), Vec::new());
        for (rel, b) in files {
            if loadable_here(b.bytes()) {
                names.push(names_of(rel, b.bytes()).map_err(FfiErr::ClosureOutside)?);
                objects.push(*rel);
            } else {
                data.push(*rel);
            }
        }
        let plan = load_plan(&objects, &names).map_err(FfiErr::ClosureOutside)?;
        let mut tree = PinnedTree::build_with_env(files, env)?;
        if !data.is_empty() {
            let var = data_var.ok_or_else(|| {
                FfiErr::ClosureOutside(format!(
                    "data files {data:?} but no variable names where they are"
                ))
            })?;
            let paths = data
                .iter()
                .map(|rel| {
                    tree.fd_path(rel)
                        .ok_or_else(|| FfiErr::InvalidLibraryName((*rel).to_string()))
                })
                .collect::<Result<Vec<_>, _>>()?;
            // The process must have one thread while a variable is set. The one closure with data
            // files, ROCm's, is opened after its driver checked the same (hip's
            // `RocmClosure::require_pinned`), and a later call there returns the open closure
            // without coming here.
            check_single_thread()?;
            std::env::set_var(var, paths.join(":"));
        }
        // The OS runtime libraries the closure needs load first, by soname from the system (outside
        // the pins, assumption code-pin), so every needed name of every closure file is loaded
        // before that file is: no run path is searched.
        let system = plan.system.iter().map(|n| LoadedLibrary::open(n));
        let os = system.collect::<Result<Vec<_>, _>>()?;
        let mut libs = Vec::with_capacity(objects.len());
        for i in plan.order {
            let rel = objects[i];
            let (lib, digest) = tree.open_library_fd(rel)?;
            libs.push(ClosureLib {
                // The plan refused a file whose soname is another.
                soname: base(rel).to_string(),
                lib,
                digest,
            });
        }
        tree.remove_dir()?;
        let digest = tree.tree_digest();
        let closure = PinnedClosure {
            libs,
            _os: os,
            tree: std::sync::Mutex::new(tree),
            digest,
        };
        closure.check_process()?;
        Ok(closure)
    }

    /// **The handle of closure library `soname`**, if the closure has it.
    pub fn library(&self, soname: &str) -> Option<&LoadedLibrary> {
        self.libs
            .iter()
            .find(|l| l.soname == soname)
            .map(|l| &l.lib)
    }

    /// The soname of the closure library whose stem ([`lib_stem`]) is `stem` (`libamdhip64.so`), if
    /// any.
    pub fn soname_of_stem(&self, stem: &str) -> Option<&str> {
        self.libs
            .iter()
            .find(|l| lib_stem(&l.soname) == Some(stem))
            .map(|l| l.soname.as_str())
    }

    /// **The SHA-256 closure library `soname` was checked against**, if the closure has it.
    pub fn digest_of(&self, soname: &str) -> Option<[u8; 32]> {
        self.libs
            .iter()
            .find(|l| l.soname == soname)
            .map(|l| l.digest)
    }

    /// The closure's sonames, in preload order.
    pub fn sonames(&self) -> impl Iterator<Item = &str> {
        self.libs.iter().map(|l| l.soname.as_str())
    }

    /// **The closure's digest**: [`PinnedTree::tree_digest`] of its file list (`<path> <sha256>`
    /// per file, list order), the SHA-256 of the closure list text.
    pub fn digest(&self) -> [u8; 32] {
        self.digest
    }

    /// **A library to be loaded against the closure needs only the closure**: every `DT_NEEDED`
    /// name of `code` is a closure soname or in [`OS_RUNTIME`], so its load searches no path.
    /// Checked before the library is loaded.
    pub fn check_needed(&self, what: &str, code: &PinnedBytes<'_>) -> Result<(), FfiErr> {
        let d = names_of(what, code.bytes()).map_err(FfiErr::ClosureOutside)?;
        let loaded_names = crate::loaded_objects();
        for n in &d.needed {
            if self.libs.iter().any(|l| l.soname.as_bytes() == n.0) {
                continue;
            }
            let Some(n) = OS_RUNTIME.iter().find(|os| os.as_bytes() == n.0) else {
                return Err(FfiErr::ClosureOutside(format!(
                    "{what} needs {}, which no closure file carries as its soname",
                    String::from_utf8_lossy(&n.0)
                )));
            };
            // An OS runtime library must already be loaded, so the library's run path is never
            // searched for it.
            if !loaded_names.iter().any(|o| base(o) == *n) {
                return Err(FfiErr::ClosureOutside(format!(
                    "{what} needs {n}, which is not loaded yet"
                )));
            }
        }
        Ok(())
    }

    /// **The process check** ([`check_closure`] over `dl_iterate_phdr` and `/proc/self/maps`):
    /// every closure library is loaded from its own sealed memory file, and no object outside the
    /// process's pinned files carries a closure library's name. Run after the closure loads and
    /// after each library loaded against it.
    pub fn check_process(&self) -> Result<(), FfiErr> {
        let objects = loaded_ids();
        let ids = self
            .tree
            .lock()
            .map_err(|_| FfiErr::ClosureOutside("closure tree lock poisoned".into()))?
            .file_ids()?;
        let closure: Vec<(&str, FileId)> = self
            .libs
            .iter()
            .filter_map(|l| {
                ids.iter()
                    .find(|(so, _)| base(so) == l.soname)
                    .map(|(_, id)| (l.soname.as_str(), *id))
            })
            .collect();
        if closure.len() != self.libs.len() {
            return Err(FfiErr::ClosureOutside(
                "a closure library has no sealed file".into(),
            ));
        }
        check_closure(&objects, &closure, &sealed_ids()?)
            .map_err(|why| in_words(why, &objects, &closure))
    }
}
