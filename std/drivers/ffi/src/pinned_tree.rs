//! **A vendor library tree loaded only from pinned bytes**, for a library that reads more of its
//! own files after it is loaded (hipBLASLt reads its kernel objects from `hipblaslt/library/` next
//! to its shared object, lazily, at the first use of each solution). [`PinnedTree::build`] writes
//! each file's checked bytes ([`PinnedBytes::check`]) to its own anonymous memory file, seals it
//! (no write, grow or shrink, and no further seal: `F_SEAL_WRITE | F_SEAL_GROW | F_SEAL_SHRINK |
//! F_SEAL_SEAL`), reads the sealed bytes back and re-checks their SHA-256, and links each file's
//! path in a fresh private directory (`mkdtemp`, mode 0700) to that memory file
//! (`/proc/self/fd/N`). The library is then loaded from its path in the directory
//! ([`PinnedTree::open_library`]), so it finds its own files where it expects them, with no
//! environment variable. Every byte it can read through the directory is sealed, checked bytes:
//! what another process of the same user could still do while the directory exists is replace a
//! link, never the bytes behind one. [`PinnedTree::remove_dir`] deletes the directory, after which
//! no path in it opens. `PinnedLibrary` and `PinnedClosure` delete it as they open; hipBLASLt's
//! tree keeps it while the tree lives, since hipBLASLt reads its kernel objects lazily. The memory
//! files stay open for as long as the tree lives (assumption `code-pin`).

use std::ffi::{c_char, c_int, c_uint, CString};
use std::io::Write;
use std::os::fd::{AsRawFd, FromRawFd};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::{DirBuilderExt, FileExt};
use std::path::{Path, PathBuf};

use crate::checks::env::EnvVar;
use crate::checks::loaded::{
    check_tree, env_lines, first_set, mapped_id, tree_path_ok, FileId, LoadedFault,
};
use crate::{FfiErr, LoadedLibrary, LoadedObject, PinnedBytes};
use coral_tcb::digest::sha256;

/// `MFD_CLOEXEC` (`<linux/memfd.h>`).
const MFD_CLOEXEC: c_uint = 1;
/// `MFD_ALLOW_SEALING` (`<linux/memfd.h>`).
const MFD_ALLOW_SEALING: c_uint = 2;
/// `F_ADD_SEALS` (`<linux/fcntl.h>`: `F_LINUX_SPECIFIC_BASE + 9`).
const F_ADD_SEALS: c_int = 1033;
/// `F_GET_SEALS` (`F_LINUX_SPECIFIC_BASE + 10`).
const F_GET_SEALS: c_int = 1034;
/// `F_SEAL_SEAL | F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_WRITE` (1, 2, 4, 8).
const SEALS: c_int = 1 | 2 | 4 | 8;

extern "C" {
    /// glibc 2.27 and later, musl 1.1.20 and later.
    fn memfd_create(name: *const c_char, flags: c_uint) -> c_int;
    /// POSIX `fcntl`, here only with an `int` third argument.
    fn fcntl(fd: c_int, cmd: c_int, ...) -> c_int;
    /// POSIX `mkdtemp`: creates a fresh directory, mode 0700, from a template ending in `XXXXXX`.
    fn mkdtemp(template: *mut c_char) -> *mut c_char;
    /// glibc 2.2.4 and later: calls `callback` once per loaded object (the executable, every shared
    /// object).
    fn dl_iterate_phdr(
        callback: unsafe extern "C" fn(
            info: *mut DlPhdrInfo,
            size: usize,
            data: *mut std::ffi::c_void,
        ) -> c_int,
        data: *mut std::ffi::c_void,
    ) -> c_int;
    /// glibc: the page size the loader maps objects with.
    fn getpagesize() -> c_int;
    /// POSIX `mmap`, on a 64-bit Linux, whose `off_t` is 64 bits.
    fn mmap(
        addr: *mut std::ffi::c_void,
        len: usize,
        prot: c_int,
        flags: c_int,
        fd: c_int,
        off: i64,
    ) -> *mut std::ffi::c_void;
    /// POSIX `munmap`.
    fn munmap(addr: *mut std::ffi::c_void, len: usize) -> c_int;
}

/// The leading fields of glibc's `struct dl_phdr_info` (`<link.h>`): the load bias, the object's
/// name (the path it was loaded from, empty for the executable) and its program headers. Only these
/// four are read.
#[repr(C)]
struct DlPhdrInfo {
    addr: usize,
    name: *const c_char,
    phdr: *const Elf64Phdr,
    phnum: u16,
}

/// `Elf64_Phdr` (`<elf.h>`).
#[repr(C)]
struct Elf64Phdr {
    p_type: u32,
    p_flags: u32,
    p_offset: u64,
    p_vaddr: u64,
    p_paddr: u64,
    p_filesz: u64,
    p_memsz: u64,
    p_align: u64,
}

/// `PT_LOAD`.
const PT_LOAD: u32 = 1;

/// `PF_X`: a program header flag, the segment is mapped executable.
pub(crate) const PF_X: u32 = 1;

/// One loadable segment of a loaded object: its address range `[start, end)` and its `p_flags`.
#[derive(Clone, Copy)]
pub(crate) struct Segment {
    start: usize,
    end: usize,
    pub(crate) flags: u32,
}

/// One loaded object: the path it was loaded from, the address of its first loadable segment
/// (`None` without one) and each loadable segment.
pub(crate) struct Loaded {
    pub(crate) name: String,
    pub(crate) first_load: Option<usize>,
    segments: Vec<Segment>,
}

/// `dl_iterate_phdr`'s callback: push the object's name and loadable segments onto the
/// `Vec<Loaded>` at `data`.
unsafe extern "C" fn push_loaded(
    info: *mut DlPhdrInfo,
    _size: usize,
    data: *mut std::ffi::c_void,
) -> c_int {
    // SAFETY: glibc passes a live `dl_phdr_info` whose `dlpi_name` is a NUL-terminated string (or null) and whose
    // `dlpi_phdr` points at `dlpi_phnum` program headers; `data` is the `&mut Vec<Loaded>` `loaded` passed, alive for
    // the whole iteration.
    unsafe {
        let out = &mut *data.cast::<Vec<Loaded>>();
        let i = &*info;
        if i.name.is_null() {
            return 0;
        }
        let headers: &[Elf64Phdr] = if i.phdr.is_null() {
            &[]
        } else {
            std::slice::from_raw_parts(i.phdr, usize::from(i.phnum))
        };
        let first_load = headers
            .iter()
            .find(|h| h.p_type == PT_LOAD)
            .and_then(|h| usize::try_from(h.p_vaddr).ok())
            .map(|v| i.addr.wrapping_add(v));
        let segments = headers
            .iter()
            .filter(|h| h.p_type == PT_LOAD)
            .filter_map(|h| {
                let start = i.addr.wrapping_add(usize::try_from(h.p_vaddr).ok()?);
                let end = start.checked_add(usize::try_from(h.p_memsz).ok()?)?;
                Some(Segment {
                    start,
                    end,
                    flags: h.p_flags,
                })
            })
            .collect();
        let name = std::ffi::CStr::from_ptr(i.name)
            .to_string_lossy()
            .into_owned();
        out.push(Loaded {
            name,
            first_load,
            segments,
        });
    }
    0
}

/// Every object loaded in the process, with its loadable segments (`dl_iterate_phdr`).
pub(crate) fn loaded() -> Vec<Loaded> {
    let mut out: Vec<Loaded> = Vec::new();
    // SAFETY: `push_loaded` matches the callback signature and only writes through `data`, which points at `out` for
    // the duration of the call.
    unsafe {
        dl_iterate_phdr(push_loaded, std::ptr::from_mut(&mut out).cast());
    }
    out
}

/// **The system objects a pinned library may load after its open**: glibc's SSSD name-service
/// module, which a host name lookup loads (RCCL looks up the host at communicator setup), at the
/// system C runtime's library paths. Exact paths, no pattern.
pub const LATER_LOAD_ALLOWED: &[&str] = &[
    "/lib/x86_64-linux-gnu/libnss_sss.so.2",
    "/usr/lib/x86_64-linux-gnu/libnss_sss.so.2",
    "/lib64/libnss_sss.so.2",
    "/usr/lib64/libnss_sss.so.2",
];

/// **The directory of every object loaded from a sealed memory file** (`/proc/self/fd/N`).
pub const PINNED_FD_DIR: &str = "/proc/self/fd";

/// **Every object loaded in the process**, by the path it was loaded from (`dl_iterate_phdr`).
pub fn loaded_objects() -> Vec<String> {
    loaded().into_iter().map(|l| l.name).collect()
}

/// **Every object loaded in the process, with the file it maps**: its path and the (device, inode)
/// of the file mapped at its first loadable segment (`None` when it has none or the mapping cannot
/// be read).
pub fn loaded_ids() -> Vec<LoadedObject> {
    loaded()
        .into_iter()
        .map(|l| (l.name, l.first_load.and_then(|a| mapped_file_id(a).ok())))
        .collect()
}

/// **The (device, inode) of the file mapped at `addr`**, by the text of `/proc/self/maps`
/// ([`mapped_id`]): the file actually mapped, whatever path it was opened by, with the device as
/// `st_dev` encodes it. The text needs no capability (following `/proc/self/map_files` links needs
/// `CAP_CHECKPOINT_RESTORE`).
pub(crate) fn mapped_file_id(addr: usize) -> std::io::Result<FileId> {
    let maps = std::fs::read("/proc/self/maps")?;
    mapped_id(&maps, addr as u64).ok_or_else(|| {
        std::io::Error::other(format!(
            "no mapping holds address {addr:#x}, or a line is not the kernel's"
        ))
    })
}

/// **The (device, inode) that `/proc/self/maps` shows for `file`**, read from a temporary mapping
/// of its first page. It is what [`loaded_ids`] gives for a library loaded from the same file.
/// `stat` may give another device: for a file on an overlay (a container's own files) Linux 6.1
/// gives the overlay's device in `stat` and the disk's in the maps, while 6.8 gives the same one in
/// both.
///
/// # Errors
/// A file that cannot be mapped, such as an empty one, or a mapping that the maps do not show.
pub fn id_in_maps(file: &std::fs::File) -> std::io::Result<FileId> {
    const PROT_READ: c_int = 1;
    const MAP_PRIVATE: c_int = 2;
    if file.metadata()?.len() == 0 {
        return Err(std::io::Error::other("an empty file has no mapping"));
    }
    // SAFETY: a new private mapping, read only, of an open descriptor, at an address of the
    // kernel's choice; nothing reads it.
    let at = unsafe {
        mmap(
            std::ptr::null_mut(),
            1,
            PROT_READ,
            MAP_PRIVATE,
            file.as_raw_fd(),
            0,
        )
    };
    // `MAP_FAILED` is -1.
    if at.addr() == usize::MAX {
        return Err(std::io::Error::last_os_error());
    }
    let id = mapped_file_id(at.addr());
    // SAFETY: the mapping made above, which nothing else knows.
    if unsafe { munmap(at, 1) } != 0 {
        return Err(std::io::Error::last_os_error());
    }
    id
}

/// **The loader variables a pinned load refuses**: each makes the dynamic loader take a shared
/// object from a path the pin does not cover (a search path, a preload, an audit library).
pub const LOADER_ENV: &[&str] = &["LD_LIBRARY_PATH", "LD_PRELOAD", "LD_AUDIT"];

/// The start-time environment the loader read (`NAME=value` entries, NUL-separated).
const ENVIRON: &str = "/proc/self/environ";
/// The system preload list the loader reads at exec.
const PRELOAD_LIST: &str = "/etc/ld.so.preload";

/// **What the system preload list at `path` makes the loader preload, as a refusal value**: `None`
/// when the file is missing or holds only ASCII whitespace; its raw bytes (any bytes, UTF-8 or not:
/// a path is a byte string) when it holds anything else; `"unreadable"` on any other read error (a
/// directory, no permission, an I/O error), so a list that cannot be read refuses rather than
/// counting as empty.
pub fn preload_list(path: &Path) -> Option<std::ffi::OsString> {
    use std::os::unix::ffi::OsStringExt;
    match std::fs::read(path) {
        Ok(raw) if raw.iter().all(u8::is_ascii_whitespace) => None,
        Ok(raw) => Some(std::ffi::OsString::from_vec(raw)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
        Err(_) => Some("unreadable".into()),
    }
}

/// What is asked to hold nothing: the loader variables, and in the place of a name the two files
/// that the loader reads itself.
const ASKED: [&str; 5] = [
    LOADER_ENV[0],
    LOADER_ENV[1],
    LOADER_ENV[2],
    ENVIRON,
    PRELOAD_LIST,
];

/// **A snapshot of the variables** a pinned load is judged against. Production loads take
/// [`LoaderEnv::of_process`] (one read of the process environment); a test hands in an explicit
/// view, so no test reads or writes the process environment.
#[derive(Debug, Default)]
pub struct LoaderEnv(Vec<EnvVar>);

impl LoaderEnv {
    /// **The process's variables**: those of the environment the process was started with
    /// (`/proc/self/environ`, what the dynamic loader read at exec) and of its current environment;
    /// and, under its own path as the name, the system preload list `/etc/ld.so.preload`, which the
    /// loader also reads at exec, when it names anything ([`preload_list`]). An unreadable
    /// `/proc/self/environ` or preload list refuses too (fail closed); only a missing preload list
    /// counts as empty.
    pub fn of_process() -> LoaderEnv {
        let mut env = LoaderEnv::of(std::env::vars_os());
        match std::fs::read(ENVIRON) {
            Ok(raw) => env.0.extend(env_lines(&raw)),
            Err(_) => env.0.push(EnvVar::of(ENVIRON.as_bytes(), b"unreadable")),
        }
        if let Some(list) = preload_list(Path::new(PRELOAD_LIST)) {
            env.0
                .push(EnvVar::of(PRELOAD_LIST.as_bytes(), list.as_bytes()));
        }
        env
    }

    /// The variables `vars` (name, value).
    pub fn of(vars: impl Iterator<Item = (std::ffi::OsString, std::ffi::OsString)>) -> LoaderEnv {
        LoaderEnv(
            vars.map(|(n, v)| EnvVar::of(n.as_bytes(), v.as_bytes()))
                .collect(),
        )
    }

    /// **The first loader variable set to a non-empty value**, if any ([`first_set`]). The loader
    /// ignores an empty one (glibc reads `LD_LIBRARY_PATH`, `LD_PRELOAD` and `LD_AUDIT` only when
    /// non-empty); any other value, `:` or a space included, counts (`:` adds the current directory
    /// to the search path).
    pub fn refused(&self) -> Option<&'static str> {
        first_set(&self.0, &ASKED).map(|k| ASKED[k])
    }
}

/// What of `objects` or `libs` a [`LoadedFault`] speaks of, in words.
pub(crate) fn in_words(
    why: LoadedFault,
    objects: &[LoadedObject],
    libs: &[(&str, FileId)],
) -> FfiErr {
    let (what, fault) = match why {
        LoadedFault::NotLoaded(k) => (libs[k].0, "is not loaded from its sealed memory file"),
        LoadedFault::OtherFile(i) => (&*objects[i].0, "does not map its sealed memory file"),
        LoadedFault::InTheFolder(i) => (
            &*objects[i].0,
            "is loaded from the pinned tree's directory but is not a pinned file",
        ),
        LoadedFault::SecondCopy(i) => (
            &*objects[i].0,
            "is loaded from outside the pinned files (a second copy of a pinned library)",
        ),
    };
    FfiErr::ClosureOutside(format!("{what} {fault}"))
}

/// **The digest of a pinned file list**: the SHA-256 of one `<path> <sha256 in lowercase hex>` line
/// per file, in order (the package's `library-files` text). [`PinnedTree::tree_digest`] is this
/// over the tree's files.
pub fn file_list_digest<'a>(files: impl IntoIterator<Item = (&'a str, [u8; 32])>) -> [u8; 32] {
    let mut text = String::new();
    for (rel, digest) in files {
        text.push_str(rel);
        text.push(' ');
        for b in digest {
            text.push(char::from(b"0123456789abcdef"[usize::from(b >> 4)]));
            text.push(char::from(b"0123456789abcdef"[usize::from(b & 15)]));
        }
        text.push('\n');
    }
    sha256(text.as_bytes())
}

/// One file of the tree: its path in the directory, its sealed memory file and the SHA-256 it was
/// checked against.
struct TreeFile {
    rel: String,
    _file: std::fs::File,
    digest: [u8; 32],
}

/// **A pinned library tree**: the sealed memory files of every file, kept open for as long as the
/// tree lives, and the private directory linking their paths to them, until
/// [`PinnedTree::remove_dir`].
pub struct PinnedTree {
    dir: Option<PathBuf>,
    files: Vec<TreeFile>,
}

/// `file` holds `bytes` and nothing else, read back byte for byte. `bytes` are those whose hash was
/// the pin's, borrowed since then, so this says what a second hash over the file would.
pub(crate) fn holds_exactly(file: &std::fs::File, bytes: &[u8]) -> Result<(), FfiErr> {
    // No fewer (`read_exact_at` would fail) and no more (a size past the byte count would leave
    // bytes the comparison never read).
    let size = file.metadata().map_err(FfiErr::Io)?.len();
    if usize::try_from(size).ok() != Some(bytes.len()) {
        return Err(FfiErr::Io(std::io::Error::other(
            "pinned tree: the sealed file's size is not the byte count",
        )));
    }
    let mut back = vec![0u8; bytes.len()];
    file.read_exact_at(&mut back, 0).map_err(FfiErr::Io)?;
    if back != bytes {
        return Err(FfiErr::Io(std::io::Error::other(
            "pinned tree: sealed bytes differ from the checked ones",
        )));
    }
    Ok(())
}

/// A sealed anonymous memory file holding exactly `code`'s bytes, re-checked after sealing.
fn sealed_file(code: &PinnedBytes<'_>) -> Result<std::fs::File, FfiErr> {
    // SAFETY: a static NUL-terminated name; an int flag.
    let fd = unsafe {
        memfd_create(
            c"coral-pinned-tree".as_ptr(),
            MFD_CLOEXEC | MFD_ALLOW_SEALING,
        )
    };
    if fd < 0 {
        return Err(FfiErr::Io(std::io::Error::last_os_error()));
    }
    // SAFETY: `fd` is a fresh descriptor this call owns; the `File` closes it once.
    let mut file = unsafe { std::fs::File::from_raw_fd(fd) };
    file.write_all(code.bytes()).map_err(FfiErr::Io)?;
    // SAFETY: `fcntl(F_ADD_SEALS)` on our own descriptor with an `int` seal mask.
    if unsafe { fcntl(file.as_raw_fd(), F_ADD_SEALS, SEALS) } != 0 {
        return Err(FfiErr::Io(std::io::Error::last_os_error()));
    }
    // SAFETY: `fcntl(F_GET_SEALS)` on our own descriptor, no third argument used.
    let got = unsafe { fcntl(file.as_raw_fd(), F_GET_SEALS, 0) };
    if got < 0 || got & SEALS != SEALS {
        return Err(FfiErr::Io(std::io::Error::other(
            "pinned tree: the memory file is not sealed",
        )));
    }
    holds_exactly(&file, code.bytes())?;
    Ok(file)
}

/// The registry behind [`sealed_ids`]: the files a loaded object may map and still count as pinned
/// (`PinnedClosure::check_process`).
static SEALED: std::sync::Mutex<Vec<(u64, u64)>> = std::sync::Mutex::new(Vec::new());

/// **The (device, inode) of every sealed pinned file open in the process** (the registry every
/// [`PinnedTree`] adds its files to when built and removes them from when dropped).
pub fn sealed_ids() -> Result<Vec<(u64, u64)>, FfiErr> {
    SEALED
        .lock()
        .map(|v| v.clone())
        .map_err(|_| FfiErr::Io(std::io::Error::other("pinned tree: registry poisoned")))
}

/// The (device, inode) of `file` (`fstat`).
fn file_id(file: &std::fs::File) -> Result<(u64, u64), FfiErr> {
    use std::os::unix::fs::MetadataExt;
    let m = file.metadata().map_err(FfiErr::Io)?;
    Ok((m.dev(), m.ino()))
}

/// The `/proc/self/fd/N` name of `file`'s descriptor.
fn fd_name(file: &std::fs::File) -> String {
    format!("/proc/self/fd/{}", file.as_raw_fd())
}

/// `addr` lies inside a loadable segment of the object loaded under `name` (`rel` names it in
/// messages): that segment and the object's load base ([`map_start`]).
fn symbol_in(name: &str, rel: &str, addr: usize) -> Result<(Segment, usize), FfiErr> {
    let objects = loaded();
    let Some(o) = objects.iter().find(|l| l.name == name) else {
        return Err(FfiErr::ClosureOutside(format!(
            "{rel} is not loaded from the pinned tree"
        )));
    };
    match (
        o.segments.iter().find(|s| s.start <= addr && addr < s.end),
        o.first_load,
    ) {
        (Some(s), Some(first)) => Ok((*s, map_start(first))),
        _ => Err(FfiErr::ClosureOutside(format!(
            "a symbol resolved on {rel} lies outside its loaded segments"
        ))),
    }
}

/// **The load base `dladdr` reports for an object** (`dli_fbase`, glibc's `l_map_start`): the
/// address of its first loadable segment rounded down to the loader's page.
fn map_start(first_load: usize) -> usize {
    // SAFETY: no arguments; returns the page size, a power of two.
    let page = usize::try_from(unsafe { getpagesize() })
        .unwrap_or(1)
        .max(1);
    first_load & !(page - 1)
}

/// The load base ([`map_start`]) of the loaded object with a loadable segment holding `addr` (tests
/// only).
#[cfg(test)]
pub(crate) fn object_base(addr: usize) -> Option<usize> {
    let objects = loaded();
    let o = objects
        .iter()
        .find(|l| l.segments.iter().any(|s| s.start <= addr && addr < s.end))?;
    o.first_load.map(map_start)
}

/// **A fresh private directory** (mode 0700) under the system's temporary directory; the caller
/// removes it.
pub fn private_dir() -> Result<PathBuf, FfiErr> {
    let mut base = std::env::temp_dir();
    base.push("coral-pinned-tree-XXXXXX");
    let template = CString::new(base.into_os_string().into_encoded_bytes())
        .map_err(|_| FfiErr::InvalidLibraryName("temporary directory path".into()))?;
    let mut raw = template.into_bytes_with_nul();
    // SAFETY: `raw` is a writable NUL-terminated template ending in `XXXXXX`; mkdtemp edits it in place.
    let made = unsafe { mkdtemp(raw.as_mut_ptr().cast()) };
    if made.is_null() {
        return Err(FfiErr::Io(std::io::Error::last_os_error()));
    }
    raw.pop();
    let s = String::from_utf8(raw)
        .map_err(|_| FfiErr::InvalidLibraryName("temporary directory path".into()))?;
    Ok(PathBuf::from(s))
}

impl PinnedTree {
    /// **Build the tree of `files`** (each a relative path of plain components, [`tree_path_ok`],
    /// and its checked bytes; no path twice): each file sealed in its own memory file, re-checked,
    /// and linked at its path in a fresh private directory. Any OS error, or a path refused, fails
    /// the build and removes the directory.
    pub fn build(files: &[(&str, &PinnedBytes<'_>)]) -> Result<PinnedTree, FfiErr> {
        PinnedTree::build_with_env(files, &LoaderEnv::of_process())
    }

    /// [`PinnedTree::build`] judged against the loader variables `env` (refused while one is set
    /// non-empty). Only this crate and test code call it with anything but the process's own
    /// snapshot (rule `loader-env-callsite`).
    pub fn build_with_env(
        files: &[(&str, &PinnedBytes<'_>)],
        env: &LoaderEnv,
    ) -> Result<PinnedTree, FfiErr> {
        if let Some(name) = env.refused() {
            return Err(FfiErr::EnvRefused(name.to_string()));
        }
        for (i, (rel, _)) in files.iter().enumerate() {
            if !tree_path_ok(rel) || files[..i].iter().any(|(r, _)| r == rel) {
                return Err(FfiErr::InvalidLibraryName((*rel).to_string()));
            }
        }
        let mut tree = PinnedTree {
            dir: Some(private_dir()?),
            files: Vec::with_capacity(files.len()),
        };
        for (rel, code) in files {
            let file = sealed_file(code)?;
            let link = tree.path_of(rel)?;
            if let Some(parent) = link.parent() {
                std::fs::DirBuilder::new()
                    .recursive(true)
                    .mode(0o700)
                    .create(parent)
                    .map_err(FfiErr::Io)?;
            }
            std::os::unix::fs::symlink(format!("/proc/self/fd/{}", file.as_raw_fd()), &link)
                .map_err(FfiErr::Io)?;
            let id = file_id(&file)?;
            SEALED
                .lock()
                .map_err(|_| FfiErr::Io(std::io::Error::other("pinned tree: registry poisoned")))?
                .push(id);
            tree.files.push(TreeFile {
                rel: (*rel).to_string(),
                _file: file,
                digest: code.digest(),
            });
        }
        Ok(tree)
    }

    /// The path of `rel` in the directory; refused once the directory is removed.
    fn path_of(&self, rel: &str) -> Result<PathBuf, FfiErr> {
        let Some(dir) = &self.dir else {
            return Err(FfiErr::Io(std::io::Error::other(
                "pinned tree: the directory was removed",
            )));
        };
        Ok(dir.join(rel))
    }

    /// **Load the library at `rel`** (a file of the tree) from its path in the directory (`dlopen`,
    /// `RTLD_NOW | RTLD_LOCAL`), and the SHA-256 its bytes were checked against. Refused for a path
    /// not in the tree or once the directory is removed.
    pub fn open_library(&self, rel: &str) -> Result<(LoadedLibrary, [u8; 32]), FfiErr> {
        let Some(f) = self.files.iter().find(|f| f.rel == rel) else {
            return Err(FfiErr::InvalidLibraryName(rel.to_string()));
        };
        let path = self.path_of(rel)?;
        let name = path
            .to_str()
            .ok_or_else(|| FfiErr::InvalidLibraryName(rel.to_string()))?;
        Ok((LoadedLibrary::open(name)?, f.digest))
    }

    /// **Load the library at `rel` from its own memory file** (`dlopen` of `/proc/self/fd/N`,
    /// `RTLD_NOW | RTLD_LOCAL`), never through the directory, so no link swap can reach it, and the
    /// SHA-256 its bytes were checked against. For a library that needs no sibling file (cuBLASLt);
    /// a library that finds its closure or its own data files next to itself (`$ORIGIN`, its own
    /// loaded path) is opened by [`PinnedTree::open_library`].
    ///
    /// The loader reuses an already loaded object of the same name, and `/proc/self/fd/N` names are
    /// reused once a descriptor closes, so an earlier pinned library still loaded under this name
    /// would be returned with this tree's digest. The load is therefore checked: the object loaded
    /// under this name must map this file ([`PinnedTree::check_fd_mapping`]), else it is refused.
    pub fn open_library_fd(&self, rel: &str) -> Result<(LoadedLibrary, [u8; 32]), FfiErr> {
        let Some(f) = self.files.iter().find(|f| f.rel == rel) else {
            return Err(FfiErr::InvalidLibraryName(rel.to_string()));
        };
        let lib = LoadedLibrary::open(&fd_name(&f._file))?;
        self.check_fd_mapping(rel, &fd_name(&f._file))?;
        Ok((lib, f.digest))
    }

    /// **The object loaded under `name` maps `rel`'s sealed memory file**: its first loadable
    /// segment's mapping has the memory file's device and inode. An object of that name mapping
    /// another file (an earlier pinned library still loaded under a reused `/proc/self/fd/N`) is
    /// refused.
    pub fn check_fd_mapping(&self, rel: &str, name: &str) -> Result<(), FfiErr> {
        use std::os::unix::fs::MetadataExt;
        let Some(f) = self.files.iter().find(|f| f.rel == rel) else {
            return Err(FfiErr::InvalidLibraryName(rel.to_string()));
        };
        let objects = loaded();
        let Some(o) = objects.iter().find(|l| l.name == name) else {
            return Err(FfiErr::ClosureOutside(format!("{name} is not loaded")));
        };
        let want = f._file.metadata().map_err(FfiErr::Io)?;
        let at = o
            .first_load
            .ok_or_else(|| FfiErr::ClosureOutside(format!("{name} has no loadable segment")))?;
        if mapped_file_id(at).map_err(FfiErr::Io)? != (want.dev(), want.ino()) {
            return Err(FfiErr::ClosureOutside(format!(
                "{name} does not map the sealed memory file of {rel}"
            )));
        }
        Ok(())
    }

    /// **The symbol check for a library loaded from its memory file**
    /// ([`PinnedTree::open_library_fd`]): `addr` lies inside a loadable segment of the object
    /// loaded as `rel`'s `/proc/self/fd/N`, so the symbol is that pinned object's own code.
    pub fn check_symbol_in_fd(&self, rel: &str, addr: usize) -> Result<(), FfiErr> {
        self.segment_in_fd(rel, addr).map(|_| ())
    }

    /// [`PinnedTree::check_symbol_in_fd`], returning the loadable segment holding `addr` (its
    /// flags: the function check's `PF_X`) and the object's load base (the function check's owner),
    /// for `PinnedLibrary::function_address`.
    pub(crate) fn segment_in_fd(&self, rel: &str, addr: usize) -> Result<(Segment, usize), FfiErr> {
        symbol_in(&self.fd_path_of(rel)?, rel, addr)
    }

    /// [`PinnedTree::fd_path`], refused for a path not in the tree.
    pub(crate) fn fd_path_of(&self, rel: &str) -> Result<String, FfiErr> {
        self.fd_path(rel)
            .ok_or_else(|| FfiErr::InvalidLibraryName(rel.to_string()))
    }

    /// **The boot check of a loaded closure**: every shared object of `libs` (paths in this tree:
    /// the tree's library and the libraries it loads, each a file that `loadable_here` of
    /// `checks::elf` tells by its bytes) is loaded at exactly its path in this tree and maps
    /// exactly its sealed memory file (the device and inode of the mapping of its first loadable
    /// segment, the `/proc/self/maps` line holding it, are the memory file's, `fstat`), so a link
    /// replaced before the load is refused; and no other object carries a lib's name or stem or
    /// sits under the directory without mapping a pinned file ([`check_tree`] over
    /// `dl_iterate_phdr`). Refused for a path not in the tree and once the directory is removed.
    pub fn check_loaded(&self, libs: &[&str]) -> Result<(), FfiErr> {
        let dir = self
            .dir
            .as_deref()
            .and_then(|d| d.to_str())
            .ok_or_else(|| FfiErr::InvalidLibraryName("the pinned tree's directory".into()))?;
        let ids = self.file_ids()?;
        let libs = libs
            .iter()
            .map(|rel| {
                ids.iter()
                    .find(|(r, _)| r == rel)
                    .map(|(_, id)| (*rel, *id))
                    .ok_or_else(|| FfiErr::InvalidLibraryName((*rel).to_string()))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let objects = loaded_ids();
        check_tree(&objects, dir, &libs, &sealed_ids()?)
            .map_err(|why| in_words(why, &objects, &libs))
    }

    /// **The symbol check**: `addr` (a symbol `dlsym` resolved on the handle of the library at
    /// `rel`) lies inside a loadable segment of the object loaded from `rel`'s path in this tree,
    /// so the symbol is that pinned object's own code and not a same-named one from another loaded
    /// object. Run after [`PinnedTree::check_loaded`], which ties that object to its sealed memory
    /// file. Refused once the directory is removed.
    pub fn check_symbol_in(&self, rel: &str, addr: usize) -> Result<(), FfiErr> {
        let path = self.path_of(rel)?;
        let path = path
            .to_str()
            .ok_or_else(|| FfiErr::InvalidLibraryName(rel.to_string()))?;
        symbol_in(path, rel, addr).map(|_| ())
    }

    /// **The directory check**: the directory holds exactly the tree's files, each a link to its
    /// own sealed memory file (`/proc/self/fd/N` of that file), and nothing else but the
    /// subdirectories they sit in. A missing file, a file planted beside them (a kernel object the
    /// library would pick up outside the pins and the tree digest) or a link pointing anywhere else
    /// is refused. Refused once the directory is removed.
    pub fn check_dir(&self) -> Result<(), FfiErr> {
        let Some(dir) = self.dir.as_deref() else {
            return Err(FfiErr::Io(std::io::Error::other(
                "pinned tree: the directory was removed",
            )));
        };
        let refuse = |why: String| {
            Err(FfiErr::ClosureOutside(format!(
                "pinned tree directory: {why}"
            )))
        };
        let mut pending = vec![dir.to_path_buf()];
        let mut seen = 0usize;
        while let Some(d) = pending.pop() {
            for e in std::fs::read_dir(&d).map_err(FfiErr::Io)? {
                let path = e.map_err(FfiErr::Io)?.path();
                let meta = std::fs::symlink_metadata(&path).map_err(FfiErr::Io)?;
                if meta.is_dir() {
                    pending.push(path);
                    continue;
                }
                let rel = path
                    .strip_prefix(dir)
                    .ok()
                    .and_then(|r| r.to_str())
                    .unwrap_or("");
                let Some(f) = self.files.iter().find(|f| f.rel == rel) else {
                    return refuse(format!("{} is not a file of the tree", path.display()));
                };
                let want = format!("/proc/self/fd/{}", f._file.as_raw_fd());
                if !meta.file_type().is_symlink()
                    || std::fs::read_link(&path).map_err(FfiErr::Io)?.as_os_str() != want.as_str()
                {
                    return refuse(format!("{rel} is not the link to its sealed memory file"));
                }
                seen += 1;
            }
        }
        if seen != self.files.len() {
            return refuse(format!("{seen} links for {} files", self.files.len()));
        }
        Ok(())
    }

    /// **Each file's path and the (device, inode) of its sealed memory file.**
    pub fn file_ids(&self) -> Result<Vec<(String, FileId)>, FfiErr> {
        self.files
            .iter()
            .map(|f| Ok((f.rel.clone(), file_id(&f._file)?)))
            .collect()
    }

    /// **The `/proc/self/fd/N` name of `rel`'s sealed memory file** (`None` for a path not in the
    /// tree): a path that opens exactly the sealed bytes, with no directory or link in between.
    pub fn fd_path(&self, rel: &str) -> Option<String> {
        self.files
            .iter()
            .find(|f| f.rel == rel)
            .map(|f| fd_name(&f._file))
    }

    /// The directory, while it exists.
    pub fn dir(&self) -> Option<&std::path::Path> {
        self.dir.as_deref()
    }

    /// The tree's files: each path and the SHA-256 its bytes were checked against.
    pub fn digests(&self) -> impl Iterator<Item = (&str, [u8; 32])> {
        self.files.iter().map(|f| (f.rel.as_str(), f.digest))
    }

    /// **The tree's digest**: the SHA-256 of its file list, one `<path> <sha256 in lowercase hex>`
    /// line per file in build order (the package's `library-files` text). One value naming every
    /// file's bytes, so a key over it changes when any file of the tree (a shared object, a kernel
    /// object, a table) does, not only when its first file does.
    pub fn tree_digest(&self) -> [u8; 32] {
        file_list_digest(self.files.iter().map(|f| (f.rel.as_str(), f.digest)))
    }

    /// **Delete the directory** (its links and subdirectories; the memory files stay open), so no
    /// later load through it can succeed. Idempotent.
    pub fn remove_dir(&mut self) -> Result<(), FfiErr> {
        match self.dir.take() {
            Some(d) => std::fs::remove_dir_all(d).map_err(FfiErr::Io),
            None => Ok(()),
        }
    }
}

impl Drop for PinnedTree {
    fn drop(&mut self) {
        // `Drop` has no error channel; a directory left behind holds only links to closed memory
        // files.
        self.remove_dir().ok();
        // The memory files close with the tree: their (device, inode) no longer names a pinned
        // file.
        if let Ok(mut sealed) = SEALED.lock() {
            for f in &self.files {
                if let Ok(id) = file_id(&f._file) {
                    if let Some(i) = sealed.iter().position(|s| *s == id) {
                        sealed.swap_remove(i);
                    }
                }
            }
        }
    }
}
