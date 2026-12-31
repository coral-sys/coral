//! **The NVIDIA driver's libraries, opened only when their bytes are a build on the caller's list**
//! ([`DriverBuild`]). They come with the machine's driver, so no package can pin them, and many
//! builds share one API version. The opening therefore finds `libcuda.so.1` itself, reads it and
//! the driver's other files beside it, and compares their SHA-256 and the running driver's version
//! with the list. Only then does it load the files that it read, each by its open descriptor and
//! not by its path again. So a driver that is not on the list runs none of its code.
//!
//! After the load each mapped file must be the one that was read. `libcuda` asks the loader for the
//! others by name; the loader finds the ones already loaded and searches no folder (assumption
//! `std/drivers/cuda`, cuda-closure).
use std::io::Read;
use std::os::fd::AsRawFd;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};

use coral_driver_ffi::{
    id_in_maps, load_plan, loaded_ids, names_of, outside, FfiErr, FileId, LoadedLibrary,
    PinnedBytes, PINNED_FD_DIR,
};

/// **One build of the NVIDIA driver that may be opened.**
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DriverBuild {
    /// Its version, as `/proc/driver/nvidia/version` says it (`580.196.07`).
    pub version: &'static str,
    /// The SHA-256 of its `libcuda.so.1`.
    pub sha256: [u8; 32],
    /// The driver's other files that `libcuda` loads when a GPU opens: for each, the name that
    /// `libcuda` asks for and its SHA-256.
    pub others: &'static [(&'static str, [u8; 32])],
    /// The driver's files that NCCL loads when it makes a communicator, in the same form. They are
    /// read and loaded when NCCL opens and not before, so a process without NCCL does not need
    /// them.
    pub for_nccl: &'static [(&'static str, [u8; 32])],
}

/// The driver library's name.
pub(crate) const LIBCUDA: &str = super::DEFAULT_CUDA_LIB;

/// Where the running kernel module reports its version.
const VERSION: &str = "/proc/driver/nvidia/version";

/// **The folders searched for the driver**, before the paths of the loader's cache: Debian's, Red
/// Hat's, and the one where a container's host puts it. A folder adds no trust: what is found there
/// must be on the list of builds.
pub const DRIVER_FOLDERS: [&str; 4] = [
    "/usr/lib/x86_64-linux-gnu",
    "/usr/lib64",
    "/usr/lib",
    "/usr/local/nvidia/lib64",
];

/// The dynamic loader's cache, which lists the paths of the libraries it knows.
const LOADER_CACHE: &str = "/etc/ld.so.cache";

/// **Paths that must not exist when the driver opens.** A file trace showed the driver looking for
/// each of them (none was there): the control server of NVIDIA's MPS, which would take the GPU
/// over; a shared file whose name says that it brings a library in; and the driver's settings for
/// single programs. An empty folder at such a path is allowed.
pub const NOT_THERE: [&str; 4] = [
    "/tmp/nvidia-mps/control",
    "/dev/shm/cuda_injection_path_shm",
    "/etc/nvidia/nvidia-application-profiles-rc",
    "/etc/nvidia/nvidia-application-profiles-rc.d",
];
/// The same, for paths in the user's home.
pub const NOT_IN_HOME: [&str; 3] = [
    ".nv/nvidia-application-profile-globals-rc",
    ".nv/nvidia-application-profiles-rc",
    ".nv/nvidia-application-profiles-rc.d",
];

pub(crate) fn refused(why: String) -> FfiErr {
    FfiErr::ClosureOutside(why)
}

pub(crate) fn hex(d: &[u8; 32]) -> String {
    d.iter().map(|b| format!("{b:02x}")).collect()
}

/// **Refuse this machine while one of [`NOT_THERE`] or [`NOT_IN_HOME`] exists**, naming its path.
/// `root` is put before each path of the system (empty except in tests). A path that exists and
/// cannot be read is refused too.
pub(crate) fn refuse_present(root: &str) -> Result<(), FfiErr> {
    let home = std::env::var_os("HOME")
        .filter(|h| !h.is_empty())
        .map(PathBuf::from);
    let system = NOT_THERE
        .iter()
        .map(|p| PathBuf::from(format!("{root}{p}")));
    let own = home
        .iter()
        .flat_map(|h| NOT_IN_HOME.iter().map(move |p| h.join(p)));
    let there = |p: &PathBuf| match std::fs::symlink_metadata(p) {
        Err(e) => !matches!(
            e.kind(),
            std::io::ErrorKind::NotFound | std::io::ErrorKind::NotADirectory
        ),
        Ok(m) if m.is_dir() => !std::fs::read_dir(p).is_ok_and(|mut d| d.next().is_none()),
        Ok(_) => true,
    };
    system.chain(own).find(there).map_or(Ok(()), |p| {
        Err(refused(format!(
            "the NVIDIA driver would read {}, which may change how it works: take it away first",
            p.display()
        )))
    })
}

/// **The version in the text of [`VERSION`]**: the first word of its line `NVRM version:` that is
/// two or more numbers with dots between them.
pub(crate) fn version_in(text: &str) -> Option<&str> {
    let number = |p: &str| !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit());
    let line = text.lines().find_map(|l| l.strip_prefix("NVRM version:"))?;
    line.split_whitespace()
        .find(|w| w.contains('.') && w.split('.').all(number))
}

/// What `stat` says of a file: its device and inode, when it last changed, and its size.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Stat {
    id: FileId,
    changed: (i64, i64),
    size: u64,
}

impl Stat {
    fn of(m: &std::fs::Metadata) -> Stat {
        Stat {
            id: (m.dev(), m.ino()),
            changed: (m.ctime(), m.ctime_nsec()),
            size: m.size(),
        }
    }
}

/// A file as it was read, held open: its path, what `stat` said of it before it was read, and the
/// device and inode that `/proc/self/maps` gives for a mapping of it.
#[derive(Debug)]
pub(crate) struct Seen {
    pub(crate) path: String,
    file: std::fs::File,
    stat: Stat,
    mapped: FileId,
}

impl Seen {
    /// The file at `path` and its bytes, with what `stat` said before they were read. This is the
    /// only time the path is looked up.
    pub(crate) fn read(path: &str) -> Result<(Seen, Vec<u8>), FfiErr> {
        let mut file = std::fs::File::open(path).map_err(FfiErr::Io)?;
        let stat = Stat::of(&file.metadata().map_err(FfiErr::Io)?);
        let mapped = id_in_maps(&file).map_err(FfiErr::Io)?;
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes).map_err(FfiErr::Io)?;
        Ok((
            Seen {
                path: path.into(),
                file,
                stat,
                mapped,
            },
            bytes,
        ))
    }

    /// **Loads the file that was read, by its open descriptor** (`/proc/self/fd/N`), so whatever
    /// the path names by then is never opened. A library's code runs while it loads. So right
    /// before the load the open file is checked for a change since it was read, and if it changed
    /// none of its code runs. After the load the loaded object has to map this file (device and
    /// inode, both times from `/proc/self/maps`, since `stat` may name another device: common-ffi's
    /// `id_in_maps`), and the file must still be unchanged. A file overwritten between the first
    /// check and the load is caught by its change time, but only after its code ran.
    ///
    /// The loader knows a library by the name it was loaded by, so `self` has to outlive the
    /// library: once a descriptor is closed, its number can name another file. When a load fails
    /// half way the files close, but a library that stays loaded all the same keeps its name. If a
    /// later attempt gets the same number, the loader hands it that library, and the attempt is
    /// refused because the library maps another file.
    pub(crate) fn load(&self) -> Result<LoadedLibrary, FfiErr> {
        let before = self.now()?;
        if before != self.stat {
            return Err(self.replaced(&[], before));
        }
        let name = self.name();
        let lib = LoadedLibrary::open(&name)?;
        self.check_loaded(&name)?;
        Ok(lib)
    }

    /// The name that the file is loaded by.
    pub(crate) fn name(&self) -> String {
        format!("{PINNED_FD_DIR}/{}", self.file.as_raw_fd())
    }

    /// Refuses unless every object loaded as `name` maps this file, some loaded object maps it (one
    /// under another name if the file was loaded before), and the file has not changed since it was
    /// read.
    pub(crate) fn check_loaded(&self, name: &str) -> Result<(), FfiErr> {
        let now = self.now()?;
        let loaded = loaded_ids();
        let maps: Vec<Option<FileId>> = loaded
            .iter()
            .filter(|(p, _)| p == name)
            .map(|(_, id)| *id)
            .collect();
        let same = maps.iter().all(|id| *id == Some(self.mapped))
            && loaded.iter().any(|(_, id)| *id == Some(self.mapped));
        if !same || now != self.stat {
            return Err(self.replaced(&maps, now));
        }
        Ok(())
    }

    /// What `stat` says of the open file at this moment.
    fn now(&self) -> Result<Stat, FfiErr> {
        Ok(Stat::of(&self.file.metadata().map_err(FfiErr::Io)?))
    }

    /// The refusal, with the files that the loaded objects of this name map (none before the load).
    fn replaced(&self, maps: &[Option<FileId>], now: Stat) -> FfiErr {
        refused(format!(
            "{} was replaced or changed after its SHA-256 was taken: (device, inode) {:?} was read, {maps:?} is mapped; {:?} then, {now:?} now",
            self.path, self.mapped, self.stat
        ))
    }
}

/// The SHA-256 of `bytes`.
pub(crate) fn digest(bytes: &[u8]) -> [u8; 32] {
    PinnedBytes::check(bytes, &[0; 32]).map_or_else(|got| got, |b| b.digest())
}

/// **A driver that is on the list, read and not yet loaded.**
pub(crate) struct Found {
    build: DriverBuild,
    read: Files,
}

/// Files of the driver whose SHA-256 matched, not yet loaded, in the order to load them.
struct Files {
    files: Vec<Seen>,
    /// The libraries of the system's C runtime that they need.
    system: Vec<&'static str>,
}

/// The driver's files, loaded. They stay open, because the loader knows each by its descriptor
/// ([`Seen::load`]).
pub(crate) struct Loaded {
    _system: Vec<LoadedLibrary>,
    libs: Vec<LoadedLibrary>,
    files: Vec<Seen>,
}

impl Loaded {
    /// The device and inode of each file, as `/proc/self/maps` gives them.
    pub(crate) fn ids(&self) -> Vec<FileId> {
        self.files.iter().map(|f| f.mapped).collect()
    }
}

/// The driver, loaded.
pub(crate) struct Driver {
    pub(crate) build: DriverBuild,
    pub(crate) libcuda: LoadedLibrary,
    /// The folder it was found in.
    folder: String,
    _held: Loaded,
}

impl Driver {
    /// **Reads and loads the build's files for NCCL** ([`DriverBuild::for_nccl`]) from the folder
    /// of the open driver, by the rules that hold for its other files.
    pub(crate) fn load_for_nccl(&self) -> Result<Loaded, FfiErr> {
        Files::read(&self.build, &self.folder, self.build.for_nccl, None)?.load()
    }
}

/// The version of the running driver, as its kernel module says it.
pub(crate) fn running_version(root: &str) -> Result<String, FfiErr> {
    let text = std::fs::read_to_string(format!("{root}{VERSION}"))
        .map_err(|e| refused(format!("no NVIDIA driver runs here: {VERSION}: {e}")))?;
    let version =
        version_in(&text).ok_or_else(|| refused(format!("{VERSION} says no version: {text:?}")))?;
    Ok(version.into())
}

/// **Where a `libcuda.so.1` lies on this machine**, with the device and inode of each: in
/// [`DRIVER_FOLDERS`], then at the paths of the loader's cache. A path is looked up only when it is
/// its turn.
pub(crate) fn candidates(root: &str) -> impl Iterator<Item = (String, FileId)> {
    // The cache is split at its zero bytes. A string that is only a name, or that names another
    // library, is skipped.
    let cache = std::fs::read(format!("{root}{LOADER_CACHE}")).unwrap_or_default();
    let listed: Vec<String> = cache
        .split(|b| *b == 0)
        .filter_map(|s| std::str::from_utf8(s).ok())
        .filter(|s| s.starts_with('/') && s.ends_with(&format!("/{LIBCUDA}")))
        .map(String::from)
        .collect();
    let folders = DRIVER_FOLDERS.map(|d| format!("{root}{d}/{LIBCUDA}"));
    folders.into_iter().chain(listed).filter_map(|path| {
        let m = std::fs::metadata(&path).ok()?;
        Some((path, (m.dev(), m.ino())))
    })
}

/// The refusal of a machine on which no `libcuda.so.1` was found.
pub(crate) fn not_found(version: &str) -> FfiErr {
    refused(format!("{LIBCUDA} of driver {version} is in none of {DRIVER_FOLDERS:?} and not in the loader's list {LOADER_CACHE}"))
}

/// **Finds this machine's driver among `builds` and loads nothing**: a `libcuda.so.1` in
/// [`DRIVER_FOLDERS`] or at a path of the loader's cache whose SHA-256 is that of a build with the
/// running driver's version, and beside it each other file of that build at its SHA-256. Refused
/// otherwise; the error names the version, the file and the SHA-256.
pub(crate) fn find(builds: &[DriverBuild], root: &str) -> Result<Found, FfiErr> {
    let version = running_version(root)?;
    let mut met: Vec<(FileId, String)> = Vec::new();
    for (path, id) in candidates(root) {
        if met.iter().any(|(m, _)| *m == id) {
            continue;
        }
        let (seen, bytes) = Seen::read(&path)?;
        let got = digest(&bytes);
        if let Some(b) = builds
            .iter()
            .find(|b| b.version == version && b.sha256 == got)
        {
            return with_others(b, seen, &bytes);
        }
        met.push((seen.stat.id, format!("{path} with SHA-256 {}", hex(&got))));
    }
    let met: Vec<String> = met.into_iter().map(|(_, m)| m).collect();
    Err(if met.is_empty() {
        not_found(&version)
    } else {
        refused(format!(
            "the list of driver builds has no line for driver {version} and {}",
            met.join(", nor for ")
        ))
    })
}

/// `build` with its other files, which must lie beside `libcuda`, whose bytes are `code`.
pub(crate) fn with_others(
    build: &DriverBuild,
    libcuda: Seen,
    code: &[u8],
) -> Result<Found, FfiErr> {
    let folder = folder_of(&libcuda.path);
    Ok(Found {
        build: *build,
        read: Files::read(build, &folder, build.others, Some((libcuda, code)))?,
    })
}

/// The folder that the file at `path` lies in, with its last `/`.
pub(crate) fn folder_of(path: &str) -> String {
    Path::new(path)
        .with_file_name("")
        .to_string_lossy()
        .into_owned()
}

impl Files {
    /// **Reads the files `list` of `build` in `folder`, and `libcuda` with its bytes if it is
    /// given, and loads nothing.** Each file of `list` must have its SHA-256. Whatever a file needs
    /// must be another of them or part of the system's C runtime, and each file's own name must be
    /// the one it is asked for by (common-ffi's `load_plan`).
    fn read(
        build: &DriverBuild,
        folder: &str,
        list: &[(&'static str, [u8; 32])],
        libcuda: Option<(Seen, &[u8])>,
    ) -> Result<Files, FfiErr> {
        let (mut asked, mut names, mut files) = (Vec::new(), Vec::new(), Vec::new());
        if let Some((seen, code)) = libcuda {
            asked.push(LIBCUDA);
            names.push(names_of(LIBCUDA, code).map_err(refused)?);
            files.push(seen);
        }
        for (name, want) in list {
            let path = format!("{folder}{name}");
            let (seen, bytes) = Seen::read(&path)
                .map_err(|e| refused(format!("driver {}: {path}: {e}", build.version)))?;
            let got = digest(&bytes);
            if got != *want {
                let (got, want) = (hex(&got), hex(want));
                return Err(refused(format!(
                    "driver {}: the list has SHA-256 {want}, not {got}, for {path}",
                    build.version
                )));
            }
            asked.push(*name);
            names.push(names_of(name, &bytes).map_err(refused)?);
            files.push(seen);
        }
        let plan = load_plan(&asked, &names).map_err(refused)?;
        let mut files: Vec<Option<Seen>> = files.into_iter().map(Some).collect();
        let files = plan
            .order
            .into_iter()
            .filter_map(|i| files.get_mut(i)?.take())
            .collect();
        Ok(Files {
            files,
            system: plan.system,
        })
    }

    /// **Loads them**: first what they need of the system's C runtime, by name, then each file as
    /// it was read ([`Seen::load`]). Refused if any other object was loaded with them.
    fn load(self) -> Result<Loaded, FfiErr> {
        let system = self
            .system
            .iter()
            .map(|n| LoadedLibrary::open(n))
            .collect::<Result<Vec<_>, _>>()?;
        let before = loaded_ids();
        let libs = self
            .files
            .iter()
            .map(Seen::load)
            .collect::<Result<Vec<_>, _>>()?;
        let loaded = Loaded {
            _system: system,
            libs,
            files: self.files,
        };
        if let Some(p) = outside(&before, &[], &loaded_ids(), &loaded.ids()) {
            return Err(refused(format!(
                "{p} was loaded with the NVIDIA driver and is no file of its build"
            )));
        }
        Ok(loaded)
    }
}

impl Found {
    /// **Loads the driver** ([`Files::load`]).
    pub(crate) fn load(self) -> Result<Driver, FfiErr> {
        let own = format!("/{LIBCUDA}");
        let at = self.read.files.iter().position(|f| f.path.ends_with(&own));
        let at = at.ok_or_else(|| refused(format!("the driver's files have no {LIBCUDA}")))?;
        let folder = folder_of(&self.read.files[at].path);
        let held = self.read.load()?;
        Ok(Driver {
            build: self.build,
            libcuda: held.libs[at].clone(),
            folder,
            _held: held,
        })
    }
}
