//! **A vendor shared library loaded only from pinned bytes**: [`PinnedLibrary::open`] is a one-file
//! [`PinnedTree`]: the bytes that [`PinnedBytes::check`] matched are written to a sealed anonymous
//! memory file and the library is opened from that file itself (`/proc/self/fd/N`,
//! [`PinnedTree::open_library_fd`]), never through the tree's directory, which is deleted right
//! after the load. So the image the loader maps is exactly the checked bytes, and no file or link
//! can change between the check and the load (assumption `code-pin`). cuBLASLt and the tuner
//! plugins are opened so; hipBLASLt, which reads files beside its own, is opened from a
//! [`PinnedTree`] of all of them. The library's own `DT_NEEDED` objects resolve by soname: against
//! a pinned closure already loaded under those sonames when the caller opened one first (RCCL
//! against the ROCm closure, `PinnedClosure`), else from the loader's search path. Code that the
//! library loads or compiles itself is the library's (both named in assumption `code-pin`).

use crate::pinned_tree::PF_X;
use crate::{FfiErr, LoadedLibrary, LoaderEnv, PinnedBytes, PinnedTree};
use std::ffi::c_void;

/// The library's file name in its one-file tree.
const NAME: &str = "libcoral-pinned.so";

/// **A loaded pinned library**: exactly the bytes whose SHA-256 matched, loaded from its sealed
/// memory file by its own `/proc/self/fd/N` name (unique among loaded libraries while the file is
/// open, so the loader never returns an already loaded library of the same name), and that digest.
pub struct PinnedLibrary {
    // Field order is drop order: the library is closed before its tree (and memory file).
    lib: LoadedLibrary,
    _tree: PinnedTree,
    digest: [u8; 32],
}

impl PinnedLibrary {
    /// **Load the library from checked bytes**: a one-file [`PinnedTree`] (refused while a loader
    /// variable is set), the library opened from its memory file, the directory deleted (the memory
    /// file stays open with the tree).
    pub fn open(code: &PinnedBytes<'_>) -> Result<Self, FfiErr> {
        PinnedLibrary::open_with_env(code, &LoaderEnv::of_process())
    }

    /// [`PinnedLibrary::open`] judged against the loader variables `env` (rule
    /// `loader-env-callsite`: this crate and tests only).
    pub fn open_with_env(code: &PinnedBytes<'_>, env: &LoaderEnv) -> Result<Self, FfiErr> {
        let mut tree = PinnedTree::build_with_env(&[(NAME, code)], env)?;
        let (lib, digest) = tree.open_library_fd(NAME)?;
        tree.remove_dir()?;
        Ok(PinnedLibrary {
            lib,
            _tree: tree,
            digest,
        })
    }

    /// **The symbol check**: `addr` (a symbol [`PinnedLibrary::get`] resolved) lies inside a
    /// loadable segment of this library's own object, so it is the pinned code and not a same-named
    /// symbol of another loaded object.
    pub fn check_symbol(&self, addr: usize) -> Result<(), FfiErr> {
        self._tree.check_symbol_in_fd(NAME, addr)
    }

    /// The SHA-256 of the loaded bytes.
    pub fn digest(&self) -> [u8; 32] {
        self.digest
    }

    /// **Resolve symbol `name`** as `F`, refused unless it is this library's own code
    /// ([`PinnedLibrary::check_symbol`]): `dlsym` also searches the library's dependencies and the
    /// global scope, so a same-named symbol of another object would otherwise satisfy the lookup.
    ///
    /// # Safety
    /// `F` must be the C type of the library's symbol `name`.
    pub unsafe fn get<F: Copy>(&self, name: &str) -> Result<F, FfiErr> {
        // SAFETY: the caller's contract.
        let f = unsafe { self.lib.get(name)? };
        inside_or_refuse(f, |a| self.check_symbol(a))
    }
}

impl PinnedLibrary {
    /// **The path of the library's sealed memory file** (`/proc/self/fd/N`): a vendor library given
    /// it as a plugin path opens exactly the loaded object (its `dlopen` of the same name returns
    /// it).
    pub fn sealed_path(&self) -> Result<String, FfiErr> {
        self._tree.fd_path_of(NAME)
    }

    /// **The address of the library's own function `name`**, checked before anything converts or
    /// calls it: the address `dlsym` returns lies in a loadable segment of this library's own
    /// object (a dependency's symbol is refused) that is executable (`PF_X`), and `function_entry`
    /// shows it is the start of a function symbol (a data object of that name, or an interior
    /// address, is refused). Safe: it returns an address and calls nothing; a caller that calls it
    /// states the function's C type as its own premise.
    pub fn function_address(&self, name: &str) -> Result<*mut c_void, FfiErr> {
        let addr = self.lib.address(name)?;
        let (segment, base) = self._tree.segment_in_fd(NAME, addr as usize)?;
        function_entry(addr as usize, name, base)?;
        if segment.flags & PF_X == 0 {
            let reason = "the address lies in a loaded segment of the library that is not executable (no PF_X)";
            return Err(FfiErr::NotAFunction {
                symbol: name.into(),
                reason: reason.into(),
            });
        }
        Ok(addr)
    }
}

/// **`code` checked against the pin `sha256`** ([`PinnedBytes::check`]), refused naming the pin and
/// what the bytes hash to: the one pin check a pinned plugin's open makes (`PinnedTuner::open`).
pub fn pinned<'a>(code: &'a [u8], sha256: &[u8; 32]) -> Result<PinnedBytes<'a>, FfiErr> {
    PinnedBytes::check(code, sha256).map_err(|got| FfiErr::PinMismatch {
        expected: *sha256,
        got,
    })
}

/// **The function check before a typed call**: the object the loader finds at `addr` (which `dlsym`
/// resolved for `name`) is the expected one (its load base `dli_fbase` is `base`, so a same-named
/// symbol of another object is refused even without the caller's segment check), and the dynamic
/// symbol there starts exactly at `addr` and has ELF type `STT_FUNC` (`dladdr1` with
/// `RTLD_DL_SYMENT`, the loader's own symbol table entry; an alias of the same function may be the
/// one named), so a data object or an address inside another symbol is refused before anything
/// calls it. It judges the returned address only: for an indirect function glibc runs its resolver
/// inside `dlsym` and returns the target, which this check then judges.
#[cfg(all(target_os = "linux", target_env = "gnu"))]
pub(crate) fn function_entry(addr: usize, name: &str, base: usize) -> Result<(), FfiErr> {
    use crate::dl::{dladdr1, DlInfo, Elf64Sym, RTLD_DL_SYMENT, STT_FUNC};
    let refuse = |reason: String| {
        Err(FfiErr::NotAFunction {
            symbol: name.into(),
            reason,
        })
    };
    let mut info = DlInfo {
        fname: std::ptr::null(),
        fbase: std::ptr::null_mut(),
        sname: std::ptr::null(),
        saddr: std::ptr::null_mut(),
    };
    let mut sym: *const Elf64Sym = std::ptr::null();
    // SAFETY: `info` and `sym` are live out-parameters of the types `dladdr1` writes for `RTLD_DL_SYMENT`; `addr` is
    // only looked up, never dereferenced.
    let found = unsafe {
        dladdr1(
            addr as *const c_void,
            &mut info,
            (&mut sym as *mut *const Elf64Sym).cast(),
            RTLD_DL_SYMENT,
        )
    };
    if found == 0 {
        return refuse("no loaded object at the address".into());
    }
    if info.fbase as usize != base {
        return refuse(format!(
            "the address lies in the object at base {:#x}, not the expected {base:#x}",
            info.fbase as usize
        ));
    }
    if sym.is_null() || info.sname.is_null() {
        return refuse("no dynamic symbol at the address".into());
    }
    // SAFETY: non-null, set by `dladdr1` to the loaded object's symbol table entry and its NUL-terminated name, both
    // live while the object stays loaded (the caller holds it).
    let (entry, sname) = unsafe { (*sym, std::ffi::CStr::from_ptr(info.sname)) };
    if info.saddr as usize != addr {
        return refuse(format!(
            "the address is inside symbol {sname:?}, not at its start"
        ));
    }
    match entry.st_info & 0xf {
        STT_FUNC => Ok(()),
        t => refuse(format!("ELF symbol type {t}, not STT_FUNC ({STT_FUNC})")),
    }
}

/// **The function check before a typed call**: refused on targets without `dladdr1`.
#[cfg(not(all(target_os = "linux", target_env = "gnu")))]
pub(crate) fn function_entry(_addr: usize, name: &str, _base: usize) -> Result<(), FfiErr> {
    Err(FfiErr::NotAFunction {
        symbol: name.into(),
        reason: "no dladdr1 on this target".into(),
    })
}

impl PinnedTree {
    /// **Resolve symbol `name` of the tree library `lib` loaded from `rel`**
    /// ([`PinnedTree::open_library`]) as `F`, refused unless it lies in that object's loaded
    /// segments ([`PinnedTree::check_symbol_in`]).
    ///
    /// # Safety
    /// `F` must be the C type of the library's symbol `name`.
    pub unsafe fn get_in<F: Copy>(
        &self,
        lib: &LoadedLibrary,
        rel: &str,
        name: &str,
    ) -> Result<F, FfiErr> {
        // SAFETY: the caller's contract.
        let f = unsafe { lib.get(name)? };
        inside_or_refuse(f, |a| self.check_symbol_in(rel, a))
    }
}

/// **The one symbol check of every pinned lookup**: the resolved fn pointer `f` is returned only
/// when `inside` accepts its address (the pinned object's loaded segments), else `inside`'s
/// refusal.
pub(crate) fn inside_or_refuse<F: Copy>(
    f: F,
    inside: impl FnOnce(usize) -> Result<(), FfiErr>,
) -> Result<F, FfiErr> {
    assert_eq!(
        std::mem::size_of::<F>(),
        std::mem::size_of::<*mut c_void>(),
        "F must be a fn pointer"
    );
    // SAFETY: `F` is pointer-sized (asserted above), a fn pointer by the lookup's contract; read as its address.
    let addr = unsafe { std::mem::transmute_copy::<F, *mut c_void>(&f) } as usize;
    inside(addr)?;
    Ok(f)
}
