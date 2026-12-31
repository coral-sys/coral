//! **hipBLASLt** (`libhipblaslt.so`), as the common handle asks for it
//! ([`coral_driver_ffi::blaslt`]): how the library is opened, how it is asked whether it supports
//! an algorithm, and what it does not take.
//!
//! [`HipblasLt::require_pinned`] opens the library only from a [`PinnedTree`]: its shared objects,
//! kernel objects and tables, each checked against its pin and sealed. There is no open by soname
//! or path. The tree's directory stays as long as a handle on the library lives, because hipBLASLt
//! reads its kernel objects from it lazily, at the first use of each solution.

use std::ffi::{c_int, c_void};

use coral_driver_ffi::blaslt::{LtEntries, LtLibrary, LtQuestion};
use coral_driver_ffi::checks::elf::loadable_here;
use coral_driver_ffi::checks::lt::{same_algo, three_words};
use coral_driver_ffi::{LibShape, LoadedLibrary, PinnedBytes, PinnedTree, VendorError};

use crate::FfiErr;

type P = *mut c_void;
type C = *const c_void;
/// `hipblaslt_ext::matmulIsAlgoSupported(handle, desc, alpha, A, B, beta, C, D, algo, workspace)`
/// (`hipblaslt-ext.hpp`), where `algo` is a `hipblasLtMatmulAlgo_t&` and `workspace` a `size_t&`.
/// It is a free function of plain pointers and two references (pointers in the Itanium C++ ABI)
/// that returns `hipblasStatus_t` (an `int`-sized enum). It writes the workspace, in bytes, that
/// the algorithm needs on these layouts. hipBLASLt 1.x exports no C `hipblasLtMatmulAlgoCheck`.
///
/// Bound with the `C-unwind` ABI: the function's own catch-all handler turns an exception into a
/// status, and an exception escaping that handler unwinds into Rust with defined behavior (the
/// process ends; no check passes).
type AlgoCheck =
    unsafe extern "C-unwind" fn(P, P, C, P, P, C, P, P, *mut c_void, *mut usize) -> c_int;

/// The exported (Itanium-mangled) name of `hipblaslt_ext::matmulIsAlgoSupported` with the signature
/// above, as the pinned hipBLASLt (ROCm 10.2.0, hipBLASLt 1.5) exports it.
const ALGO_CHECK_SYMBOL: &str = "_ZN13hipblaslt_ext21matmulIsAlgoSupportedEPvP27hipblasLtMatmulDescOpaque_tPKvP29hipblasLtMatrixLayoutOpaque_tS6_S4_S6_S6_R22_hipblasLtMatmulAlgo_tRm";

/// The hipBLASLt library path override, refused by name: hipBLASLt comes only from a pinned tree or
/// the closure.
pub const HIPBLASLT_LIB_ENV: &str = "CORAL_HIPBLASLT_LIB";

/// **hipBLASLt, opened from a pinned tree**: its entry points and the tree.
pub struct HipblasLt {
    entries: LtEntries,
    algo_check: AlgoCheck,
    /// The digest of the whole tree: every shared object, kernel object and table
    /// ([`PinnedTree::tree_digest`]), the SHA-256 of the kernel package's `library-files` text.
    digest: [u8; 32],
    // The tree's directory and sealed files go first, then the library is closed.
    _tree: PinnedTree,
    _lib: LoadedLibrary,
}

/// Each file `(path, bytes, pin)` of `files`, its bytes checked against its SHA-256 pin.
fn checked<'a>(
    files: &[(&'a str, &'a [u8], [u8; 32])],
) -> Result<Vec<(&'a str, PinnedBytes<'a>)>, FfiErr> {
    let check = |&(rel, code, expected): &(&'a str, &'a [u8], [u8; 32])| {
        PinnedBytes::check(code, &expected)
            .map(|c| (rel, c))
            .map_err(|got| FfiErr::PinMismatch { expected, got })
    };
    files.iter().map(check).collect()
}

impl HipblasLt {
    /// **Opens hipBLASLt only from pinned bytes**: checks every file of the tree, given as
    /// `(path, bytes, pin)`, against its SHA-256 pin, then calls [`HipblasLt::open_pinned`]. `so`
    /// is the path of the shared object in the tree.
    pub fn require_pinned(files: &[(&str, &[u8], [u8; 32])], so: &str) -> Result<Self, FfiErr> {
        let checked = checked(files)?;
        let refs: Vec<(&str, &PinnedBytes<'_>)> =
            checked.iter().map(|(rel, c)| (*rel, c)).collect();
        Self::open_pinned(&refs, so)
    }

    /// **Opens hipBLASLt from checked bytes**.
    /// `files` (each a path and its checked bytes) are sealed in a private [`PinnedTree`]. The
    /// shared object at `so`, a file of the tree, is loaded from its path in the tree's private
    /// directory, so the library reads its kernel objects from the tree's sealed files.
    ///
    /// No soname and no search path is used. Refused while any variable is set that the library
    /// reads to find or choose its code ([`crate::closure::name_refused`]).
    pub fn open_pinned(files: &[(&str, &PinnedBytes<'_>)], so: &str) -> Result<Self, FfiErr> {
        // Once the process's pinned ROCm closure is open, the library binds the closure's runtime
        // and shared libraries. A tree library that the closure also holds must have the same bytes
        // (else there would be two pinned copies of one library). It loads from the closure,
        // because the loader matches its soname there first, so the closure's process check covers
        // it, not the check of the tree's copies below.
        let closure = crate::RocmClosure::current()?;
        if closure.is_some() {
            crate::closure::check_env()?;
            crate::closure::refuse_closure_override(HIPBLASLT_LIB_ENV)?;
        } else {
            // With no closure, the library loads the tree's own runtime, so it needs the same
            // environment as a closure's.
            crate::closure::prepare_env()?;
        }
        let mut from_closure: Vec<&str> = Vec::new();
        if let Some(c) = &closure {
            for (rel, b) in files.iter().filter(|(_, b)| loadable_here(b.bytes())) {
                let name = rel.rsplit('/').next().unwrap_or(rel);
                if c.covers(name) {
                    if c.digest_of(name) != Some(b.digest()) {
                        return Err(FfiErr::ClosureOutside(format!(
                            "{rel}: the hipBLASLt tree pins other bytes than the ROCm closure's {name}"
                        )));
                    }
                    from_closure.push(name);
                }
            }
        }
        let tree = PinnedTree::build(files)?;
        // The directory holds exactly the pinned files, each its own sealed link, before the
        // library reads any of them.
        tree.check_dir()?;
        let (lib, _) = tree.open_library(so)?;
        // The handle's digest names the whole tree: every shared object, kernel object and table.
        let digest = tree.tree_digest();
        // Every shared object that the library loaded through its `$ORIGIN` run path must be the
        // tree's pinned copy. Which files those are is read from the ELF header of each file on the
        // pinned list, whatever its name. Each is named by its exact path in the tree.
        let names: Vec<&str> = std::iter::once(so)
            .chain(
                files
                    .iter()
                    .filter(|(rel, b)| *rel != so && loadable_here(b.bytes()))
                    .map(|(rel, _)| *rel),
            )
            .filter(|rel| !from_closure.contains(&rel.rsplit('/').next().unwrap_or(rel)))
            .collect();
        tree.check_loaded(&names)?;
        tree.check_dir()?;
        if let Some(c) = &closure {
            let dir = tree
                .dir()
                .ok_or_else(|| FfiErr::InvalidLibraryName("the pinned tree's directory".into()))?;
            let files = tree
                .file_ids()?
                .into_iter()
                .filter(|(rel, _)| names.contains(&rel.as_str()));
            c.know(files.map(|(rel, id)| (dir.join(rel).to_string_lossy().into_owned(), id)))?;
            c.check_later_loads()?;
        }
        // Every entry point must be the pinned object's own code, not a same-named symbol of
        // another loaded object ([`PinnedTree::get_in`]). This matters most for the C++ algorithm
        // check, whose hand-written signature holds for the pinned build only.
        // SAFETY: each field's type is the C signature of the symbol named beside it (hipblaslt.h).
        unsafe {
            Ok(HipblasLt {
                entries: LtEntries {
                    create: tree.get_in(&lib, so, "hipblasLtCreate")?,
                    destroy: tree.get_in(&lib, so, "hipblasLtDestroy")?,
                    matmul: tree.get_in(&lib, so, "hipblasLtMatmul")?,
                    desc_create: tree.get_in(&lib, so, "hipblasLtMatmulDescCreate")?,
                    desc_set: tree.get_in(&lib, so, "hipblasLtMatmulDescSetAttribute")?,
                    desc_destroy: tree.get_in(&lib, so, "hipblasLtMatmulDescDestroy")?,
                    layout_create: tree.get_in(&lib, so, "hipblasLtMatrixLayoutCreate")?,
                    layout_destroy: tree.get_in(&lib, so, "hipblasLtMatrixLayoutDestroy")?,
                },
                algo_check: tree.get_in(&lib, so, ALGO_CHECK_SYMBOL)?,
                digest,
                _tree: tree,
                _lib: lib,
            })
        }
    }

    /// **The workspace that an algorithm check reports**, failing closed. `call` gets the output
    /// word set to `usize::MAX`, so a library that returns success without writing it reports more
    /// than any bound, and the caller's bound check refuses the pick. Any status other than success
    /// refuses it; there is no fallback to the algorithm.
    pub fn workspace_need(call: impl FnOnce(*mut usize) -> c_int) -> Result<u64, VendorError> {
        let mut need = usize::MAX;
        VendorError::check(call(&mut need))?;
        Ok(need as u64)
    }
}

// SAFETY: `open_pinned` resolves each entry point by its name from the library that `_lib` holds. ROCm documents that a handle may be used from any host thread.
unsafe impl LtLibrary for HipblasLt {
    const NAME: &'static str = "hipBLASLt";
    /// `HIPBLASLT_MATMUL_DESC_TRANSA`, `HIPBLASLT_MATMUL_DESC_TRANSB`.
    const TRANSPOSES: [c_int; 2] = [0, 1];

    fn entries(&self) -> &LtEntries {
        &self.entries
    }
    fn digest(&self) -> [u8; 32] {
        self.digest
    }

    /// No batch: a layout is not told of one, so a batch would run one product and say nothing. And
    /// only an algorithm of its own, a `hipblasLtMatmulAlgo_t` in the first three words
    /// ([`three_words`]).
    fn takes(&self, (_, _, batch): &LibShape, algo: &[u64; 8]) -> Result<(), VendorError> {
        if batch.count != 1 {
            return Err(VendorError::NOT_SUPPORTED);
        }
        if three_words(algo) {
            Ok(())
        } else {
            Err(VendorError::INVALID_VALUE)
        }
    }

    unsafe fn batch(&self, _: P, _: u64, _: u64) -> Result<(), VendorError> {
        Err(VendorError::NOT_SUPPORTED)
    }

    /// `hipblaslt_ext::matmulIsAlgoSupported`, with the scalars of the call: a product that adds to
    /// what stands in C (beta 1) is another one to the library. It takes the algorithm by reference
    /// and may write it, so it gets a copy, and an answer that changed the copy is refused: it is
    /// about other bytes than the pick's. The workspace fails closed
    /// ([`HipblasLt::workspace_need`]).
    unsafe fn asks(&self, q: &LtQuestion<'_>) -> Result<u64, VendorError> {
        let [a, b, c, d] = q.layouts;
        let (alpha, beta) = q.scalars;
        let mut copy = *q.algo;
        // SAFETY: live handle, descriptor and layouts, by the caller; two readable `f32`, as the scale type says; `copy` is writable and holds the 24 bytes of a `hipblasLtMatmulAlgo_t`; `need`
        // is one writable word.
        let need = Self::workspace_need(|need| unsafe {
            (self.algo_check)(
                q.handle,
                q.desc,
                (&raw const alpha).cast(),
                a,
                b,
                (&raw const beta).cast(),
                c,
                d,
                copy.as_mut_ptr().cast(),
                need,
            )
        })?;
        if same_algo(q.algo, &copy) {
            Ok(need)
        } else {
            Err(VendorError::INVALID_VALUE)
        }
    }
}

/// **The prefixes of the environment variables that hipBLASLt and the libraries it loads read**,
/// from the strings of `libhipblaslt.so`, `libtensilelite-host.so`, `librocroller.so` and
/// `liborigami.so` in ROCm core 10.2 and 7.2.
///
/// Among them are `HIPBLASLT_TENSILE_LIBPATH`, `HIPBLASLT_EXT_OP_LIBRARY_PATH`,
/// `HIPBLASLT_TUNING_OVERRIDE_FILE`, `HIPBLASLT_TUNING_CACHE_PATH`, `HIPBLASLT_USE_ROCROLLER`,
/// `TENSILE_PREDICTION_LIB`, `TENSILE_SOLUTION_INDEX`, `TENSILE_STREAMK_*`, `GRIDBASED_TOPSOLS`,
/// `ANALYTICAL_GEMM_PICK`, `ROCROLLER_ARCHITECTURE_FILE` and `ROCROLLER_ASSEMBLER`. Each can change
/// where the library finds its kernel objects or which code it runs, and the pin does not cover
/// that. So a pinned open refuses any variable with one of these prefixes, also one whose name is
/// not known here.
pub const LIBRARY_ENV_PREFIXES: &[&str] = &[
    "HIPBLASLT_",
    "TENSILE_",
    "GRIDBASED_",
    "ROCBLASLT_",
    "ROCROLLER_",
    "ORIGAMI_",
    "ANALYTICAL_GEMM_",
];

#[cfg(coral_fake_driver)]
mod fake;
#[cfg(coral_fake_driver)]
pub use fake::HipblasLtEntries;

#[cfg(test)]
mod tests;
