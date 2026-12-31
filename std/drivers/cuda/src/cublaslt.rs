//! **cuBLASLt** (`libcublasLt.so`), as the common handle asks for it
//! ([`coral_driver_ffi::blaslt`]): how the library is opened, how it is asked whether it supports
//! an algorithm, how a layout carries a batch, and which products it may not be handed.
//!
//! [`CublasLt::require_pinned`] opens the library only from bytes checked against a pin
//! (common-ffi's [`PinnedLibrary`]: a sealed memory file, never a path). There is no open by soname
//! and no product with the library's default algorithm.
use std::ffi::{c_int, c_void};

use coral_driver_ffi::blaslt::{LtEntries, LtLibrary, LtQuestion, LtSet};
use coral_driver_ffi::checks::lt::d_is_aligned;
use coral_driver_ffi::{
    LibMatmul, LibShape, PinnedBytes, PinnedLibrary, VendorError, CUBLAS_OP_N, CUBLAS_OP_T,
};
use super::{CudaClosure, FfiErr};
// The library that a test's fake holds: opened by name, never in a served build.
#[cfg(any(test, coral_fake_driver))]
use coral_driver_ffi::LoadedLibrary;

type P = *mut c_void;
/// `cublasLtMatmulAlgoCheck(handle, desc, layouts of A, B, C and D, algorithm, result)`.
type AlgoCheck =
    unsafe extern "C" fn(P, P, P, P, P, P, *const c_void, *mut HeuristicResult) -> c_int;

/// `cublasLtMatmulHeuristicResult_t` (`cublasLt.h`), the output of `cublasLtMatmulAlgoCheck`: the
/// algorithm, its workspace, its status, its wave count.
#[repr(C)]
#[derive(Clone, Copy)]
struct HeuristicResult {
    algo: [u64; 8],
    workspace_size: usize,
    state: c_int,
    waves_count: f32,
    reserved: [c_int; 4],
}

impl HeuristicResult {
    const ZERO: HeuristicResult = HeuristicResult {
        algo: [0; 8],
        workspace_size: 0,
        state: 0,
        waves_count: 0.0,
        reserved: [0; 4],
    };
}

/// **cuBLASLt, opened from pinned bytes**: its entry points and its pin.
pub struct CublasLt {
    entries: LtEntries,
    layout_set: LtSet,
    algo_check: AlgoCheck,
    digest: [u8; 32],
    _lib: Lib,
}

/// The loaded library: from pinned bytes, or by name in a test's fake. Held only so that it stays
/// loaded.
#[expect(
    dead_code,
    reason = "held for its drop: the library stays loaded while a handle on it lives"
)]
enum Lib {
    Pinned(PinnedLibrary),
    #[cfg(any(test, coral_fake_driver))]
    Soname(LoadedLibrary),
}

impl CublasLt {
    /// **Opens cuBLASLt only from pinned bytes**: `code` is checked against `sha256` (its SHA-256
    /// must be the pin), written to a sealed memory file and loaded from that file
    /// ([`PinnedLibrary`]). No soname or path is involved, and the open is refused while a loader
    /// variable is set.
    ///
    /// While the process's CUDA closure is open ([`CudaClosure`]) it is refused too when the
    /// environment is no longer as the closure's open left it, when the library needs a file that
    /// is not loaded, and when loading it brought in a library from outside the pinned files.
    pub fn require_pinned(code: &[u8], sha256: &[u8; 32]) -> Result<Self, FfiErr> {
        let checked = PinnedBytes::check(code, sha256).map_err(|got| FfiErr::PinMismatch {
            expected: *sha256,
            got,
        })?;
        let closure = CudaClosure::current()?;
        if let Some(c) = &closure {
            crate::closure::check_env()?;
            c.check_needed("cuBLASLt", &checked)?;
        }
        let lib = Self::open_pinned(PinnedLibrary::open(&checked)?)?;
        closure.map_or(Ok(()), |c| c.check_later_loads())?;
        Ok(lib)
    }

    /// The entry points of the pinned library `lib`. Each is the pinned object's own code, not a
    /// symbol of the same name in another loaded object: [`PinnedLibrary::get`] checks it.
    fn open_pinned(lib: PinnedLibrary) -> Result<Self, FfiErr> {
        // SAFETY: each field's type is the C signature of the symbol named beside it (cublasLt.h).
        unsafe {
            Ok(CublasLt {
                entries: LtEntries {
                    create: lib.get("cublasLtCreate")?,
                    destroy: lib.get("cublasLtDestroy")?,
                    matmul: lib.get("cublasLtMatmul")?,
                    desc_create: lib.get("cublasLtMatmulDescCreate")?,
                    desc_set: lib.get("cublasLtMatmulDescSetAttribute")?,
                    desc_destroy: lib.get("cublasLtMatmulDescDestroy")?,
                    layout_create: lib.get("cublasLtMatrixLayoutCreate")?,
                    layout_destroy: lib.get("cublasLtMatrixLayoutDestroy")?,
                },
                layout_set: lib.get("cublasLtMatrixLayoutSetAttribute")?,
                algo_check: lib.get("cublasLtMatmulAlgoCheck")?,
                digest: lib.digest(),
                _lib: Lib::Pinned(lib),
            })
        }
    }
}

// SAFETY: `open_pinned` resolves each entry point by its name from the library that `_lib` holds. NVIDIA documents that a handle may be used from any host thread.
unsafe impl LtLibrary for CublasLt {
    const NAME: &'static str = "cuBLASLt";
    /// `CUBLASLT_MATMUL_DESC_TRANSA`, `CUBLASLT_MATMUL_DESC_TRANSB`.
    const TRANSPOSES: [c_int; 2] = [3, 4];

    fn entries(&self) -> &LtEntries {
        &self.entries
    }
    fn digest(&self) -> [u8; 32] {
        self.digest
    }
    fn may_make(&self) -> Result<(), FfiErr> {
        CudaClosure::current()?.map_or(Ok(()), |_| crate::closure::check_env())
    }
    fn was_made(&self) -> Result<(), FfiErr> {
        CudaClosure::current()?.map_or(Ok(()), |c| c.check_later_loads())
    }

    /// Each transpose is `CUBLAS_OP_N` or `CUBLAS_OP_T`. That a batch fits its attributes,
    /// [`coral_driver_ffi::LtTemplate::admit`] has asked.
    fn takes(&self, (words, ..): &LibShape, _: &[u64; 8]) -> Result<(), VendorError> {
        if !words[2..]
            .iter()
            .all(|t| [CUBLAS_OP_N, CUBLAS_OP_T].contains(t))
        {
            return Err(VendorError::INVALID_VALUE);
        }
        Ok(())
    }

    /// Not a D on which cuBLASLt faults ([`d_is_aligned`]), and no address off its alignment
    /// (`aligned`).
    fn may_run(&self, call: &LibMatmul) -> Result<(), VendorError> {
        aligned(call)?;
        if d_is_aligned(&call.mats[3]) {
            Ok(())
        } else {
            Err(VendorError::INVALID_VALUE)
        }
    }

    unsafe fn batch(&self, layout: P, count: u64, stride: u64) -> Result<(), VendorError> {
        let wrong = |_| VendorError::INVALID_VALUE;
        let count = i32::try_from(count).map_err(wrong)?;
        let stride = i64::try_from(stride).map_err(wrong)?;
        // SAFETY: a live layout, by the caller; each value is readable and of the attribute's C type (`int32_t`, `int64_t`), with its size.
        unsafe {
            VendorError::check((self.layout_set)(
                layout,
                LAYOUT_BATCH_COUNT,
                (&raw const count).cast(),
                4,
            ))?;
            VendorError::check((self.layout_set)(
                layout,
                LAYOUT_STRIDED_BATCH_OFFSET,
                (&raw const stride).cast(),
                8,
            ))
        }
    }

    /// `cublasLtMatmulAlgoCheck`. It takes no scalars, and NVIDIA's text does not say that its
    /// answer holds for every beta, only that a success is no full guarantee that the algorithm
    /// runs.
    unsafe fn asks(&self, q: &LtQuestion<'_>) -> Result<u64, VendorError> {
        let [a, b, c, d] = q.layouts;
        let mut r = HeuristicResult::ZERO;
        // SAFETY: live handle, descriptor and layouts, by the caller; 64 readable bytes of algorithm; `r` is one writable result.
        VendorError::check(unsafe {
            (self.algo_check)(q.handle, q.desc, a, b, c, d, q.algo.as_ptr().cast(), &mut r)
        })?;
        VendorError::check(r.state)?;
        Ok(r.workspace_size as u64)
    }
}

/// cuBLASLt's workspace address must be a multiple of this. Otherwise it returns
/// [`WORKSPACE_MISALIGNED`] (measured: 4 of 4 picks that have a workspace).
const WORKSPACE_ALIGN: u64 = 256;
/// The addresses of A, B, C and D must be multiples of this. Otherwise it returns
/// [`OPERAND_MISALIGNED`].
const OPERAND_ALIGN: u64 = 16;
/// cuBLASLt's status for a misaligned workspace (`CUBLAS_STATUS_INVALID_VALUE`).
const WORKSPACE_MISALIGNED: c_int = 7;
/// Its status for a misaligned operand (`CUBLAS_STATUS_NOT_SUPPORTED`).
const OPERAND_MISALIGNED: c_int = 15;

/// **Checks that the addresses of a product are aligned as cuBLASLt requires**, before the library
/// is called. A misaligned one is refused with the status that the library itself would return, so
/// a reader of the refusal need not know which of the two gave it. When both the workspace and an
/// operand are misaligned the result is the workspace's status; which one the library returns then
/// was not measured.
fn aligned(call: &LibMatmul) -> Result<(), VendorError> {
    let off = |a: u64, to: u64| !a.is_multiple_of(to);
    if off(call.workspace, WORKSPACE_ALIGN) {
        return VendorError::check(WORKSPACE_MISALIGNED);
    }
    if call.addrs.iter().any(|&a| off(a, OPERAND_ALIGN)) {
        return VendorError::check(OPERAND_MISALIGNED);
    }
    Ok(())
}

/// `CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT` (`cublasLtMatrixLayoutAttribute_t`; value type `int32_t`).
const LAYOUT_BATCH_COUNT: c_int = 5;
/// `CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET` (value type `int64_t`, in elements).
const LAYOUT_STRIDED_BATCH_OFFSET: c_int = 6;

#[cfg(coral_fake_driver)]
mod fake;
#[cfg(coral_fake_driver)]
pub use fake::CublasLtEntries;

#[cfg(test)]
mod tests;
