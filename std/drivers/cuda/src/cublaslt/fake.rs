//! **cuBLASLt over a test's fake entry points**: only in a build with `--cfg coral_fake_driver`, as
//! `crate::fake`.
use super::*;

/// **The cuBLASLt entry points that a fake-driver build supplies** ([`CublasLt::with_entries`]),
/// with the signatures of cublasLt.h.
pub struct CublasLtEntries {
    /// Those that hipBLASLt has too.
    pub shared: LtEntries,
    /// `cublasLtMatrixLayoutSetAttribute`.
    pub layout_set: LtSet,
    /// `cublasLtMatmulAlgoCheck`, with an untyped pointer for its result (a
    /// `cublasLtMatmulHeuristicResult_t`).
    pub algo_check: unsafe extern "C" fn(P, P, P, P, P, P, *const c_void, *mut c_void) -> c_int,
}

impl CublasLt {
    /// **cuBLASLt over the entry points `e`.** The library's file `code` is checked against its pin
    /// `sha256` and never loaded, so this has that file's digest, and pick manifests that name it
    /// match. Admission and every check of a call run unchanged. It keeps `lib` open.
    ///
    /// # Safety
    /// Every entry point of `e` has the signature its field names and writes only its out-pointers.
    pub unsafe fn with_entries(
        e: CublasLtEntries,
        code: &[u8],
        sha256: &[u8; 32],
        lib: LoadedLibrary,
    ) -> Result<Self, FfiErr> {
        // The marker is read, so the linker keeps it in any binary that can reach this constructor.
        std::hint::black_box(&crate::fake::CORAL_FAKE_DRIVER_MARKER);
        PinnedBytes::check(code, sha256).map_err(|got| FfiErr::PinMismatch {
            expected: *sha256,
            got,
        })?;
        // SAFETY: the two types differ in what their last pointer points at alone; the caller's
        // function writes the vendor's struct there, which `HeuristicResult` mirrors.
        let algo_check = unsafe {
            std::mem::transmute::<
                unsafe extern "C" fn(P, P, P, P, P, P, *const c_void, *mut c_void) -> c_int,
                AlgoCheck,
            >(e.algo_check)
        };
        Ok(CublasLt {
            entries: e.shared,
            layout_set: e.layout_set,
            algo_check,
            digest: *sha256,
            _lib: Lib::Soname(lib),
        })
    }
}
