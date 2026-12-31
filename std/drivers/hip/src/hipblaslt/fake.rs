//! **hipBLASLt over a test's fake entry points**: only in a build with `--cfg coral_fake_driver`
//! (trust assumption `std/drivers/hip`).
use super::*;

/// **The hipBLASLt entry points that a fake-driver build supplies** ([`HipblasLt::with_entries`]),
/// with the C signatures of the pinned library's exports.
pub struct HipblasLtEntries {
    /// Those that cuBLASLt has too.
    pub shared: LtEntries,
    /// `hipblaslt_ext::matmulIsAlgoSupported`.
    pub algo_check:
        unsafe extern "C-unwind" fn(P, P, C, P, P, C, P, P, *mut c_void, *mut usize) -> c_int,
}

impl HipblasLt {
    /// **hipBLASLt over the entry points `e`.** Its pinned tree is built from `files` (each checked
    /// against its pin) and never loaded; its digest is the tree's, so pick manifests that name it
    /// match. Admission and every check of a call run unchanged. It keeps `lib` open.
    ///
    /// # Safety
    /// Every entry point of `e` has the signature its field names and writes only its out-pointers.
    pub unsafe fn with_entries(
        e: HipblasLtEntries,
        files: &[(&str, &[u8], [u8; 32])],
        lib: LoadedLibrary,
    ) -> Result<Self, FfiErr> {
        // The marker is read, so the linker keeps it in any binary that can reach this constructor.
        std::hint::black_box(&crate::CORAL_FAKE_DRIVER_MARKER);
        let checked = checked(files)?;
        let refs: Vec<(&str, &PinnedBytes<'_>)> = checked.iter().map(|(p, c)| (*p, c)).collect();
        let tree = PinnedTree::build(&refs)?;
        Ok(HipblasLt {
            entries: e.shared,
            algo_check: e.algo_check,
            digest: tree.tree_digest(),
            _tree: tree,
            _lib: lib,
        })
    }
}
