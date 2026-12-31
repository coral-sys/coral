//! **NCCL over a test's fake entry points**: only in a build with `--cfg coral_fake_driver`, as
//! `crate::fake`.
use super::env::{ENV_SCOPE, TUNER};
use super::*;
use coral_driver_ffi::coll_lib::CollSymbols;
use coral_driver_ffi::CollEnv;

/// NCCL as a pretend library is it: nothing is loaded, so the look asks the environment alone.
static PRETENDED: CollVendor = CollVendor {
    look: || Ok(()),
    ..NCCL
};

/// **An NCCL handle over the functions `e`**, which reports `digest` as its library's. As
/// for a real open, the list `applied` must be one that NCCL opens with ([`nccl_environment`])
/// and the process has to run under it. One check is left out: whether the tuner's path is a
/// sealed pinned file, since no plug-in runs here. No library loads, so the later-load check
/// looks at the environment alone. Every check of a call (lengths, types, the stream's device,
/// overlap, abort) runs unchanged.
///
/// # Errors
/// The refusals of the list and of the process's environment, as for
/// [`require_pinned`].
///
/// # Safety
/// Every entry point of `e` has the signature its field names and writes only its out-pointers.
pub unsafe fn with_entries(
    e: CollSymbols,
    digest: [u8; 32],
    applied: &[(&str, &str)],
) -> Result<CollLibrary, FfiErr> {
    // The marker is read, so the linker keeps it in any binary that can reach this constructor.
    std::hint::black_box(&crate::fake::CORAL_FAKE_DRIVER_MARKER);
    let without_plugin: Vec<_> = applied
        .iter()
        .map(|&(n, v)| (n, if n == TUNER { "none" } else { v }))
        .collect();
    nccl_environment(&without_plugin)?;
    let env = CollEnv::new(ENV_SCOPE, applied)?;
    env.check_process()?;
    // SAFETY: the caller's word, and nothing has to be kept loaded.
    Ok(unsafe { CollLibrary::of(&PRETENDED, e, digest, env, Arc::new(())) })
}
