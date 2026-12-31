//! The launch digest of a collective.
use crate::device::comm::CollSettings;
use crate::launch_digest::launch_digest;
use coral_driver_ffi::gpu::CollOp;

/// **The launch digest of collective `call` over the library's type `dtype`** on a collective
/// library set of digest `set`, opened under `under`: `launch_digest` of the set and the
/// `coral.simt/coll-code` key of `comm::coll_code`; `None` for a type that `comm::coll_code` does
/// not take. For an open library, `set` and `under` come from it
/// (`Collectives::library_set_digest`, `Collectives::settings`).
pub fn coll_digest(
    set: [u8; 32],
    call: CollOp,
    dtype: i32,
    under: &CollSettings,
) -> Option<[u8; 32]> {
    let code = crate::device::comm::coll_code(call, dtype, under)?;
    Some(launch_digest(&set, &crate::key::coll_code_key(&code)))
}
