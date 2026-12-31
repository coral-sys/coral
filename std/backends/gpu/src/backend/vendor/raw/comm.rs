//! **The collective library and its communicators** (trust assumptions `simt-collectives` and
//! `simt-vendor-calls`).
use crate::backend::vendor::checks;
use crate::device::comm::{Collectives, Comm, RankOf};
use crate::device::{Gpu, SessionAbort};
use crate::backend::VendorDriver;
use std::sync::Arc;
use vstd::prelude::*;

verus! {

/// The collective library, opaque to the proofs.
#[verifier::external_type_specification]
// Trust assumption `simt-collectives`.
#[verifier::external_body]
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "a type specification, read by Verus only"))]
#[verifier::reject_recursive_types(V)]
pub struct ExCollectives<V: VendorDriver>(Collectives<V>);

/// One rank's communicator, opaque to the proofs.
#[verifier::external_type_specification]
// Trust assumption `simt-collectives`.
#[verifier::external_body]
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "a type specification, read by Verus only"))]
#[verifier::reject_recursive_types(V)]
pub struct ExComm<V: VendorDriver>(Comm<V>);

/// One session's watch and its aborts, opaque to the proofs.
#[verifier::external_type_specification]
// Trust assumption `simt-collectives`.
#[verifier::external_body]
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "a type specification, read by Verus only"))]
pub struct ExSessionAbort(SessionAbort);

/// `Gpu::join_group` at `at` with unique id `id`: every rank has its communicator within
/// `comm::JOIN_LIMIT`, or it returns, whatever the other ranks do. The library's first calls, where
/// it needs some, then run under the limits of the session's watch. `Err`: the code, and whether
/// the device was given up, since the library's call had not returned.
// Trust assumption `simt-collectives`.
#[verifier::external_body]
pub(in crate::backend::vendor) fn raw_join_comm<V: VendorDriver>(
    dev: &mut Gpu<V>,
    c: &Arc<Collectives<V>>,
    id: &[u8],
    at: RankOf,
) -> (r: Result<Comm<V>, (i32, bool)>) {
    let r = dev.join_group(c, id, at);
    r.map_err(|e| (e.code() as i32, dev.is_given_up()))
}

/// `Collectives::world()`: for how many ranks the library was opened. It states nothing.
// Trust assumption `simt-collectives`.
#[verifier::external_body]
pub(in crate::backend::vendor) fn raw_world<V: VendorDriver>(c: &Collectives<V>) -> u32 {
    c.world()
}

/// The launch digest of collective `op` over `dtype` on library `c`: `table::coll_digest`, which is
/// `launch_digest` of the opened library set's digest and the `coral.simt/coll-code` key of
/// `comm::coll_code`. `None` for an op or a type that the library does not run.
// Trust assumption `simt-collectives`.
#[verifier::external_body]
pub(in crate::backend::vendor) fn raw_coll_digest<V: VendorDriver>(
    c: &Collectives<V>,
    op: u8,
    dtype: i32,
) -> (r: Option<[u8; 32]>) {
    crate::table::coll_digest(c.library_set_digest(), checks::coll_op(op)?, dtype, c.settings())
}

/// `Collectives::unique_id`: the id of a new group.
// Trust assumption `simt-vendor-calls`.
#[verifier::external_body]
pub(in crate::backend::vendor) fn raw_unique_id<V: VendorDriver>(c: &Collectives<V>) -> (r: Result<
    Vec<u8>,
    i32,
>) {
    c.unique_id().map(|id| id.to_vec()).map_err(|e| e.code() as i32)
}

/// `Gpu::end_comm(comm)`. Refused, with the communicator handed back, while a captured graph that
/// used it lives or when it is another device's. Otherwise, unless its abort already began, this
/// device's streams are waited for. Then the communicator is ended: its abort is awaited with a
/// limit, and the communicator is handed back too when the abort fails or passes the limit.
// Trust assumption `simt-collectives`.
#[verifier::external_body]
pub(in crate::backend::vendor) fn raw_end_comm<V: VendorDriver>(
    dev: &mut Gpu<V>,
    comm: Comm<V>,
) -> (r: Result<(), (i32, Comm<V>)>) {
    use crate::device::comm::CommunicatorEndRefusal;
    dev.end_comm(comm).map_err(
        |(why, comm)|
            {
                let code = match why {
                    CommunicatorEndRefusal::LiveGraphs { .. }
                    | CommunicatorEndRefusal::OtherDevice => crate::backend::REFUSED_COMM,
                    CommunicatorEndRefusal::AbortUnfinished => crate::backend::REFUSED_ABORT_UNFINISHED,
                };
                (code, comm)
            },
    )
}

/// `Gpu::abort_comm(comm)`: the abort flags of the session's groups go up, then the aborts of its
/// communicators, `comm`'s among them, run on threads of their own. Nothing is waited for.
// Trust assumption `simt-collectives`.
#[verifier::external_body]
pub(in crate::backend::vendor) fn raw_abort_comm<V: VendorDriver>(
    dev: &mut Gpu<V>,
    comm: &mut Comm<V>,
) -> (r: Result<(), i32>) {
    dev.abort_comm(comm).map_err(|e| e.code() as i32)
}

} // verus!
