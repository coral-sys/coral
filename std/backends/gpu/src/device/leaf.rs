//! **What a GPU's life is told of the aborts' flags** ([`Life`](super::life::Life)). Each function
//! here reads and decides nothing. Within one session a flag only ever rises; nobody proves that,
//! and no proof rests on it yet: [`Life::may_submit`](super::life::Life::may_submit) asks it of its
//! caller.
use super::life::health::AbortFlagsAfter;
use super::life::AbortFlags;
use super::{Gpu, VendorDriver};

/// What the flags say now, before a call.
pub(super) fn seen_now<V: VendorDriver>(gpu: &Gpu<V>) -> AbortFlags {
    AbortFlags {
        session: gpu.watch.session().over(),
        group: gpu.aborts.any_began(),
    }
}

/// What the flags say behind a fence that follows the driver's answer: evidence, and the tokens
/// that reach a client, rest on this read.
pub(super) fn seen_after<V: VendorDriver>(gpu: &Gpu<V>) -> AbortFlagsAfter {
    let session = gpu.watch.session().over_by_now();
    AbortFlagsAfter::behind_the_answer(AbortFlags {
        session,
        group: gpu.aborts.any_began(),
    })
}
