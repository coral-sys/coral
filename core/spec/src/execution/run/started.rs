//! **No two calls race, as far as an assumption speaks**: `contracts_apart` up to an operation `n`,
//! for a GPU on which a copy runs concurrently with a step; and what may run concurrently with one
//! (`at_most_two_streams`).
//!
//! An assumption about bytes speaks only of what had ended before `n` started. An operation after
//! `n` in the trace started after `n`, so whom it races with does not matter there. But a
//! collective stands in the trace where its last part started: one after `n` may have had a part
//! run before, so it is asked about wherever it stands.
#![allow(unused_imports, reason = "a statement only: plain cargo erases it")]
#[cfg(verus_keep_ghost)]
use super::host_static::driver_copy;
#[cfg(verus_keep_ghost)]
use super::past_run::ev_of;
use crate::execution::run::*;
use vstd::prelude::*;

verus! {

/// Some part of operation `i` may have started before operation `n` did.
pub open spec fn started_by(d: Deployment, r: Run, i: int, n: int) -> bool {
    i < n || ev_of(d, r, i).launches.len() > 1
}

/// **Of any two operations that may both have started before `n` and that nothing orders, neither
/// writes a byte that the other's contract names.** For `n` at the end of the trace it is
/// `contracts_apart`.
#[verifier::opaque]
pub open spec fn unordered_ops_apart_before(d: Deployment, r: Run, n: int) -> bool {
    forall|i: int, i2: int|
        0 <= i < r.trace.ops.len() && 0 <= i2 < r.trace.ops.len() && #[trigger] ops_unordered(
            d,
            r,
            i,
            i2,
        ) && started_by(d, r, i, n) && started_by(d, r, i2, n) ==> contract_writes(
            d,
            r,
            i,
        ).disjoint(contract_consults(d, r, i2))
}

/// Entry `s` of GPU `dev`'s log is one copy by the driver between `dev` and pinned memory of a
/// host, whose views read no word of memory: where it reads and where it writes hangs on its
/// invocation's arguments alone.
pub open spec fn may_use_copy_stream(d: Deployment, r: Run, dev: DeviceId, s: Submission) -> bool {
    &&& s is Op && is_event(d, r, s->Op_at)
    &&& ({
        let (ev, args) = (event_of(d, r, s->Op_at), r.invocations[s->Op_at.step as int].args);
        &&& driver_copy(d, ev) && ev.launches[0].device == dev
        &&& views_index_words(args, ev.reads) == ISet::<Addr>::empty() && views_index_words(
            args,
            ev.writes,
        ) == ISet::<Addr>::empty()
    })
}

/// **Two streams a GPU**: one for the steps, and one that carries nothing but the driver's copies
/// between this GPU and pinned memory of a host (`may_use_copy_stream`). A GPU whose log has one
/// stream alone meets it.
#[verifier::opaque]
pub open spec fn at_most_two_streams(d: Deployment, r: Run) -> bool {
    forall|dev: DeviceId| #[trigger]
        r.logs.contains_key(dev) && !is_host(d.devices, dev) ==> exists|steps: nat, copies: nat|
            two_streams(d, r, dev, steps, copies)
}

/// Each entry of `dev`'s log that starts something is on stream `steps`, or is a driver's copy on
/// stream `copies`.
#[verifier::opaque]
pub open spec fn two_streams(
    d: Deployment,
    r: Run,
    dev: DeviceId,
    steps: nat,
    copies: nat,
) -> bool {
    forall|n: int|
        0 <= n < r.logs[dev].len() && !(#[trigger] r.logs[dev][n] is Saw) ==> entry_stream(
            r.logs[dev][n],
        ) == Some(steps) || (entry_stream(r.logs[dev][n]) == Some(copies) && may_use_copy_stream(
            d,
            r,
            dev,
            r.logs[dev][n],
        ))
}

} // verus!
