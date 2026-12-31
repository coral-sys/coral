//! **A byte that `log_left` has for a GPU has a last stager** (`lemma_last_stager`), and whatever
//! may store to it has a part on that GPU (`lemma_part_there`).
//!
//! `log_left` has a byte if some entry of the steps' queue staged it and no later entry of that
//! queue may have stored to it without staging it again. Both proofs that use `upload_checks` go
//! from the last stager to the upload: one in the order of the trace (the upload's own start), the
//! other in the order of the plans (the record's memory). Nothing here speaks of a memory of the
//! run.
#[cfg(verus_keep_ghost)]
use super::{entry_stores, log_left, may_store};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::order::two_queues::off_step_stream;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::host_static::copy_peers_host;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// Entry `s` staged byte `x`.
// verus-lint: allow(no-new-open-spec): the checked execution, in another crate, unfolds it
pub open spec fn stages(s: Submission, x: Addr) -> bool {
    s is Op && s->Op_staged is Some && s->Op_staged->Some_0.bytes.contains_key(x)
}

/// Entry `s` runs on the copy stream, or it spares byte `x`. `log_left` skips the first kind, and
/// the second kind does not change what it says of `x`.
// verus-lint: allow(no-new-open-spec): the checked execution, in another crate, unfolds it
pub open spec fn leaves(d: Deployment, r: Run, s: Submission, x: Addr) -> bool {
    off_step_stream(s) || spares(d, r, s, x)
}

/// Entry `s` did not stage byte `x` and, if it is no upload, may not store to it.
// verus-lint: allow(no-new-open-spec): the checked execution, in another crate, unfolds it
pub open spec fn spares(d: Deployment, r: Run, s: Submission, x: Addr) -> bool {
    if s is Op && s->Op_staged is Some {
        !s->Op_staged->Some_0.bytes.contains_key(x)
    } else {
        !entry_stores(d, r, s).contains(x)
    }
}

/// **A byte that `log_left` has was staged by some entry of the steps' queue, and every later entry
/// leaves it alone.**
pub(in crate::session) proof fn lemma_last_stager(
    d: Deployment,
    r: Run,
    g: DeviceId,
    n: int,
    x: Addr,
) -> (w: int)
    requires
        log_left(d, r, g, n).bytes.contains_key(x),
    ensures
        x.device == g,
        0 <= w < n,
        stages(r.logs[g][w], x) && !off_step_stream(r.logs[g][w]),
        log_left(d, r, g, n).bytes[x] == r.logs[g][w]->Op_staged->Some_0.bytes[x],
        forall|m: int| w < m < n ==> leaves(d, r, #[trigger] r.logs[g][m], x),
    decreases n,
{
    if n <= 0 {
        assert(false);
        0
    } else {
        let s = r.logs[g][n - 1];
        if x.device == g && stages(s, x) && !off_step_stream(s) {
            n - 1
        } else {
            assert(log_left(d, r, g, n - 1).bytes.contains_key(x));
            lemma_last_stager(d, r, g, n - 1, x)
        }
    }
}

/// **An occurrence whose write views name a byte of a GPU, from some memory, has a part there**:
/// its launches are on the devices of its buffers, and no copy that runs on another device writes
/// to a GPU.
pub proof fn lemma_part_there(d: Deployment, r: Run, e: EventRef, m: Mem, x: Addr)
    requires
        events_touch_own_devices(d),
        copy_peers_host(d),
        is_event(d, r, e),
        args_ok(d, r.invocations[e.step as int].plan, r.invocations[e.step as int].args),
        !is_host(d.devices, x.device),
        views_write_bytes(m, r.invocations[e.step as int].args, event_of(d, r, e).writes).contains(
            x,
        ),
    ensures
        parts(d, r, e).contains(x.device),
{
    let q = r.invocations[e.step as int].plan as int;
    let ev = event_of(d, r, e);
    assert(contract_of(d, q as nat, e.unit as int).events[e.local as int] == ev);
    assert(event_on_devices(d.plans[q].frame, ev));
    lemma_contract_bytes_on_devices(d, q as nat, r.invocations[e.step as int].args, ev, m, x);
    assert(may_touch(ev, x.device));
    if !launched_on(ev, x.device) {
        reveal(copy_peers_host);
        assert(contract_of(d, q as nat, e.unit as int).events[e.local as int].launches[0].peer
            == Some(x.device));
        assert(false);
    }
}

/// **An entry that leaves byte `x` alone does not change what `log_left` says of it.**
pub proof fn lemma_left_leaves(d: Deployment, r: Run, dev: DeviceId, n: int, x: Addr)
    requires
        n >= 0,
        leaves(d, r, r.logs[dev][n], x),
    ensures
        log_left(d, r, dev, n + 1).bytes.contains_key(x) == log_left(
            d,
            r,
            dev,
            n,
        ).bytes.contains_key(x),
        log_left(d, r, dev, n).bytes.contains_key(x) ==> log_left(d, r, dev, n + 1).bytes[x]
            == log_left(d, r, dev, n).bytes[x],
{
}

/// **If an entry may store to a byte, one of its occurrences may write it**, from a memory that
/// meets the occurrence's integer facts.
pub proof fn lemma_stored_by(d: Deployment, r: Run, s: Submission, x: Addr) -> (em: (EventRef, Mem))
    requires
        entry_stores(d, r, s).contains(x),
    ensures
        entry_has(s, em.0),
        ints_hold(event_of(d, r, em.0).int_pre, em.1, r.invocations[em.0.step as int].args),
        views_write_bytes(
            em.1,
            r.invocations[em.0.step as int].args,
            event_of(d, r, em.0).writes,
        ).contains(x),
{
    let e = choose|e: EventRef| #[trigger] entry_has(s, e) && may_store(d, r, e).contains(x);
    let args = r.invocations[e.step as int].args;
    let m = choose|m: Mem|
        ints_hold(event_of(d, r, e).int_pre, m, args) && #[trigger] views_write_bytes(
            m,
            args,
            event_of(d, r, e).writes,
        ).contains(x);
    (e, m)
}

} // verus!
