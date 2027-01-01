//! **What a GPU's log says of its memory** (`log_left`): each byte that an upload staged there and
//! to which no entry since then may have stored. This is read off the log, so nobody has to note a
//! table, an update or a GPU, and it covers a submission that failed half way like any other.
//!
//! One log is enough. An op that stores on a GPU has a part there, so its entry is in that GPU's
//! log. This is because an op stores inside its write views, and each buffer that they name lies on
//! a device of the event's own launches, also for a collective, or on a copy's peer
//! (`events_touch_own_devices`). That peer is a host (`copy_peers_host`: the plan verifier refuses
//! a copy between two GPUs). Host work stores in host memory (`last_stager::lemma_part_there`).
//!
//! **A copy between a page and the host's memory may run on the copy stream**, a queue of its own
//! (`off_step_stream`). The log does not say when it ran, so `log_left` is read off the steps'
//! queue alone: such an entry adds nothing and removes nothing. That it really removes nothing is a
//! fact of the session (`concurrent_copies::copies_off_staged` in `coral-runtime-execution`).
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::order::two_queues::off_step_stream;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::{ints_hold, views_write_bytes};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::Deployment;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

mod controls;
pub mod last_stager;
pub mod record_pos;

verus! {

/// The bytes to which occurrence `e` may store: those of its write views, from any memory that
/// meets its integer precondition. No memory of the run is named. The plan verifier says in these
/// terms that a plan's events do not write a buffer (`never_written`, `only_upload_writes`).
pub closed spec fn may_store(d: Deployment, r: Run, e: EventRef) -> ISet<Addr> {
    let args = r.invocations[e.step as int].args;
    ISet::new(
        |x: Addr|
            exists|m: Mem|
                ints_hold(event_of(d, r, e).int_pre, m, args) && #[trigger] views_write_bytes(
                    m,
                    args,
                    event_of(d, r, e).writes,
                ).contains(x),
    )
}

/// The bytes to which log entry `s` may store: those of each occurrence that it holds, one or a
/// whole replay. A `Saw` holds none.
pub closed spec fn entry_stores(d: Deployment, r: Run, s: Submission) -> ISet<Addr> {
    ISet::new(
        |x: Addr| exists|e: EventRef| #[trigger] entry_has(s, e) && may_store(d, r, e).contains(x),
    )
}

/// **What the first `n` entries of `dev`'s log left in its memory**, as far as the log tells: the
/// bytes that uploads staged there, each as the last one left it. A byte to which another entry may
/// have stored since is left out, so every byte in it is known. A byte staged on another device is
/// left out too, since what is stored there later is in that device's log. An entry on the copy
/// stream is skipped.
pub closed spec fn log_left(d: Deployment, r: Run, dev: DeviceId, n: int) -> Mem
    decreases n,
{
    if n <= 0 {
        Mem { bytes: IMap::empty() }
    } else {
        let (m, s) = (log_left(d, r, dev, n - 1), r.logs[dev][n - 1]);
        if off_step_stream(s) {
            m
        } else if s is Op && s->Op_staged is Some {
            Mem {
                bytes: m.bytes.union_prefer_right(
                    s->Op_staged->Some_0.bytes.restrict(ISet::new(|x: Addr| x.device == dev)),
                ),
            }
        } else {
            Mem { bytes: m.bytes.remove_keys(entry_stores(d, r, s)) }
        }
    }
}

/// A byte that the write views of `e` name, from a memory `m` that meets its integer precondition,
/// is one that `e` may store to.
pub proof fn lemma_may_store(d: Deployment, r: Run, e: EventRef, m: Mem, x: Addr)
    requires
        ints_hold(event_of(d, r, e).int_pre, m, r.invocations[e.step as int].args),
        views_write_bytes(m, r.invocations[e.step as int].args, event_of(d, r, e).writes).contains(
            x,
        ),
    ensures
        may_store(d, r, e).contains(x),
{
}

/// A log entry may store to what each occurrence that it holds may store to.
pub proof fn lemma_entry_stores(d: Deployment, r: Run, s: Submission, e: EventRef, x: Addr)
    requires
        entry_has(s, e),
        may_store(d, r, e).contains(x),
    ensures
        entry_stores(d, r, s).contains(x),
{
}

/// Right after the entry of a step's upload, `log_left` has each byte that it staged on its own
/// GPU, with the staged value.
pub proof fn lemma_left_staged(d: Deployment, r: Run, dev: DeviceId, n: int, x: Addr)
    requires
        n >= 0,
        r.logs[dev][n] is Op && r.logs[dev][n]->Op_staged is Some && !off_step_stream(
            r.logs[dev][n],
        ),
        r.logs[dev][n]->Op_staged->Some_0.bytes.contains_key(x),
        x.device == dev,
    ensures
        log_left(d, r, dev, n + 1).bytes.contains_key(x),
        log_left(d, r, dev, n + 1).bytes[x] == r.logs[dev][n]->Op_staged->Some_0.bytes[x],
{
}

/// The first `n` entries of `dev`'s log are the same in both runs, and so are the plan and the
/// arguments of each record to which one of them belongs.
// verus-lint: allow(no-new-open-spec): the checked execution, in another crate, unfolds it
pub open spec fn log_stays(a: Run, b: Run, dev: DeviceId, n: int) -> bool {
    forall|m: int|
        0 <= m < n ==> (#[trigger] b.logs[dev][m]) == a.logs[dev][m] && forall|e: EventRef|
         #[trigger]
            entry_has(a.logs[dev][m], e) ==> b.invocations[e.step as int].plan
                == a.invocations[e.step as int].plan && b.invocations[e.step as int].args
                == a.invocations[e.step as int].args
}

/// If the first `n` entries are the same, so are the first `k`, for `k` up to `n`.
pub proof fn lemma_shorter_stays(a: Run, b: Run, dev: DeviceId, n: int, k: int)
    requires
        log_stays(a, b, dev, n),
        k <= n,
    ensures
        log_stays(a, b, dev, k),
{
    // Two facts, not one: `log_stays` is an equation and a forall, and a solver that opens the
    // forall first does not see the equation's term, at which the premise is used.
    assert forall|m: int| 0 <= m < k implies (#[trigger] b.logs[dev][m]) == a.logs[dev][m] by {}
    assert forall|m: int, e: EventRef|
        0 <= m < k && #[trigger] entry_has(
            a.logs[dev][m],
            e,
        ) implies b.invocations[e.step as int].plan == a.invocations[e.step as int].plan
        && b.invocations[e.step as int].args == a.invocations[e.step as int].args by {
        assert(b.logs[dev][m] == a.logs[dev][m]);
    }
}

/// **An entry that stays may store to the same bytes in both runs**: its occurrences belong to the
/// same plans with the same arguments.
pub proof fn lemma_stores_stay(d: Deployment, a: Run, b: Run, dev: DeviceId, n: int, m: int)
    requires
        log_stays(a, b, dev, n),
        0 <= m < n,
    ensures
        b.logs[dev][m] == a.logs[dev][m],
        entry_stores(d, b, b.logs[dev][m]) == entry_stores(d, a, a.logs[dev][m]),
{
    let s = a.logs[dev][m];
    assert(b.logs[dev][m] == s);
    assert forall|e: EventRef| #[trigger] entry_has(s, e) implies may_store(d, b, e) == may_store(
        d,
        a,
        e,
    ) by {
        assert(may_store(d, b, e) =~= may_store(d, a, e));
    }
    assert(entry_stores(d, b, s) =~= entry_stores(d, a, s));
}

/// If the first `n` entries are the same, they left the same bytes on the GPU (`log_left`).
pub proof fn lemma_left_stays(d: Deployment, a: Run, b: Run, dev: DeviceId, n: int)
    requires
        log_stays(a, b, dev, n),
    ensures
        log_left(d, b, dev, n) == log_left(d, a, dev, n),
    decreases n,
{
    if n > 0 {
        lemma_shorter_stays(a, b, dev, n, n - 1);
        lemma_left_stays(d, a, b, dev, n - 1);
        lemma_stores_stay(d, a, b, dev, n, n - 1);
    }
}

} // verus!
