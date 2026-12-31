//! **Every wait names a real part** (`waits_named`): a wait of any entry of any log names an event
//! of the run and one of that event's parts, and an entry of that part's own log holds it. A device
//! wait names a part on a device that is no host, and a host entry waits only for completions that
//! it observed.
//!
//! This follows from the logs alone. Every wait is backed by a token that its call held
//! (`waits_backed`), every held token is of a logged entry (`tokens_ok`), and every logged
//! occurrence is an event with that device among its parts (`submitted_launches_ok`). No ticket is
//! of a host (`submitted_on_devices`), and a call on a host holds no ticket
//! (`host_holds_no_ticket`). These last two come from the session's tickets
//! (`runner::held::lemma_tickets_named`).
//!
//! This is one of the submission rules. It uses no trusted assumption about devices.
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::held::{host_holds_no_ticket, submitted_on_devices, waits_backed};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::DeviceId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// A logged occurrence is an event of the run, and the log's device is one of its parts.
proof fn lemma_logged_part(d: Deployment, r: Run, x: DeviceId, n0: int, e: EventRef)
    requires
        submitted_launches_ok(d, r),
        logged(r.logs, x, n0, e),
    ensures
        is_event(d, r, e),
        parts(d, r, e).contains(x),
{
    reveal(entry_has);
    assert(r.logs.contains_key(x) && 0 <= n0 < r.logs[x].len());
    match r.logs[x][n0] {
        Submission::Op { at, .. } => {
            assert(at == e);
        },
        Submission::Replay { launches: at, .. } => {
            let j = choose|j: int| 0 <= j < at.len() && (#[trigger] at[j]).0 == e;
            let l = at[j].1 as int;
            assert(event_of(d, r, e).launches[l].device == x);
            assert(launched_on(event_of(d, r, e), x));
        },
        Submission::Saw { .. } => {},
    }
}

/// The part that a held token names is logged, and it is a part of an event of the run.
proof fn lemma_token_part(d: Deployment, r: Run, dev: DeviceId, n: int, k: Know)
    requires
        tokens_ok(r),
        submitted_launches_ok(d, r),
        knew(r, dev, n, k),
    ensures
        match k {
            Know::Submitted(_, _, e, x) => is_event(d, r, e) && parts(d, r, e).contains(x)
                && exists|n0: int| #[trigger] logged(r.logs, x, n0, e),
            Know::Done(_, _, e, x) => is_event(d, r, e) && parts(d, r, e).contains(x) && exists|
                n0: int,
            | #[trigger]
                logged(r.logs, x, n0, e),
        },
{
    reveal(tokens_ok);
    match k {
        Know::Submitted(s, num, e, x) => {
            let n0 = choose|n0: int| #[trigger]
                logged(r.logs, x, n0, e) && entry_num(r.logs[x][n0]) == num;
            lemma_logged_part(d, r, x, n0, e);
        },
        Know::Done(s, num, e, x) => {
            let n0 = choose|n0: int| #[trigger]
                logged(r.logs, x, n0, e) && entry_num(r.logs[x][n0]) == num;
            lemma_logged_part(d, r, x, n0, e);
        },
    }
}

/// **Every wait of every entry names a real part**, from the token rules, the entries' events and
/// the two ticket facts.
pub proof fn lemma_waits_named(d: Deployment, r: Run)
    requires
        tokens_ok(r),
        waits_backed(r),
        submitted_launches_ok(d, r),
        submitted_on_devices(d, r),
        host_holds_no_ticket(d, r),
    ensures
        waits_named(d, r),
{
    reveal(waits_named);
    reveal(waits_backed);
    reveal(submitted_on_devices);
    reveal(host_holds_no_ticket);
    assert forall|dev: DeviceId, n: int, w: Wait|
        r.logs.contains_key(dev) && 0 <= n < r.logs[dev].len() && #[trigger] entry_waits(
            r.logs[dev][n],
        ).contains(w) implies is_event(d, r, wait_ref(w)) && parts(d, r, wait_ref(w)).contains(
        wait_dev(w),
    ) && (exists|n0: int| #[trigger] logged(r.logs, wait_dev(w), n0, wait_ref(w))) && (w is Device
        ==> !is_host(d.devices, wait_dev(w))) && (is_host(d.devices, dev)
        ==> w is HostObserved) by {
        match w {
            Wait::Device(e, y) => {
                let num = choose|num: nat| #[trigger]
                    knew(r, dev, n, Know::Submitted(r.sid, num, e, y));
                lemma_token_part(d, r, dev, n, Know::Submitted(r.sid, num, e, y));
            },
            Wait::HostObserved(e, y) => {
                let num = choose|num: nat| #[trigger] knew(r, dev, n, Know::Done(r.sid, num, e, y));
                lemma_token_part(d, r, dev, n, Know::Done(r.sid, num, e, y));
            },
        }
    }
}

} // verus!
