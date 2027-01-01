//! **Two things that are believed of a session over a device that keeps the list of its driver's
//! calls**, each as a formula about the logs and about what the driver told, and about no run that
//! anybody writes down.
//!
//! **The evidence of an end** (`known_ends_told`): assumption `observe-done`.
//!
//! Evidence of an end (`Done`) holds names alone: a session, a device, a number and the
//! occurrences. It does not say why it was given. The one function that gives it for such a device
//! asks for just this (`DeviceStory::tell_end`): that the driver told of the end of the entry, and
//! of the end of every entry before it. That there is no other giver is what is believed. From it
//! follows that a report of an end is true (`completion_reports_truthful`), which is not believed
//! here but shown.
//!
//! **What the host reads out of a slot** (`reads_give_what_was_put`): assumption `record-op`, its
//! sentence on a slot that a read-back filled. A slot has one owner. A read-back takes it and gives
//! it back only when the driver told of its end, with the bytes that it brought, and no other code
//! can write it meanwhile. That is how the types are built, and no log says it: the note of a read
//! (`HostWorkEntry::Read`) has the range and the bytes, but not which read-back filled the slot.
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::HostWorkEntry;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
#[cfg(verus_keep_ghost)]
use crate::calls::EntryNote;
#[cfg(verus_keep_ghost)]
use crate::laid::*;
#[cfg(verus_keep_ghost)]
use crate::noted::ops_before;
#[cfg(verus_keep_ghost)]
use crate::story::may_tell;
#[cfg(verus_keep_ghost)]
use crate::told::ToldDevice;
// The type that a ghost struct is made of: plain cargo reads it too.
use coral_spec::execution::memory::DeviceId;
use vstd::prelude::*;

verus! {

/// **Whatever a log of the run knows to have ended on the device `t`, the driver told of**: the log
/// has that occurrence at an entry whose end may be told (`may_tell`), by the driver's own `Ended`
/// of it and of all before it. It is said of every log, the hosts' and the device's own.
#[verifier::opaque]
pub open spec fn known_ends_told(r: Run, t: ToldDevice) -> bool {
    forall|x: DeviceId, n: int, e: EventRef| #[trigger]
        knew_done(r, x, n, e, t.dev) ==> exists|m: int| #[trigger]
            logged(r.logs, t.dev, m, e) && may_tell(t.calls, t.story, ops_before(r.logs[t.dev], m))
}

/// **What entry `n` of log `x` put into the memory of a host**: a unit of the host its slot's
/// bytes, a read-back of the device the bytes that it brought; anything else nothing.
#[verifier::opaque]
pub open spec fn put_on_host(
    r: Run,
    t: ToldDevice,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    x: DeviceId,
    n: int,
) -> Option<Laid> {
    let k = ops_before(r.logs[x], n);
    if !(r.logs[x][n] is Op) {
        None
    } else if x == t.dev {
        if k < t.story.entries.len() {
            match t.story.entries[k].note {
                EntryNote::ReadBack { to, .. } => Some(to),
                _ => None,
            }
        } else {
            None
        }
    } else if ran.contains_key((x, n)) {
        match ran[(x, n)] {
            HostWorkEntry::Unit { dst, after, .. } => Some(Laid { at: dst, bytes: after }),
            _ => None,
        }
    } else {
        None
    }
}

/// An entry of a log, by its place there.
pub ghost struct InLog {
    /// Whose log.
    pub log: DeviceId,
    /// Which of its entries.
    pub n: int,
}

/// **The array `a` was put on the host by the entry `put`, before the entry `read`, and nothing
/// between them put a byte there**; if a read-back put it, the driver had told of its end. Before
/// and between are by the entries' numbers, which are one clock over all logs.
#[verifier::opaque]
pub open spec fn last_put(
    r: Run,
    t: ToldDevice,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    read: InLog,
    a: Laid,
    put: InLog,
) -> bool {
    let (x, n, y, m) = (read.log, read.n, put.log, put.n);
    &&& r.logs.contains_key(y) && 0 <= m < r.logs[y].len() && put_on_host(r, t, ran, y, m) == Some(
        a,
    )
    &&& entry_num(r.logs[y][m]) < entry_num(r.logs[x][n])
    &&& y == t.dev ==> may_tell(t.calls, t.story, ops_before(r.logs[y], m))
    &&& forall|z: DeviceId, k: int|
        r.logs.contains_key(z) && 0 <= k < r.logs[z].len() && entry_num(r.logs[y][m]) <= entry_num(
            r.logs[z][k],
        ) <= entry_num(r.logs[x][n]) && !(z == y && k == m) ==> match #[trigger] put_on_host(
            r,
            t,
            ran,
            z,
            k,
        ) {
            Some(b) => b.at.addrs().disjoint(a.at.addrs()),
            None => true,
        }
}

/// **Each host read gave the bytes that were last put into its slot, by the order of the logs**:
/// those that a read-back brought, or that a unit of the host left. So a session whose read
/// returned old bytes, or whose slot was written before it was read, does not meet it.
#[verifier::opaque]
pub open spec fn reads_give_what_was_put(
    r: Run,
    t: ToldDevice,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
) -> bool {
    forall|x: DeviceId, n: int, e: EventRef| #[trigger]
        logged(r.logs, x, n, e) && ran.contains_key((x, n)) ==> match ran[(x, n)] {
            HostWorkEntry::Read { src, bytes } => exists|put: InLog| #[trigger]
                last_put(r, t, ran, InLog { log: x, n }, Laid { at: src, bytes }, put),
            _ => true,
        }
}

} // verus!
