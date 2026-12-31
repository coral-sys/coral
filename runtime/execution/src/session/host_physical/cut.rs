//! The two steps for a single host op. Work that did what `run-host-truthful` says and fits its
//! event meets the event's contract (`lemma_work_in_event`), and what it did on the op's own past
//! it also did in the trace's memory (`lemma_work_at_device_trace`). Both are about the work of one
//! entry and one op, so the lemmas about a run (`host_physical`) only look up the entry.
#[cfg(verus_keep_ghost)]
use super::work_fits;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::{lemma_holds_agree, lemma_holds_kept};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::{host_work_did, work_in_views, HostWorkEntry};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// Host work that fits its event at the memory from which it started meets the event's contract,
/// whether it finished or not.
pub(super) proof fn lemma_work_in_event(w: HostWorkEntry, o: DeviceOp, e: AtomicEvent, a: Args)
    requires
        host_work_did(w, o, true),
        work_fits(w, e, a, o.event.m0),
    ensures
        event_partial_ok(e, a, o.event),
        finished(o) ==> event_ok(e, a, o.event),
{
    reveal(host_work_did);
    reveal(work_fits);
    reveal(work_in_views);
    if ints_hold(e.int_pre, o.event.m0, a) {
        match w {
            HostWorkEntry::Unit { src, from, dst, after } => {
                if finished(o) {
                    lemma_holds_kept(o.event.m0, o.event.m1, dst.addrs(), src, from);
                    assert(ints_hold(e.int_post, o.event.m1, a));
                }
            },
            HostWorkEntry::Read { .. } => {
                assert(same_outside(o.event.m0, o.event.m0, ISet::<Addr>::empty()));
            },
            HostWorkEntry::Saw => {},
        }
    }
}

/// What host work did from memory `m`, it also did in the op's own memory, if the two memories
/// agree on every byte that the read views of its event name (`c` contains them) and the op changed
/// only what it stored.
pub(super) proof fn lemma_work_at_device_trace(
    w: HostWorkEntry,
    o: DeviceOp,
    m: Mem,
    e: AtomicEvent,
    a: Args,
    c: ISet<Addr>,
)
    requires
        host_work_did(
            w,
            DeviceOp {
                event: EventExecution {
                    m0: m,
                    m1: apply(m, o.event),
                    loads: o.event.loads,
                    stores: o.event.stores,
                },
                ..o
            },
            true,
        ),
        work_in_views(w, e, a, m),
        ints_hold(e.int_pre, m, a),
        views_footprint(m, a, e.reads).subset_of(c),
        agree_on(m, o.event.m0, c),
        same_outside(o.event.m0, o.event.m1, o.event.stores),
    ensures
        host_work_did(w, o, true),
{
    reveal(host_work_did);
    reveal(work_in_views);
    match w {
        HostWorkEntry::Unit { src, from, dst, after } => {
            if finished(o) {
                lemma_holds_agree(m, o.event.m0, src, from);
                assert(agree_on(apply(m, o.event), o.event.m1, o.event.stores));
                lemma_holds_agree(apply(m, o.event), o.event.m1, dst, after);
            }
        },
        HostWorkEntry::Read { src, bytes } => {
            assert(o.event.m1 == o.event.m0) by {
                assert forall|x: Addr|
                    o.event.m0.bytes.contains_key(x) == #[trigger] o.event.m1.bytes.contains_key(x)
                        && (o.event.m0.bytes.contains_key(x) ==> o.event.m0.bytes[x]
                        == o.event.m1.bytes[x]) by {
                    assert(o.event.stores.complement().contains(x));
                }
                assert(o.event.m1.bytes =~= o.event.m0.bytes);
            }
            if finished(o) {
                lemma_holds_agree(m, o.event.m0, src, bytes);
            }
        },
        HostWorkEntry::Saw => {},
    }
}

} // verus!
