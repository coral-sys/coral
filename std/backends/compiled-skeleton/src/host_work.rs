//! **The host's own work covers only bytes that its events write**
//! (`coral_backend_compiled_model::keeps_events::host_work_stays_in_writes`), from what the session
//! shows of its host kernels at every memory (`host_works_in_views`). The session shows that from
//! its own records and from one assumption about the device, that each op of the trace is in a log
//! (`device_trace_logged`). The history gives that one by itself, before anything is asked of its
//! calls (`theorem_trace_logged`), so nothing is circular.
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::history::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::keeps_events::host_work_stays_in_writes;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::laid::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::program::{ProgramResult, ResultFrom};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::{host_works_in_views, work_in_views, HostWorkEntry};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// What a host's work did, by the session's note of it: a unit gave its slot's bytes and loaded its
/// source; a read gave nothing and loaded its slot.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn noted_effect(w: HostWorkEntry) -> CallEffect {
    match w {
        HostWorkEntry::Unit { src, dst, after, .. } => CallEffect::Host(
            seq![ProgramResult { array: Laid { at: dst, bytes: after }, from: ResultFrom::Fresh }],
            src.addrs(),
        ),
        HostWorkEntry::Read { src, .. } => CallEffect::Host(Seq::empty(), src.addrs()),
        HostWorkEntry::Saw => CallEffect::Host(Seq::empty(), ISet::empty()),
    }
}

/// **What the session noted of a host's work is what the history has of it**: the call is an entry
/// of a host's log, and did just what the note says.
#[verifier::opaque]
pub open spec fn host_work_noted(
    d: Deployment,
    r: Run,
    h: History,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
) -> bool {
    forall|i: int|
        0 <= i < h.acts.len() && (#[trigger] h.acts[i]).work is Host ==> exists|x: DeviceId, n: int|
         #[trigger]
            logged(r.logs, x, n, h.acts[i].at) && is_host(d.devices, x) && ran.contains_key((x, n))
                && h.acts[i].work == noted_effect(ran[(x, n)])
}

/// The bytes that a noted work gave: of a unit its slot, whole; of anything else none.
pub proof fn lemma_noted_gives(a: BegunCall, w: HostWorkEntry)
    requires
        a.work == noted_effect(w),
    ensures
        match w {
            HostWorkEntry::Unit { dst, after, .. } => {
                &&& run_of_act(a).given() == seq![Laid { at: dst, bytes: after }]
                &&& ranges(run_of_act(a).given()) == dst.addrs()
            },
            _ => run_of_act(a).given() == Seq::<Laid>::empty() && ranges(run_of_act(a).given())
                == ISet::<Addr>::empty(),
        },
{
    match w {
        HostWorkEntry::Unit { dst, after, .. } => {
            let one = Laid { at: dst, bytes: after };
            assert(run_of_act(a).given() =~= seq![one]);
            assert forall|x: Addr| ranges(seq![one]).contains(x) <==> dst.addrs().contains(x) by {
                lemma_newest(seq![one], x);
            }
            assert(ranges(seq![one]) =~= dst.addrs());
        },
        _ => {
            assert(run_of_act(a).given() =~= Seq::<Laid>::empty());
            assert(ranges(Seq::<Laid>::empty()) =~= ISet::<Addr>::empty());
        },
    }
}

/// Every work of the host stays in what its event writes.
pub proof fn lemma_host_work_stays(
    d: Deployment,
    r: Run,
    h: History,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
)
    requires
        tells(d, r, h),
        host_works_in_views(d, r, ran),
        host_work_noted(d, r, h, ran),
    ensures
        host_work_stays_in_writes(h),
{
    reveal(host_work_stays_in_writes);
    assert forall|i: int|
        0 <= i < h.acts.len() && ended(#[trigger] h.acts[i])
            && h.acts[i].work is Host implies stays_in_writes(h.acts[i]) by {
        let a = h.acts[i];
        assert(r.trace.ops.len() == h.acts.len() && op_ref(r.trace.ops[i]) == a.at && act_named(
            d,
            r,
            a,
        ) && r.trace.ops[i].plan == a.plan) by {
            reveal(tells);
        }
        reveal(host_work_noted);
        reveal(host_works_in_views);
        reveal(act_named);
        reveal(stays_in_writes);
        let (x, n) = choose|x: DeviceId, n: int| #[trigger]
            logged(r.logs, x, n, a.at) && is_host(d.devices, x) && ran.contains_key((x, n))
                && a.work == noted_effect(ran[(x, n)]);
        lemma_noted_gives(a, ran[(x, n)]);
        assert(logged(r.logs, x, n, op_ref(r.trace.ops[i])));
        assert forall|m: Mem| ints_hold(a.event.int_pre, m, a.args) implies ranges(
            run_of_act(a).given(),
        ).subset_of(#[trigger] views_write_bytes(m, a.args, a.event.writes)) by {
            let o = r.trace.ops[i];
            assert(contract_of(d, o.plan, o.unit as int).events[o.local as int] == a.event);
            assert(r.invocations[o.step as int].args == a.args);
            assert(work_in_views(ran[(x, n)], a.event, a.args, m));
            reveal(work_in_views);
        }
    }
}

} // verus!
