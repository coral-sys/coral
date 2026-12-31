//! A kept op stays inside its contract event in the cut: its replayed event has `r`'s loads and
//! stores, starts from a memory that agrees with `r`'s on every byte the op consults, and ends in
//! that memory with the op's stores applied. Every clause of `event_ok` reads only consulted bytes
//! (the integer facts' footprints, the views' index words, the stores), so it carries; so do
//! `ops_in_events` and `host_built_physical_ok`.
#[cfg(verus_keep_ghost)]
use super::trace::{lemma_apply_same_outside, lemma_cut_op, lemma_cut_op_start};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::unfinished_run::trace::kept;
#[cfg(verus_keep_ghost)]
use crate::execution::run::unfinished_run::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::unfinished_run::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use crate::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use crate::execution::run::physical_safety::{
    lemma_event_moves, lemma_ints_move, lemma_words_in_footprint,
};
#[cfg(verus_keep_ghost)]
use crate::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// What an event of contract event `ae` consults (`op_consults`, for one event): its loads and
/// stores, the `int_pre` footprint at its start memory, the `int_post` footprint at its end memory,
/// every read view's footprint and every write view's index words.
pub open spec fn event_consults(ae: AtomicEvent, args: Args, ev: EventExecution) -> ISet<Addr> {
    ev.loads.union(ev.stores).union(asserts_footprint(ev.m0, args, ae.int_pre)).union(
        asserts_footprint(ev.m1, args, ae.int_post),
    ).union(views_footprint(ev.m0, args, ae.reads)).union(views_index_words(args, ae.writes))
}

/// Integer facts that hold at `m2` hold at `m`, if the two agree on a set holding the facts'
/// footprint at `m`: the footprints are fixed by their guard words, which lie in them.
pub proof fn lemma_ints_back(s: Seq<MemAssert>, m: Mem, m2: Mem, args: Args, c: ISet<Addr>)
    requires
        ints_hold(s, m2, args),
        agree_on(m, m2, c),
        asserts_footprint(m, args, s).subset_of(c),
    ensures
        ints_hold(s, m, args),
{
    assert forall|x: Addr| #[trigger] asserts_footprint(m2, args, s).contains(x) implies (
    m2.bytes.contains_key(x) <==> m.bytes.contains_key(x)) && (m2.bytes.contains_key(x)
        ==> m2.bytes[x] == m.bytes[x]) by {
        let q = choose|q: int| 0 <= q < s.len() && #[trigger] footprint(m2, args, s[q]).contains(x);
        assert(!(s[q] is Stores));
        crate::execution::run::physical_safety::lemma_guard_bytes_in_footprint(m, args, s[q]);
        assert forall|y: Addr| #[trigger] guard_bytes(args, s[q]).contains(y) implies (
        m.bytes.contains_key(y) <==> m2.bytes.contains_key(y)) && (m.bytes.contains_key(y)
            ==> m.bytes[y] == m2.bytes[y]) by {
            assert(footprint(m, args, s[q]).contains(y));
            assert(asserts_footprint(m, args, s).contains(y));
        }
        lemma_footprint_guards(m, m2, args, s[q]);
        assert(asserts_footprint(m, args, s).contains(x));
    }
    lemma_ints_move(s, m2, m, args);
}

/// **An event that agrees with `ev` on everything `ev` consults, with `ev`'s loads and stores
/// applied, keeps `ev`'s physical contract**: in full (`event_ok`) and so far (`event_partial_ok`).
pub proof fn lemma_event_carries(
    ae: AtomicEvent,
    args: Args,
    ev: EventExecution,
    ev2: EventExecution,
)
    requires
        ev2.loads == ev.loads,
        ev2.stores == ev.stores,
        ev2.m1 == apply(ev2.m0, ev),
        same_outside(ev.m0, ev.m1, ev.stores),
        agree_on(ev.m0, ev2.m0, event_consults(ae, args, ev)),
    ensures
        event_ok(ae, args, ev) ==> event_ok(ae, args, ev2),
        event_partial_ok(ae, args, ev) ==> event_partial_ok(ae, args, ev2),
{
    let c = event_consults(ae, args, ev);
    if ints_hold(ae.int_pre, ev2.m0, args) {
        lemma_ints_back(ae.int_pre, ev.m0, ev2.m0, args, c);
        lemma_words_in_footprint(ev.m0, args, ae.reads);
        assert(views_index_words(args, ae.reads).subset_of(c));
        assert(agree_on(ev.m0, ev2.m0, views_index_words(args, ae.reads)));
        assert(views_index_words(args, ae.writes).subset_of(c));
        assert(agree_on(ev.m0, ev2.m0, views_index_words(args, ae.writes)));
        lemma_event_moves(ev.m0, ev2.m0, args, ae);
        lemma_apply_same_outside(ev2.m0, ev);
        if event_ok(ae, args, ev) {
            assert forall|x: Addr| #[trigger]
                asserts_footprint(ev.m1, args, ae.int_post).contains(x) implies (
            ev.m1.bytes.contains_key(x) <==> ev2.m1.bytes.contains_key(x)) && (
            ev.m1.bytes.contains_key(x) ==> ev.m1.bytes[x] == ev2.m1.bytes[x]) by {
                assert(c.contains(x));
                if !ev.stores.contains(x) {
                    assert(ev.stores.complement().contains(x));
                }
            }
            lemma_ints_move(ae.int_post, ev.m1, ev2.m1, args);
        }
    }
}

/// **The kept ops keep their contracts in the cut**: `ops_in_events` and `host_built_physical_ok`
/// carry from `r`.
pub proof fn lemma_cut_ops_in_events(d: Deployment, r: Run, k: nat)
    requires
        k < r.invocations.len(),
        submission_prefix_rules(d, r),
        invocations_args_ok(d, r),
        seal_physical(d),
        ops_in_events(d, r),
        device_trace_wf(r.trace),
        hb_forward(d, run_fences(r)),
        device_trace_ops_wf(d, r.trace),
        device_trace_linearizes_hb(d, r),
        unordered_invocations_disjoint(d, r),
    ensures
        ops_in_events(d, cut(r, k)),
        host_built_physical_ok(d, cut(r, k)),
{
    reveal(ops_in_events);
    let c = cut(r, k);
    lemma_cut_parts(r, k);
    assert forall|t: int| 0 <= t < c.trace.ops.len() implies #[trigger] op_event_ok(d, c, t) by {
        lemma_cut_op(r, k, t);
        lemma_cut_op_start(d, r, k, t);
        let i = kept(r, k)[t];
        let o = r.trace.ops[i];
        let ae = contract_of(d, o.plan, o.unit as int).events[o.local as int];
        let args = r.invocations[o.step as int].args;
        assert(c.invocations[o.step as int] == r.invocations[o.step as int]);
        assert(op_consults(d, r, i) == event_consults(ae, args, o.event));
        lemma_event_carries(ae, args, o.event, c.trace.ops[t].event);
        assert(op_event_ok(d, r, i));
    }
}

} // verus!
