//! **A plan orders every two of its events that share a buffer one of them stores into**
//! (`buffer_writers_ordered`): what the conflict check decides (`conflict_seal`), said of whole
//! buffers and with no memory in it. The core's `plan_accesses_safe` speaks of the bytes an event
//! names at a memory; a proof about the runner's waits has the buffers alone.
//!
//! "Shares" means that the event loads or stores there or states an integer fact about its words
//! (the core's `event_accesses`), which is what the check's lists name. A buffer that a view only
//! names is not shared: the check lets another event write there.
#[cfg(verus_keep_ghost)]
use crate::conflicts_ordered::{
    lemma_data_order_is_plan_order, lemma_checked, lemma_event_den, plan_checked, plans_checked,
};
use crate::conflict_lemmas::*;
#[cfg(verus_keep_ghost)]
use crate::conflicts::lemma_no_clash_bytes;
use coral_plan_ir::data::*;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::meet::{lemma_meet_sym, meet_facts};
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::accessed_listed::lemma_access_listed;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::meet_tiles::lemma_byte_tiles_meet;
use coral_plan_analysis::order::Access;
use coral_plan_analysis::tiles::*;
use coral_plan_analysis::touch::*;
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::*;
use coral_spec::execution::memory::View;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::event_writes_buffer;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::host_static::buffer_writers_ordered;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::meet_proof::lemma_shared_tile_meets;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- The pair
/// A byte of a buffer that event `x` accesses is in the list that a pair with `x` is checked in:
/// `l` is the event's list, or its unit's.
proof fn lemma_byte_listed(
    a: PlanAt,
    k: CheckedLists,
    x: (int, int),
    l: Access,
    b: BufferId,
    z: Addr,
)
    requires
        at_ok(a, k),
        lists_ok(k),
        is_event(k, x),
        l == (k.ev)(x.0)[x.1] || l == k.un[x.0],
        k.p.frame.den().buffers.contains_key(b),
        event_accesses(event_of(k, x).den(), b),
        buffer_bytes(a.args, k.p.frame.den(), b).contains(z),
    ensures
        in_run(a.args, k.p.frame, l.reads@, z) || in_run(a.args, k.p.frame, l.writes@, z),
        event_writes_buffer(event_of(k, x).den(), b) ==> in_run(a.args, k.p.frame, l.writes@, z),
{
    let (f, own) = (k.p.frame, (k.ev)(x.0)[x.1]);
    lemma_unit_lists(k, x);
    lemma_access_listed(f, own.reads@, own.writes@, event_of(k, x), b);
    assert(0 <= b.0 < f.buffers@.len()) by {
        reveal(FrameData::den);
    }
    assert(BufferId((b.0 as int) as nat) == b);
    reveal(within_list);
    if run_listed(f, own.writes@, b.0 as int) {
        assert(in_run(a.args, f, own.writes@, z)) by {
            reveal(in_run);
        }
        lemma_in_run_mono(a.args, f, own.writes@, l.writes@, z);
    }
    if run_listed(f, own.reads@, b.0 as int) {
        assert(in_run(a.args, f, own.reads@, z)) by {
            reveal(in_run);
        }
        lemma_in_run_mono(a.args, f, own.reads@, l.reads@, z);
    }
}

/// Two events of a checked plan, neither before the other: no byte lies in a buffer that `x` stores
/// into and in one that `y` accesses.
proof fn lemma_unordered_apart(
    a: PlanAt,
    k: CheckedLists,
    x: (int, int),
    y: (int, int),
    b: BufferId,
    b2: BufferId,
    z: Addr,
)
    requires
        at_ok(a, k),
        lists_ok(k),
        lists_pass(k),
        is_event(k, x) && is_event(k, y),
        unordered(k, x, y),
        k.p.frame.den().buffers.contains_key(b),
        k.p.frame.den().buffers.contains_key(b2),
        event_writes_buffer(event_of(k, x).den(), b),
        event_accesses(event_of(k, y).den(), b2),
        buffer_bytes(a.args, k.p.frame.den(), b).contains(z),
    ensures
        !buffer_bytes(a.args, k.p.frame.den(), b2).contains(z),
{
    if buffer_bytes(a.args, k.p.frame.den(), b2).contains(z) {
        let (l, i, i2) = pair_lists(k, x, y);
        lemma_unordered_no_clash(k, x, y);
        lemma_no_clash_bytes(a.d, a.q, a.args, k.p.frame, l, i, i2);
        assert(event_accesses(event_of(k, x).den(), b)) by {
            reveal(event_accesses);
            reveal(event_writes_buffer);
        }
        lemma_byte_listed(a, k, x, l[i], b, z);
        lemma_byte_listed(a, k, y, l[i2], b2, z);
    }
}

/// One pair of `buffer_writers_ordered`. The two buffers have a tile in common, so the events meet,
/// and the plan data's order is `plan_hb`.
proof fn lemma_pair_ordered(
    a: PlanAt,
    dd: DeploymentData,
    x: (int, int),
    y: (int, int),
    b: BufferId,
    b2: BufferId,
)
    requires
        a.d == dd.den(),
        plan_checked(dd, a.q),
        meet_facts(a.d),
        args_ok(a.d, a.q, a.args),
        plan_event(a.d, a.q, x.0, x.1),
        plan_event(a.d, a.q, y.0, y.1),
        x != y,
        a.d.plans[a.q as int].frame.buffers.contains_key(b),
        a.d.plans[a.q as int].frame.buffers.contains_key(b2),
        event_writes_buffer(contract_of(a.d, a.q, x.0).events[x.1], b),
        event_accesses(contract_of(a.d, a.q, y.0).events[y.1], b2),
        !buffer_bytes(a.args, a.d.plans[a.q as int].frame, b).disjoint(
            buffer_bytes(a.args, a.d.plans[a.q as int].frame, b2),
        ),
    ensures
        plan_hb(a.d, a.q, x.0, x.1, y.0, y.1) || plan_hb(a.d, a.q, y.0, y.1, x.0, x.1),
{
    let (d, q) = (a.d, a.q);
    let f = d.plans[q as int].frame;
    let (e, e2) = (contract_of(d, q, x.0).events[x.1], contract_of(d, q, y.0).events[y.1]);
    let z = choose|z: Addr|
        buffer_bytes(a.args, f, b).contains(z) && buffer_bytes(a.args, f, b2).contains(z);
    let k = lemma_checked(dd, q);
    lemma_event_den(dd, k, q, x);
    lemma_event_den(dd, k, q, y);
    assert(f == k.p.frame.den()) by {
        reveal(PlanData::den);
    }
    assert(f.buffers[b].alloc == f.buffers[b2].alloc);
    lemma_access_touches(e2, b2);
    assert(event_on_devices(f, e) && event_on_devices(f, e2)) by {
        let qi = q as int;
        assert(event_on_devices(d.plans[qi].frame, contract_of(d, qi as nat, x.0).events[x.1]));
        assert(event_on_devices(d.plans[qi].frame, contract_of(d, qi as nat, y.0).events[y.1]));
    }
    lemma_byte_tiles_meet(d, q, a.args, b, b2, z);
    lemma_shared_tile_meets(d, q, x, y, b, b2);
    lemma_meet_sym(f, e, e2);
    lemma_data_order_is_plan_order(dd, k, q, x, y);
    lemma_data_order_is_plan_order(dd, k, q, y, x);
    if unordered(k, x, y) {
        lemma_unordered_apart(a, k, x, y, b, b2, z);
    }
}

/// **The conflict check gives `buffer_writers_ordered`** for the deployment the data denotes.
pub proof fn lemma_writers_ordered(dd: DeploymentData)
    requires
        plans_checked(dd),
        meet_facts(dd.den()),
    ensures
        buffer_writers_ordered(dd.den()),
{
    reveal(plans_checked);
    reveal(buffer_writers_ordered);
    let d = dd.den();
    assert forall|q: nat, args: Args, u: int, j: int, u2: int, j2: int, b: BufferId, b2: BufferId|
        #![trigger args_ok(d, q, args), plan_event(d, q, u, j), plan_event(d, q, u2, j2), d.plans[q as int].frame.buffers.contains_key(b), d.plans[q as int].frame.buffers.contains_key(b2)]
        args_ok(d, q, args) && plan_event(d, q, u, j) && plan_event(d, q, u2, j2) && (u, j) != (
            u2,
            j2,
        ) && d.plans[q as int].frame.buffers.contains_key(b)
            && d.plans[q as int].frame.buffers.contains_key(b2) && event_writes_buffer(
            contract_of(d, q, u).events[j],
            b,
        ) && event_accesses(contract_of(d, q, u2).events[j2], b2) && !buffer_bytes(
            args,
            d.plans[q as int].frame,
            b,
        ).disjoint(buffer_bytes(args, d.plans[q as int].frame, b2)) implies plan_hb(
        d,
        q,
        u,
        j,
        u2,
        j2,
    ) || plan_hb(d, q, u2, j2, u, j) by {
        assert(q < dd.plans@.len());
        assert(plan_checked(dd, q));
        lemma_pair_ordered(PlanAt { d, q, args }, dd, (u, j), (u2, j2), b, b2);
    }
}

} // verus!
