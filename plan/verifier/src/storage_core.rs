//! What the storage check gives in the core's words: no unit of a verified plan writes a buffer
//! that shares bytes with another buffer the unit touches (`writes_apart`), for every argument the
//! plan's frame admits.
//!
//! `storage` and the core name the same buffers by different definitions, so each lemma here takes
//! one step from the core's: an index word, a list of guards, of cells, a view, a fact, an event, a
//! unit.
#[cfg(verus_keep_ghost)]
use crate::accesses_in_frame::contracts_safe;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::contract_check::{contract_safe, facts_are_integer};
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::storage::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
use vstd::prelude::*;

verus! {

proof fn lemma_affine_named(a: Affine, b: BufferId)
    requires
        affine_uses_buffer(a, b),
    ensures
        affine_buffers(a).contains(b),
{
    reveal(affine_buffers);
}

proof fn lemma_guards_named(gs: Seq<Affine>, b: BufferId)
    requires
        exists|k: int| 0 <= k < gs.len() && affine_uses_buffer(#[trigger] gs[k], b),
    ensures
        guard_buffers(gs).contains(b),
{
    reveal(guard_buffers);
    let k = choose|k: int| 0 <= k < gs.len() && affine_uses_buffer(#[trigger] gs[k], b);
    lemma_affine_named(gs[k], b);
}

proof fn lemma_cells_named(cs: Seq<Cell>, b: BufferId)
    requires
        cells_touch(cs, b),
    ensures
        cells_buffers(cs).contains(b),
{
    reveal(cells_buffers);
    let k = choose|k: int|
        0 <= k < cs.len() && ((#[trigger] cs[k]).buffer == b || affine_uses_buffer(
            cs[k].offset,
            b,
        ));
    if cs[k].buffer != b {
        lemma_affine_named(cs[k].offset, b);
    }
    assert(cell_buffers(cs[k]).contains(b));
}

proof fn lemma_view_named(v: View, b: BufferId)
    requires
        view_touches(v, b),
    ensures
        view_buffers(v).contains(b),
{
    if cells_touch(v.cells, b) {
        lemma_cells_named(v.cells, b);
    } else if cells_touch(v.write_units, b) {
        lemma_cells_named(v.write_units, b);
    } else {
        lemma_guards_named(v.guards, b);
    }
}

proof fn lemma_views_named(vs: Seq<View>, b: BufferId)
    requires
        exists|k: int| 0 <= k < vs.len() && view_touches(#[trigger] vs[k], b),
    ensures
        views_buffers(vs).contains(b),
{
    reveal(views_buffers);
    let k = choose|k: int| 0 <= k < vs.len() && view_touches(#[trigger] vs[k], b);
    lemma_view_named(vs[k], b);
}

proof fn lemma_fact_named(a: MemAssert, b: BufferId)
    requires
        fact_loads(a, b),
        !(a is Stores),
    ensures
        fact_buffers(a).contains(b),
{
    match a {
        MemAssert::AllHold { guards, conclusion, .. } => if affine_uses_buffer(conclusion, b) {
            lemma_affine_named(conclusion, b);
        } else {
            lemma_guards_named(guards, b);
        },
        MemAssert::Distinct { guards, value, .. } => if affine_uses_buffer(value, b) {
            lemma_affine_named(value, b);
        } else {
            lemma_guards_named(guards, b);
        },
        MemAssert::Apart { left, right } => if affine_uses_buffer(left.value, b) {
            lemma_affine_named(left.value, b);
        } else if affine_uses_buffer(right.value, b) {
            lemma_affine_named(right.value, b);
        } else if exists|k: int|
            0 <= k < left.guards.len() && affine_uses_buffer(#[trigger] left.guards[k], b) {
            lemma_guards_named(left.guards, b);
        } else {
            lemma_guards_named(right.guards, b);
        },
        MemAssert::Stores { .. } => {},
    }
}

proof fn lemma_facts_named(s: Seq<MemAssert>, b: BufferId)
    requires
        exists|k: int| 0 <= k < s.len() && fact_loads(#[trigger] s[k], b),
        forall|k: int| 0 <= k < s.len() ==> !(#[trigger] s[k] is Stores),
    ensures
        facts_buffers(s).contains(b),
{
    reveal(facts_buffers);
    let k = choose|k: int| 0 <= k < s.len() && fact_loads(#[trigger] s[k], b);
    lemma_fact_named(s[k], b);
}

proof fn lemma_event_named(e: AtomicEvent, b: BufferId)
    requires
        event_touches(e, b) || event_states(e, b),
        facts_are_integer(e),
    ensures
        event_buffers(e).contains(b),
{
    reveal(facts_are_integer);
    if exists|k: int| 0 <= k < e.reads.len() && view_touches(#[trigger] e.reads[k], b) {
        lemma_views_named(e.reads, b);
    } else if exists|k: int| 0 <= k < e.writes.len() && view_touches(#[trigger] e.writes[k], b) {
        lemma_views_named(e.writes, b);
    } else if exists|k: int| 0 <= k < e.int_pre.len() && fact_loads(#[trigger] e.int_pre[k], b) {
        lemma_facts_named(e.int_pre, b);
    } else {
        lemma_facts_named(e.int_post, b);
    }
}

/// A buffer the unit touches is one the storage check looks at.
proof fn lemma_unit_named(k: KernelContract, b: BufferId)
    requires
        unit_touches(k, b),
        forall|j: int| 0 <= j < k.events.len() ==> facts_are_integer(#[trigger] k.events[j]),
    ensures
        unit_buffers(k).contains(b),
{
    reveal(unit_touches);
    reveal(unit_buffers);
    let j = choose|j: int|
        0 <= j < k.events.len() && (event_touches(#[trigger] k.events[j], b) || event_states(
            k.events[j],
            b,
        ));
    lemma_event_named(k.events[j], b);
}

/// A buffer the unit writes is one the storage check keeps apart.
proof fn lemma_written_named(k: KernelContract, b: BufferId)
    requires
        events_write(k, b),
    ensures
        unit_written(k).contains(b),
{
    let (j, r) = choose|j: int, r: int|
        0 <= j < k.events.len() && 0 <= r < k.events[j].writes.len() && cells_in(
            #[trigger] k.events[j].writes[r].write_units,
            b,
        );
    let e = k.events[j];
    let cs = e.writes[r].write_units;
    let c = choose|c: int| 0 <= c < cs.len() && (#[trigger] cs[c]).buffer == b;
    assert(unit_cells_buffers(e.writes[r]).contains(b)) by {
        reveal(cells_buffers);
        assert(cell_buffers(cs[c]).contains(b));
    }
    assert(event_written(e).contains(b)) by {
        reveal(event_written);
    }
    reveal(unit_written);
}

/// **No unit of a verified plan writes a buffer that shares bytes with another of its buffers**,
/// for every argument the plan's frame admits.
pub proof fn lemma_unit_writes_apart(d: Deployment, q: nat, args: Args)
    requires
        contracts_safe(d),
        args_ok(d, q, args),
    ensures
        writes_apart(d, q, args),
{
    reveal(writes_apart);
    let f = d.plans[q as int].frame;
    assert forall|u: int, b1: BufferId, b2: BufferId|
        #![trigger events_write(contract_of(d, q, u), b1), unit_touches(contract_of(d, q, u), b2)]
        0 <= u < d.plans[q as int].units.len() && b1 != b2 && events_write(contract_of(d, q, u), b1)
            && unit_touches(contract_of(d, q, u), b2) implies buffer_bytes(args, f, b1).disjoint(
        buffer_bytes(args, f, b2),
    ) by {
        reveal(contracts_safe);
        reveal(contract_safe);
        assert(contract_safe(d, q, u as nat));
        let k = contract_of(d, q, u);
        lemma_written_named(k, b1);
        lemma_unit_named(k, b2);
        lemma_storage_apart(d, q, args, k, b1, b2);
    }
}

} // verus!
