//! **The entry that a record both writes and reads, by location.** Of a value kept once for each
//! block of `k` positions, the batch token whose position ends the block writes the entry, and the
//! batch tokens from that position on read it in the same record. For a cell older than the record,
//! `live_read` names its last writer; for a new cell it says only that this record writes it. This
//! file says which unit writes it, and at which point.
//!
//! **At verified startup** (`block_written`, once for each port that reads an entry for each closed
//! block): the plan verifier says which output of which earlier unit stores there what the port
//! reads (`closed_block_reads`: the value, the entries, who computes it, and that nobody stores
//! there in between). One thing it cannot say. A plan has a slot table for each of its stores, and
//! the value of a token has to go to the entry of that token's own position. So the slots by which
//! the output stores must be those beside the port's own page table, as the writing unit finds them
//! in its device's copy of the block.
//!
//! **In a record** (`written_there`, by `lemma_written_there`): the output's point and the port's
//! have one value, one element and one address, and the writing unit ended before the reader
//! started. `defines` says of a unit no later than the writer that it computed the value at that
//! step.
//!
//! This file does not say that the port which a copying unit reads held what the computing unit had
//! left. That follows from the plan verifier's reaching definitions, which go by value: a port has
//! its source in a unit that has ended before. That no unit between the two stores there
//! (`untouched`), whatever value it would store, comes from the plan verifier too, by location.
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, dead_code))]
#[cfg(verus_keep_ghost)]
use super::items::{lemma_const, lemma_var};
#[cfg(verus_keep_ghost)]
use super::plan_takes::lemma_unit;
#[cfg(verus_keep_ghost)]
use super::words::{copied_before, tables_before};
use super::words::{build_item_plus, tables_in, WordsFault};
use coral_runtime_table_checks::staged_facts::copy_chains::CopyChains;
use super::words_there::SentBlock;
#[cfg(verus_keep_ghost)]
use super::words_there::{lemma_tables_there, rows_read};
use coral_runtime_table_checks::batch::Batch;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::{
    cell_facts::tables_in as moved_tables,
    page_words::{lemma_buffer_word, table_word},
    record_cells::{cached_position_of_step, cells_at, cells_say, lemma_step_slot, tokens_before},
    record_open::stands_before,
};
use coral_runtime_table_checks::staged_facts::record_cells::{CellTables, BatchPages};
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::staged_copy::StagedCopy;
use coral_runtime_table_checks::staged_facts::record_check::InvocationPlaces;
#[cfg(verus_keep_ghost)]
use coral_math::blocks::{closing_place, lemma_place_cell};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::bounds::{input_bounds_ok, lemma_bounds_unit};
use coral_plan_ir::data::*;
use coral_plan_ir::facts::word_eq;
use coral_plan_ir::ids::BufferIx;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::{inside::lemma_frame_params, ranges::params_in, start_facts::lemma_there};
#[cfg(verus_keep_ghost)]
use coral_plan_units::key_forms::{by_blocks, is_const, is_var, batch_token_key};
#[cfg(verus_keep_ghost)]
use coral_plan_units::packed_out::slot_word;
#[cfg(verus_keep_ghost)]
use coral_plan_units::packed_position::{
    cell_place, position_slot, lemma_position_stored, packed_place, packed_places, packed_point,
    packed_positions, packed_slot, PackedOutput,
};
#[cfg(verus_keep_ghost)]
use coral_plan_units::paged_read::{dims_lin, lemma_dims_one, lemma_no_words};
#[cfg(verus_keep_ghost)]
use coral_plan_units::packed_out::PackedWriteForm;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::values_disjoint::{event_misses, lemma_event_misses};
use coral_plan_dataflow::closed_block_reads::closed_blocks_by;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::closed_block_reads::{
    block_of, closed_block_port, closed_blocks_stored, computed_at, computes_node, names_value,
    closed_blocks_from, read_place, rows_among, starts_with, stores_read_positions, unit_data,
};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::card_rows::{all_tokens, reads::lemma_items_of_step, has_tokens, CardTokens};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::values_src::{unit_contract, units_disjoint};
#[cfg(verus_keep_ghost)]
use coral_plan_units::unit_packed_out::{out_is_packed, out_packed};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kv_terms::{lemma_aff_w1, lemma_lin2};
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::unfinished_run::lemma_finished_invocations;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::invocation_physical;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{
    args_ok, contract_of, plan_unit, invocation_args_ok, invocation_shape_ok, PlanInvocation,
};
use coral_spec::execution::plan_verifier::Deployment;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::{
    body_value_id, defines, entry, event_ok, exit, ints_hold, item_count, views_write_bytes,
    Binding, KernelContract, UnitEvent,
};
use coral_spec::model::graph::StepId;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::ValueId;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::unfinished_run::unfinished_physical;
use coral_spec::execution::run::Run;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- At verified startup
/// View `w` stores by the slots of the tables `there`.
// verus-lint: allow(no-new-open-spec): one equation between two words
pub open spec fn stores_by(w: View, there: CellTables) -> bool {
    packed_slot(w) == slot_word((BufferIx(there.slots.buf), there.slots.at, there.slot_kind))
}

/// **Output `by.1` of unit `by.0` writes what port `on.1` of the later unit `on.0` reads**: the
/// plan verifier's fact, and that the output stores by the slots of the store whose tables in the
/// block are `t`.
#[verifier::opaque]
pub open spec fn write_found(
    d: DeploymentData,
    q: int,
    t: CellTables,
    by: (int, int),
    on: (int, int),
) -> bool {
    &&& closed_blocks_from(d, q, by, on)
    &&& exists|there: CellTables| #[trigger]
        tables_before(d, q, t, there, by.0) && stores_by(
            unit_data(d, q, by.0).0.outputs@[by.1].view.den(),
            there,
        )
}

/// The buffer of the page table in which a port's cell finds its page.
// verus-lint: allow(no-new-open-spec): one field of a term
pub open spec fn page_buffer(k: ContractData, p: int) -> BufferIx {
    k.inputs@[p].view.cells@[0].offset.words@[0].1.buffer
}

/// Store `e` of the plan is the one whose page table is buffer `b`. If the plan has only one store,
/// it is that one.
// verus-lint: allow(no-new-open-spec): one choice, which the check makes
pub open spec fn store_of(po: InvocationPlaces, e: int, b: BufferIx) -> bool {
    0 <= e < po.cells@.len() && (po.cells@.len() == 1 || po.cells@[e].blocks@.contains(b))
}

/// **An earlier unit writes what port `p` of unit `u` reads**, if the port reads an entry for each
/// closed block: it stores by the slots of the store whose pages the port reads.
#[verifier::opaque]
pub open spec fn block_written(
    d: DeploymentData,
    q: int,
    po: InvocationPlaces,
    u: int,
    p: int,
) -> bool {
    let us = d.plans@[q].units@;
    by_blocks(us[u].binding.inputs@[p].index.den()) ==> exists|e: int, by: (int, int)|
        store_of(po, e, page_buffer(d.contracts@[us[u].contract.0 as int], p))
            && #[trigger] write_found(d, q, po.cells@[e].at, by, (u, p))
}

// ---------------------------------------------------------------- Deciding it
/// Whether `bs` has buffer `b`.
fn has_buffer(bs: &[BufferIx], b: BufferIx) -> (r: bool)
    ensures
        r ==> bs@.contains(b),
{
    let mut i: usize = 0;
    while i < bs.len()
        invariant
            i <= bs@.len(),
        decreases bs@.len() - i,
    {
        if bs[i].0 == b.0 {
            assert(bs@[i as int] == b);
            return true;
        }
        i += 1;
    }
    false
}

/// Checks `block_written` for a port that names its members by the ends of blocks: the output that
/// the plan verifier's fact names for the port must store by the slots of the store whose pages the
/// port reads, as the writing unit finds them.
pub(super) fn check_written(
    d: &DeploymentData,
    at: (usize, usize),
    po: &InvocationPlaces,
    p: usize,
    cs: &mut CopyChains,
) -> (r: Result<(), WordsFault>)
    requires
        input_bounds_ok(*d) && closed_blocks_stored(*d),
        closed_block_port(*d, at.0 as int, at.1 as int, p as int),
        old(cs).of(*d, at.0 as int),
    ensures
        final(cs).of(*d, at.0 as int),
        r is Ok ==> block_written(*d, at.0 as int, *po, at.1 as int, p as int),
{
    let (q, u) = at;
    let (u2, o) = closed_blocks_by(d, q, (u, p));
    let ghost kd = unit_data(*d, q as int, u as int).0;
    proof {
        lemma_new_rows(*d, q as int, (u2 as int, o as int), (u as int, p as int));
        lemma_bounds_unit(*d, q as int, u as int);
        lemma_bounds_unit(*d, q as int, u2 as int);
    }
    let (unit, writer) = (&d.plans[q].units[u], &d.plans[q].units[u2]);
    // The length, a machine word, bounds a contract's number, so the casts keep it.
    let n = d.contracts.len();
    assert(unit.contract.0 < n && writer.contract.0 < n);
    let (v, w) = (
        &d.contracts[unit.contract.0 as usize].inputs[p].view,
        &d.contracts[writer.contract.0 as usize].outputs[o].view,
    );
    if v.cells.len() != 1 || v.cells[0].offset.words.len() != 1 || w.guards.is_empty()
        || w.guards[0].words.is_empty() {
        return Err(WordsFault::Slots);
    }
    // The store whose page table the port reads. A plan with one store has no other.

    let table = v.cells[0].offset.words[0].1.buffer;
    let one = po.cells.len() == 1;
    let mut e: usize = 0;
    while e < po.cells.len() && !one && !has_buffer(po.cells[e].blocks.as_slice(), table)
        invariant
            e <= po.cells@.len(),
        decreases po.cells@.len() - e,
    {
        e += 1;
    }
    if e >= po.cells.len() || !(one || has_buffer(po.cells[e].blocks.as_slice(), table)) {
        return Err(WordsFault::Slots);
    }
    let slot = &w.guards[0].words[0].1;
    let Ok(there) = tables_in(d, (q, u2), &po.cells[e].at, slot.buffer, cs) else {
        return Err(WordsFault::Slots);
    };
    let own = WordData {
        buffer: BufferIx(there.slots.buf),
        index: build_item_plus(there.slots.at, 1),
        kind: there.slot_kind,
    };
    if !word_eq(slot, &own) {
        return Err(WordsFault::Slots);
    }
    proof {
        assert(own.index.den().terms =~= dims_lin(there.slots.at as int, seq![(1, 0)]).terms);
        assert(own.den() == slot_word(
            (BufferIx(there.slots.buf), there.slots.at, there.slot_kind),
        ));
        assert(packed_slot(w.den()) == slot.den()) by {
            reveal(ViewData::den);
            assert(w.den().guards[0] == w.guards@[0].den());
            assert(w.guards@[0].den().words[0] == (w.guards@[0].words@[0].0 as int, slot.den()));
        }
        assert(stores_by(w.den(), there));
        assert(write_found(
            *d,
            q as int,
            po.cells@[e as int].at,
            (u2 as int, o as int),
            (u as int, p as int),
        )) by {
            reveal(write_found);
        }
        assert(store_of(*po, e as int, page_buffer(kd, p as int)));
        reveal(block_written);
    }
    Ok(())
}

/// The bounds of the output that the plan verifier's fact names, and of the port.
proof fn lemma_new_rows(d: DeploymentData, q: int, by: (int, int), on: (int, int))
    requires
        closed_blocks_from(d, q, by, on),
    ensures
        0 <= by.0 < on.0 < d.plans@[q].units@.len(),
        0 <= on.1 < unit_data(d, q, on.0).0.inputs@.len() && 0 <= by.1 < unit_data(
            d,
            q,
            by.0,
        ).0.outputs@.len(),
{
    reveal(closed_blocks_from);
    reveal(names_value);
}

// ---------------------------------------------------------------- In a record
/// A point of a unit's output.
pub ghost struct StepWrite {
    /// The index of the unit in the record.
    pub unit: int,
    /// The output.
    pub out: int,
    /// The unit that computes the value: `unit` or an earlier one.
    pub computing_unit: int,
    /// The point.
    pub point: Point,
}

/// No event of a unit strictly between units `at.0` and `at.1` stores one of the bytes.
#[verifier::opaque]
pub open spec fn untouched(st: PlanInvocation, at: (int, int), bytes: ISet<Addr>) -> bool {
    forall|v: int, j: int|
        at.0 < v < at.1 && 0 <= j < st.units[v].events.len() ==> (
        #[trigger] st.units[v].events[j]).stores.disjoint(bytes)
}

/// **Port `on.1` of unit `on.0` loads at `pt` what output `y.out` of the earlier unit `y.unit`
/// stores at `y.pt`.** `y.pt` is a point of the output in the memory where that unit ends, which is
/// no later than where the reader starts. Both points name one element of one value, the value of
/// step `step`, which that unit or an earlier one computes. Both have one address and the same
/// number of bytes there. No unit between the two stores one of these bytes, so the reader finds
/// what that unit left.
#[verifier::opaque]
pub open spec fn written_there(
    d: Deployment,
    st: PlanInvocation,
    on: (int, int),
    pt: Point,
    step: StepId,
    y: StepWrite,
) -> bool {
    let (k, b, k2, b2) = (
        contract_of(d, st.plan, on.0),
        plan_unit(d, st.plan, on.0).binding,
        contract_of(d, st.plan, y.unit),
        plan_unit(d, st.plan, y.unit).binding,
    );
    let (m, m2, args) = (entry(st.units[on.0]), exit(st.units[y.unit]), st.args);
    let (v, w) = (k.inputs[on.1].view, k2.outputs[y.out].view);
    let id = ValueId { step, node: b.inputs[on.1].node };
    let maker = (
        contract_of(d, st.plan, y.computing_unit),
        plan_unit(d, st.plan, y.computing_unit).binding,
    );
    &&& 0 <= y.computing_unit <= y.unit < on.0 && 0 <= y.out < k2.outputs.len()
    &&& point_ok(m2, args, w, y.point)
    &&& target_id(m2, args, st.names, b2.outputs[y.out], y.point) == Some((id, pt[2])) && target_id(
        m,
        args,
        st.names,
        b.inputs[on.1],
        pt,
    ) == Some((id, pt[2]))
    &&& defines(maker.0, maker.1, st.units[y.computing_unit], st.names, id)
    &&& v.cells.len() == 1 && w.write_units.len() == 1 && v.cells[0].dtype == w.write_units[0].dtype
    &&& cell_addr(m, args, pt, v.cells[0]) is Some && cell_addr(m2, args, y.point, w.write_units[0])
        == cell_addr(m, args, pt, v.cells[0])
    &&& untouched(st, (y.unit, on.0), cell_bytes(m2, args, y.point, w.write_units[0]))
}

/// Tables that a unit finds in its device block are there for each later unit too.
proof fn lemma_still_before(
    d: DeploymentData,
    q: int,
    t: CellTables,
    there: CellTables,
    u: int,
    w: int,
)
    requires
        tables_before(d, q, t, there, u) && u <= w,
    ensures
        tables_before(d, q, t, there, w),
{
    reveal(tables_before);
    if there != t {
        let c = choose|c: StagedCopy| #[trigger] copied_before(d, q, t, there, u, c);
        reveal(copied_before);
        assert(copied_before(d, q, t, there, w, c));
    }
}

/// The word of that slot in its table: the cell that the row's step has.
proof fn lemma_slot_word(m: Mem, args: Args, by: (BatchPages, Batch), t: CellTables, at: (int, int))
    requires
        cells_say(cells_at(m, args, t), by.0, by.1, t),
        0 <= at.0 < by.1.requests@.len(),
        by.1.requests@[at.0].old <= at.1 < by.1.requests@[at.0].old + by.1.requests@[at.0].count,
    ensures
        table_word(
            m,
            args,
            t.slots,
            t.slot_kind,
            tokens_before(by.1, at.0) + (at.1 - by.1.requests@[at.0].old),
        ) == Some(by.0.page_at(at.0, at.1 / (t.cells as int)) * t.cells + at.1 % (t.cells as int)),
{
    let (bt, (s, x)) = (by.1, at);
    let i = x - bt.requests@[s].old;
    lemma_step_slot(m, args, by.0, bt, t, (s, i));
    assert(bt.requests@[s].old + i == x);
    assert(cached_position_of_step(by.0, s, bt.requests@[s], t.cells as int, i) == by.0.page_at(
        s,
        x / (t.cells as int),
    ) * t.cells + x % (t.cells as int));
}

/// The slot of the batch token at position `at.1` of batched request `at.0`: the cell of that
/// position, in the page that the request lists for it.
proof fn lemma_slot_there(
    m: Mem,
    args: Args,
    by: (BatchPages, Batch),
    t: CellTables,
    at: (int, int),
)
    requires
        cells_say(cells_at(m, args, t), by.0, by.1, t),
        0 <= at.0 < by.1.requests@.len(),
        by.1.requests@[at.0].old <= at.1 < by.1.requests@[at.0].old + by.1.requests@[at.0].count,
    ensures
        word_value(
            m,
            args,
            seq![tokens_before(by.1, at.0) + at.1 - by.1.requests@[at.0].old],
            slot_word((BufferIx(t.slots.buf), t.slots.at, t.slot_kind)),
        ) == Some(by.0.page_at(at.0, at.1 / (t.cells as int)) * t.cells + at.1 % (t.cells as int)),
{
    let (bt, (s, x)) = (by.1, at);
    let i = x - bt.requests@[s].old;
    let row = tokens_before(bt, s) + i;
    lemma_slot_word(m, args, by, t, at);
    lemma_dims_one(args, seq![row], t.slots.at as int, 1, 0);
    lemma_buffer_word(
        m,
        args,
        seq![row],
        dims_lin(t.slots.at as int, seq![(1, 0)]),
        BufferIx(t.slots.buf),
        t.slot_kind,
        t.slots.at + row,
    );
}

/// The record ran its plan's units under the record's arguments. Each has an event and starts where
/// the one before it ended.
proof fn lemma_unit_starts(dx: DeploymentData, r: Run, kn: (nat, int), u: int)
    requires
        input_bounds_ok(dx) && unfinished_physical(dx.den(), r, kn.0),
        0 <= kn.1 <= kn.0,
        0 <= r.invocations[kn.1].plan < dx.plans@.len(),
        0 <= u < dx.plans@[r.invocations[kn.1].plan as int].units@.len(),
    ensures
        ({
            let (st, q) = (r.invocations[kn.1], r.invocations[kn.1].plan as int);
            let (k, b) = unit_data(dx, q, u);
            &&& u < st.units.len() == dx.plans@[q].units@.len() && 0 < st.units[u].events.len()
                && st.units[u].args == st.args
            &&& u + 1 < st.units.len() ==> 0 < st.units[u + 1].events.len() && exit(st.units[u])
                == entry(st.units[u + 1])
            &&& contract_of(dx.den(), st.plan, u) == k.den() && plan_unit(
                dx.den(),
                st.plan,
                u,
            ).binding == b.den()
        }),
{
    let (st, q, d) = (r.invocations[kn.1], r.invocations[kn.1].plan as int, dx.den());
    lemma_finished_invocations(d, r, kn.0);
    assert(invocation_shape_ok(d, st)) by {
        assert(invocation_physical(d, st));
        reveal(invocation_physical);
    }
    assert(d.plans.len() == dx.plans@.len() && d.plans[q].units.len() == dx.plans@[q].units@.len())
        by {
        reveal(DeploymentData::den);
        reveal(PlanData::den);
    }
    lemma_bounds_unit(dx, q, u);
    lemma_unit(dx, q, u);
}

/// Batch token `row` is read by unit `u`: it is one of the unit's items, or, where the unit has a
/// GPU's tokens of the step, one up to the last of them.
#[verifier::opaque]
pub open spec fn token_read(dx: DeploymentData, q: int, u: int, args: Args, row: int) -> bool {
    let a = unit_data(dx, q, u).0.items.den();
    a.words.len() == 0 && (eval_linear(args, Seq::empty(), a.linear) matches Some(n) && 0 < n && 0
        <= row && (row < n || exists|x: CardTokens| #[trigger]
        has_tokens(dx.den(), q as nat, u, x) && row < x.c + n))
}

/// **A batch token that the port's unit reads is an item of the unit that stores there**: the two
/// have the same items, or the reader has a GPU's tokens and the writer all of the step's.
pub proof fn lemma_writer_items(
    dx: DeploymentData,
    r: Run,
    kn: (nat, int),
    t: CellTables,
    us: ((int, int), (int, int)),
    row: int,
)
    requires
        input_bounds_ok(dx) && unfinished_physical(dx.den(), r, kn.0) && 0 <= kn.1 <= kn.0,
        0 <= r.invocations[kn.1].plan < dx.plans@.len(),
        write_found(dx, r.invocations[kn.1].plan as int, t, us.1, us.0),
        token_read(dx, r.invocations[kn.1].plan as int, us.0.0, r.invocations[kn.1].args, row),
    ensures
        is_item(
            unit_data(dx, r.invocations[kn.1].plan as int, us.1.0).0,
            r.invocations[kn.1].args,
            row,
        ),
{
    let (st, q, u) = (r.invocations[kn.1], r.invocations[kn.1].plan as int, us.0.0);
    let ((k, b), k2) = (unit_data(dx, q, u), unit_data(dx, q, us.1.0).0);
    assert(0 <= u < dx.plans@[q].units@.len() && rows_among(dx, q, u, k2.items.den())) by {
        reveal(write_found);
        reveal(closed_blocks_from);
    }
    lemma_unit_starts(dx, r, kn, u);
    assert(k.den().items == k.items.den() && b.den().item_index == b.item_index.den()) by {
        reveal(ContractData::den);
        reveal(BindingData::den);
    }
    assert forall|x: CardTokens| #[trigger] has_tokens(dx.den(), q as nat, u, x) implies x.c
        == b.item_index.den().linear.constant by {
        reveal(has_tokens);
    }
    reveal(token_read);
    reveal(is_item);
    reveal(rows_among);
    if !(k2.items.den() == k.items.den() && batch_token_key(
        b.item_group.den(),
        b.item_index.den(),
    )) {
        let x = choose|x: CardTokens| #[trigger]
            has_tokens(dx.den(), q as nat, u, x) && k2.items.den() == all_tokens(x);
        let n = eval_linear(st.args, Seq::empty(), k.items.den().linear)->Some_0;
        lemma_finished_invocations(dx.den(), r, kn.0);
        assert(invocation_physical(dx.den(), st));
        assert(args_ok(dx.den(), st.plan, st.args)) by {
            reveal(invocation_physical);
        }
        lemma_items_of_step(dx.den(), st, u, x, n);
        assert(x.c >= 0) by {
            reveal(has_tokens);
        }
    }
}

/// The record's arguments fit its plan.
proof fn lemma_args_given(dx: DeploymentData, r: Run, kn: (nat, int))
    requires
        unfinished_physical(dx.den(), r, kn.0) && 0 <= kn.1 <= kn.0,
    ensures
        args_ok(dx.den(), r.invocations[kn.1].plan, r.invocations[kn.1].args),
{
    lemma_finished_invocations(dx.den(), r, kn.0);
    assert(invocation_physical(dx.den(), r.invocations[kn.1]));
    reveal(invocation_physical);
}

/// What a packed output needs where its unit starts: the frame's parameters and buffers are given,
/// and the facts by which the output was accepted hold.
proof fn lemma_packed_starts(dx: DeploymentData, r: Run, kn: (nat, int), u: int, y: PackedOutput)
    requires
        input_bounds_ok(dx) && unfinished_physical(dx.den(), r, kn.0),
        0 <= kn.1 <= kn.0,
        0 <= r.invocations[kn.1].plan < dx.plans@.len(),
        0 <= u < dx.plans@[r.invocations[kn.1].plan as int].units@.len(),
        y.f == dx.plans@[r.invocations[kn.1].plan as int].frame && y.k == unit_data(
            dx,
            r.invocations[kn.1].plan as int,
            u,
        ).0 && starts_with(dx, r.invocations[kn.1].plan as int, u, y.pre),
    ensures
        y.starts(entry(r.invocations[kn.1].units[u]), r.invocations[kn.1].args),
{
    let (st, q, d) = (r.invocations[kn.1], r.invocations[kn.1].plan as int, dx.den());
    lemma_unit_starts(dx, r, kn, u);
    lemma_args_given(dx, r, kn);
    assert(d.plans[q].frame == y.f.den()) by {
        reveal(DeploymentData::den);
        reveal(PlanData::den);
    }
    lemma_frame_params(d, st.plan, st.args, y.f);
    lemma_finished_invocations(d, r, kn.0);
    assert(ints_hold(asserts_den(y.pre), entry(st.units[u]), st.args)) by {
        assert(invocation_physical(d, st));
        reveal(invocation_physical);
        lemma_there(d, st, u, asserts_den(y.pre));
    }
    reveal(PackedOutput::starts);
}

/// The address of the port's cell at a point whose page word is `g`.
proof fn lemma_read_addr(m: Mem, args: Args, v: View, pt: Point, g: int, at0: int)
    requires
        pt.len() == 6 && v.cells[0].offset.words.len() == 1,
        v.cells[0].offset.linear == dims_lin(
            read_place(v).0,
            seq![(read_place(v).2, 5), (read_place(v).3, 2)],
        ),
        word_value(m, args, pt, v.cells[0].offset.words[0].1) == Some(g),
    ensures
        eval_affine(m, args, pt, v.cells[0].offset) == Some(
            cell_place(read_place(v), (at0, pt[2], g, pt[5])),
        ),
{
    reveal(cell_place);
    let (n, o) = (read_place(v), v.cells[0].offset);
    let l = Linear {
        constant: n.0,
        terms: seq![(n.2, Var::Dim(DimId(5))), (n.3, Var::Dim(DimId(2)))],
        stride_terms: seq![],
    };
    assert(o.linear.terms =~= l.terms && o.linear.stride_terms =~= l.stride_terms);
    lemma_lin2(args, pt, n.0, (n.2, 5), (n.3, 2));
    lemma_aff_w1(m, args, pt, l, o.words[0]);
    assert(o.words =~= seq![o.words[0]]);
}

/// The output's point and the port's name one step's value: the output's by the key of batch token
/// `key.0`, the port's by the key of position `key.2` of request `key.1`.
proof fn lemma_one_value(
    names: Names,
    b: BindingData,
    o: int,
    t: TargetData,
    at: (Point, Point),
    key: (int, int, int),
    step: StepId,
)
    requires
        0 <= o < b.outputs@.len() && b.outputs@[o].node.den() == t.node.den(),
        batch_token_key(b.outputs@[o].group.den(), b.outputs@[o].index.den()) && is_var(
            b.outputs@[o].element.den(),
            Var::Dim(DimId(2)),
        ),
        is_var(t.group.den(), Var::Dim(DimId(3))) && is_var(t.element.den(), Var::Dim(DimId(2)))
            && by_blocks(t.index.den()),
        at.0.len() == 6 && at.1.len() == 6 && at.0[2] == at.1[2],
        at.0[0] == key.0 && at.1[3] == key.1 && closing_place(block_of(t.index.den()), at.1[1])
            == key.2,
        names.contains_key(ItemKey { group: -2, index: key.0 }) && names[(ItemKey {
            group: -2,
            index: key.0,
        })] == step,
        names.contains_key(ItemKey { group: key.1, index: key.2 }) && names[(ItemKey {
            group: key.1,
            index: key.2,
        })] == step,
    ensures
        forall|m: Mem, args: Args| #[trigger]
            target_id(m, args, names, b.outputs@[o].den(), at.0) == Some(
                (ValueId { step, node: t.node.den() }, at.1[2]),
            ),
        forall|m: Mem, args: Args| #[trigger]
            target_id(m, args, names, t.den(), at.1) == Some(
                (ValueId { step, node: t.node.den() }, at.1[2]),
            ),
{
    let (y, (p2, pt), kk) = (b.outputs@[o], at, block_of(t.index.den()));
    assert forall|m: Mem, args: Args| #[trigger]
        target_id(m, args, names, y.den(), p2) == Some(
            (ValueId { step, node: t.node.den() }, pt[2]),
        ) by {
        lemma_const(m, args, p2, y.group.den(), -2);
        lemma_var(m, args, p2, y.index.den(), Var::Dim(DimId(0)));
        lemma_var(m, args, p2, y.element.den(), Var::Dim(DimId(2)));
    }
    assert forall|m: Mem, args: Args| #[trigger]
        target_id(m, args, names, t.den(), pt) == Some(
            (ValueId { step, node: t.node.den() }, pt[2]),
        ) by {
        lemma_var(m, args, pt, t.group.den(), Var::Dim(DimId(3)));
        lemma_var(m, args, pt, t.element.den(), Var::Dim(DimId(2)));
        lemma_block_name(m, args, t.index.den(), pt);
    }
}

/// The index in a member's name is the last position of its block.
proof fn lemma_block_name(m: Mem, args: Args, x: Affine, pt: Point)
    requires
        by_blocks(x) && pt.len() == 6,
    ensures
        eval_affine(m, args, pt, x) == Some(closing_place(block_of(x), pt[1])),
{
    let (kk, l) = (block_of(x), dims_lin(block_of(x) - 1, seq![(block_of(x), 1)]));
    assert(x.linear.terms =~= l.terms && x.linear.stride_terms =~= l.stride_terms && x.words
        =~= Seq::empty());
    assert(x == Affine { linear: l, words: Seq::empty() });
    lemma_dims_one(args, pt, kk - 1, kk, 1);
    lemma_no_words(m, args, pt, l);
}

/// What `names_value` says of the names of the output and the port.
proof fn lemma_named_alike(b: BindingData, o: int, t: TargetData)
    requires
        names_value(b, o, t),
    ensures
        0 <= o < b.outputs@.len() && b.outputs@[o].node.den() == t.node.den(),
        batch_token_key(b.outputs@[o].group.den(), b.outputs@[o].index.den()) && is_var(
            b.outputs@[o].element.den(),
            Var::Dim(DimId(2)),
        ),
        is_var(t.group.den(), Var::Dim(DimId(3))) && is_var(t.element.den(), Var::Dim(DimId(2))),
{
    reveal(names_value);
}

/// In a unit whose items are named as batch tokens, item `at.0` defines a body node at the step of
/// that batch token.
proof fn lemma_defines(
    k: KernelContract,
    b: Binding,
    ev: UnitEvent,
    names: Names,
    at: (int, int),
    id: ValueId,
)
    requires
        0 <= at.0 < item_count(entry(ev), ev.args, k) && 0 <= at.1 < k.body.len() && id.node
            == b.body_nodes[at.1],
        eval_affine(entry(ev), ev.args, seq![at.0], b.item_group) == Some(-2int) && eval_affine(
            entry(ev),
            ev.args,
            seq![at.0],
            b.item_index,
        ) == Some(at.0),
        names.contains_key(ItemKey { group: -2, index: at.0 }) && names[(ItemKey {
            group: -2,
            index: at.0,
        })] == id.step,
    ensures
        defines(k, b, ev, names, id),
{
    assert(body_value_id(entry(ev), ev.args, names, b, at.0, at.1) == Some(id));
}

/// The unit computes the value of the port's node at the step that names item `at.0`.
proof fn lemma_computed(
    ev: UnitEvent,
    names: Names,
    ks: (ContractData, BindingData, int),
    t: TargetData,
    items: Affine,
    at: (int, StepId),
)
    requires
        computes_node(ks.0, ks.1, ks.2, t, items),
        0 <= at.0 < item_count(entry(ev), ev.args, ks.0.den()),
        names.contains_key(ItemKey { group: -2, index: at.0 }) && names[(ItemKey {
            group: -2,
            index: at.0,
        })] == at.1,
    ensures
        defines(ks.0.den(), ks.1.den(), ev, names, ValueId { step: at.1, node: t.node.den() }),
{
    let ((k, b, n), row) = (ks, at.0);
    assert(0 <= n < k.body@.len() && n < b.body_nodes@.len() && b.body_nodes@[n].den()
        == t.node.den() && batch_token_key(b.item_group.den(), b.item_index.den())) by {
        reveal(computes_node);
    }
    lemma_const(entry(ev), ev.args, seq![row], b.item_group.den(), -2);
    lemma_var(entry(ev), ev.args, seq![row], b.item_index.den(), Var::Dim(DimId(0)));
    assert(k.den().body.len() == k.body@.len()) by {
        reveal(ContractData::den);
    }
    assert(b.den().body_nodes[n] == t.node.den());
    lemma_defines(
        k.den(),
        b.den(),
        ev,
        names,
        (row, n),
        ValueId { step: at.1, node: t.node.den() },
    );
}

/// Where a point of a port finds its value.
pub ghost struct StepPlace {
    /// The index of the store in the plan.
    pub store_index: int,
    /// The step at the position.
    pub step: StepId,
}

/// `row` is one of the unit's items, by the value of their count.
#[verifier::opaque]
pub open spec fn is_item(k: ContractData, args: Args, row: int) -> bool {
    k.items.den().words.len() == 0 && (eval_linear(
        args,
        Seq::empty(),
        k.items.den().linear,
    ) matches Some(n) && 0 <= row < n)
}

/// The position that a point of the port stands for is one that the record runs, in the page that
/// the request lists for it, and the names of the position and of its batch token give the same
/// step. That batch token is an item of unit `us.1.0`, which stores the position's entry for port
/// `us.0`.
#[verifier::opaque]
pub open spec fn new_place(
    dx: DeploymentData,
    st: PlanInvocation,
    s: SentBlock,
    bt: Batch,
    us: ((int, int), (int, int)),
    pt: Point,
    x: StepPlace,
) -> bool {
    let on = us.0;
    let (ud, m) = (dx.plans@[st.plan as int].units@[on.0], entry(st.units[on.0]));
    let kd = dx.contracts@[ud.contract.0 as int];
    let (v, k) = (kd.inputs@[on.1].view.den(), block_of(ud.binding.inputs@[on.1].index.den()));
    let (place, pp) = (closing_place(k, pt[1]), v.bounds[5].constant);
    let request = bt.requests@[pt[3]];
    let t = tokens_before(bt, pt[3]) + place - request.old;
    let c = s.table_places.cells@[x.store_index].at.cells as int;
    &&& pt.len() == 6 && 0 <= pt[1] && 0 <= pt[2] < v.bounds[2].constant && 0 < pp && pt[5] == pt[1]
        % pp && c == k * pp
    &&& 0 <= pt[3] < bt.requests@.len() && request.old <= place < request.old + request.count
    &&& is_item(unit_data(dx, st.plan as int, us.1.0).0, st.args, t)
    &&& 0 <= s.made.pages[x.store_index].page_at(pt[3], place / c) && word_value(
        m,
        st.args,
        pt,
        v.cells[0].offset.words[0].1,
    ) == Some(s.made.pages[x.store_index].page_at(pt[3], place / c))
    &&& st.names.contains_key(ItemKey { group: pt[3], index: place }) && st.names[ItemKey {
        group: pt[3],
        index: place,
    }] == x.step
    &&& st.names.contains_key(ItemKey { group: -2, index: t }) && st.names[ItemKey {
        group: -2,
        index: t,
    }] == x.step
}

/// The slot of the batch token at position `row.1` of batched request `row.0`, where unit `at.2`
/// starts.
proof fn lemma_slot_starts(
    dx: DeploymentData,
    r: Run,
    kn: (nat, int),
    by: (SentBlock, Batch),
    at: (int, CellTables, int),
    row: (int, int),
)
    requires
        input_bounds_ok(dx) && unfinished_physical(dx.den(), r, kn.0),
        0 <= kn.1 <= kn.0 && rows_read(dx, r, kn.1, by.0, by.1),
        0 <= r.invocations[kn.1].plan < dx.plans@.len(),
        0 <= at.0 < by.0.table_places.cells@.len() && 0 <= at.2
            < dx.plans@[r.invocations[kn.1].plan as int].units@.len(),
        tables_before(
            dx,
            r.invocations[kn.1].plan as int,
            by.0.table_places.cells@[at.0].at,
            at.1,
            at.2,
        ),
        0 <= row.0 < by.1.requests@.len(),
        by.1.requests@[row.0].old <= row.1 < by.1.requests@[row.0].old
            + by.1.requests@[row.0].count,
    ensures
        ({
            let (st, bt) = (r.invocations[kn.1], by.1);
            let (c, t) = (
                by.0.table_places.cells@[at.0].at.cells as int,
                tokens_before(bt, row.0) + row.1 - bt.requests@[row.0].old,
            );
            let (w, slot) = (
                slot_word((BufferIx(at.1.slots.buf), at.1.slots.at, at.1.slot_kind)),
                by.0.made.pages[at.0].page_at(row.0, row.1 / c) * c + row.1 % c,
            );
            word_value(entry(st.units[at.2]), st.args, seq![t], w) == Some(slot)
        }),
{
    let ((e, there, u2), (s, bt), st) = (at, by, r.invocations[kn.1]);
    lemma_args_given(dx, r, kn);
    lemma_unit_starts(dx, r, kn, u2);
    lemma_tables_there(dx, r, kn, s, bt, u2, (e, there));
    assert(there.cells == s.table_places.cells@[e].at.cells) by {
        reveal(tables_before);
        reveal(copied_before);
        reveal(moved_tables);
    }
    lemma_slot_there(entry(st.units[u2]), st.args, (s.made.pages[e], bt), there, row);
}

/// The position that point `pt` of a read stands for, by the read's name.
#[verifier::opaque]
spec fn place_at(b: BindingData, p: int, pt: Point) -> int {
    closing_place(block_of(b.inputs@[p].index.den()), pt[1])
}

/// The batch token at that position.
#[verifier::opaque]
spec fn row_at(bt: Batch, place: int, pt: Point) -> int {
    tokens_before(bt, pt[3]) + place - bt.requests@[pt[3]].old
}

/// The page that the request lists for that position.
#[verifier::opaque]
spec fn page_at(s: SentBlock, e: int, place: int, pt: Point) -> int {
    s.made.pages[e].page_at(pt[3], place / (s.table_places.cells@[e].at.cells as int))
}

/// The premises of the lemmas below: a new position, and its write as verified startup found it.
#[verifier::opaque]
spec fn write_known(
    dx: DeploymentData,
    r: Run,
    kn: (nat, int),
    block: (SentBlock, Batch),
    us: ((int, int), (int, int)),
    pt: Point,
    x: StepPlace,
) -> bool {
    let q = r.invocations[kn.1].plan as int;
    &&& input_bounds_ok(dx) && unfinished_physical(dx.den(), r, kn.0) && 0 <= kn.1 <= kn.0
        && rows_read(dx, r, kn.1, block.0, block.1) && 0 <= q < dx.plans@.len()
    &&& 0 <= x.store_index < block.0.table_places.cells@.len() && write_found(
        dx,
        q,
        block.0.table_places.cells@[x.store_index].at,
        us.1,
        us.0,
    )
    &&& by_blocks(unit_data(dx, q, us.0.0).1.inputs@[us.0.1].index.den()) && new_place(
        dx,
        r.invocations[kn.1],
        block.0,
        block.1,
        us,
        pt,
        x,
    )
}

/// The slot of the position's batch token is the position that closes the point's packed entry,
/// both where the writer starts and where it ends.
proof fn lemma_new_slot(
    dx: DeploymentData,
    r: Run,
    kn: (nat, int),
    block: (SentBlock, Batch),
    us: ((int, int), (int, int)),
    pt: Point,
    x: StepPlace,
)
    requires
        write_known(dx, r, kn, block, us, pt, x),
    ensures
        ({
            let (st, q, (u2, o)) = (r.invocations[kn.1], r.invocations[kn.1].plan as int, us.1);
            let (w, place) = (
                unit_data(dx, q, u2).0.outputs@[o].view.den(),
                place_at(unit_data(dx, q, us.0.0).1, us.0.1, pt),
            );
            let slot = position_slot(
                w,
                (
                    row_at(block.1, place, pt),
                    pt[2],
                    page_at(block.0, x.store_index, place, pt),
                    pt[5],
                ),
            );
            let row = seq![row_at(block.1, place, pt)];
            &&& word_value(entry(st.units[u2]), st.args, row, packed_slot(w)) == Some(slot)
                && word_value(exit(st.units[u2]), st.args, row, packed_slot(w)) == Some(slot)
        }),
{
    reveal(write_known);
    let ((s, bt), ((u, p), (u2, o)), st, q) = (
        block,
        us,
        r.invocations[kn.1],
        r.invocations[kn.1].plan as int,
    );
    let (w, v) = (
        unit_data(dx, q, u2).0.outputs@[o].view.den(),
        unit_data(dx, q, u).0.inputs@[p].view.den(),
    );
    let (b, t) = (unit_data(dx, q, u).1, s.table_places.cells@[x.store_index].at);
    let (kk, pp, place) = (
        block_of(b.inputs@[p].index.den()),
        packed_positions(w),
        place_at(b, p, pt),
    );
    let there = lemma_found_tables(dx, q, t, us.1, us.0);
    assert(kk >= 2 && packed_places(w) == kk && pp == v.bounds[5].constant && 0 <= u2 < u
        < dx.plans@[q].units@.len()) by {
        reveal(write_found);
        reveal(closed_blocks_from);
        reveal(stores_read_positions);
    }
    reveal(new_place);
    reveal(place_at);
    reveal(row_at);
    reveal(page_at);
    reveal(position_slot);
    lemma_unit_starts(dx, r, kn, u2);
    lemma_still_before(dx, q, t, there, u2, u2 + 1);
    lemma_slot_starts(dx, r, kn, block, (x.store_index, there, u2), (pt[3], place));
    lemma_slot_starts(dx, r, kn, block, (x.store_index, there, u2 + 1), (pt[3], place));
    let g = page_at(s, x.store_index, place, pt);
    lemma_place_cell(kk, pp, pt[1], g);
    vstd::arithmetic::mul::lemma_mul_is_commutative(g, t.cells as int);
}

/// The tables by whose slots the writer stores.
proof fn lemma_found_tables(
    dx: DeploymentData,
    q: int,
    t: CellTables,
    by: (int, int),
    on: (int, int),
) -> (there: CellTables)
    requires
        write_found(dx, q, t, by, on),
    ensures
        tables_before(dx, q, t, there, by.0),
        packed_slot(unit_data(dx, q, by.0).0.outputs@[by.1].view.den()) == slot_word(
            (BufferIx(there.slots.buf), there.slots.at, there.slot_kind),
        ),
{
    reveal(write_found);
    let w = unit_data(dx, q, by.0).0.outputs@[by.1].view.den();
    choose|there: CellTables| #[trigger] tables_before(dx, q, t, there, by.0) && stores_by(w, there)
}

/// What is known of the point: the bounds of its position, batch token and page.
proof fn lemma_known_place(
    dx: DeploymentData,
    r: Run,
    kn: (nat, int),
    block: (SentBlock, Batch),
    us: ((int, int), (int, int)),
    pt: Point,
    x: StepPlace,
)
    requires
        write_known(dx, r, kn, block, us, pt, x),
    ensures
        ({
            let (st, q, (u, p)) = (r.invocations[kn.1], r.invocations[kn.1].plan as int, us.0);
            let ((k, b), v) = (unit_data(dx, q, u), unit_data(dx, q, u).0.inputs@[p].view.den());
            let place = place_at(b, p, pt);
            let (row, g) = (row_at(block.1, place, pt), page_at(block.0, x.store_index, place, pt));
            &&& pt.len() == 6 && 0 <= pt[2] < v.bounds[2].constant && 0 <= pt[5]
                < v.bounds[5].constant && 0 <= g
            &&& word_value(entry(st.units[u]), st.args, pt, v.cells[0].offset.words[0].1) == Some(g)
            &&& is_item(unit_data(dx, q, us.1.0).0, st.args, row)
            &&& closing_place(block_of(b.inputs@[p].index.den()), pt[1]) == place && by_blocks(
                b.inputs@[p].index.den(),
            )
        }),
{
    reveal(write_known);
    reveal(new_place);
    reveal(place_at);
    reveal(row_at);
    reveal(page_at);
    vstd::arithmetic::div_mod::lemma_mod_bound(
        pt[1],
        unit_data(
            dx,
            r.invocations[kn.1].plan as int,
            us.0.0,
        ).0.inputs@[us.0.1].view.den().bounds[5].constant,
    );
}

/// The names of the position and of its batch token give the same step.
proof fn lemma_known_names(
    dx: DeploymentData,
    r: Run,
    kn: (nat, int),
    block: (SentBlock, Batch),
    us: ((int, int), (int, int)),
    pt: Point,
    x: StepPlace,
)
    requires
        write_known(dx, r, kn, block, us, pt, x),
    ensures
        ({
            let (names, place) = (
                r.invocations[kn.1].names,
                place_at(unit_data(dx, r.invocations[kn.1].plan as int, us.0.0).1, us.0.1, pt),
            );
            let (at, key) = (
                ItemKey { group: pt[3], index: place },
                ItemKey { group: -2, index: row_at(block.1, place, pt) },
            );
            names.contains_key(at) && names[at] == x.step && names.contains_key(key) && names[key]
                == x.step
        }),
{
    reveal(write_known);
    reveal(new_place);
    reveal(place_at);
    reveal(row_at);
}

/// The unit, the output and the port that verified startup paired.
proof fn lemma_known_write(
    dx: DeploymentData,
    r: Run,
    kn: (nat, int),
    block: (SentBlock, Batch),
    us: ((int, int), (int, int)),
    pt: Point,
    x: StepPlace,
)
    requires
        write_known(dx, r, kn, block, us, pt, x),
    ensures
        ({
            let (q, ((u, p), (u2, o))) = (r.invocations[kn.1].plan as int, us);
            let ((k2, b2), (k, b)) = (unit_data(dx, q, u2), unit_data(dx, q, u));
            let (w, v) = (k2.outputs@[o].view.den(), k.inputs@[p].view.den());
            &&& input_bounds_ok(dx) && unfinished_physical(dx.den(), r, kn.0) && 0 <= kn.1 <= kn.0
                && 0 <= q < dx.plans@.len()
            &&& 0 <= u2 < u < dx.plans@[q].units@.len() && 0 <= p < k.inputs@.len() && p
                < b.inputs@.len() && k2.events@.len() > 0
            &&& 0 <= o < k2.outputs@.len() && names_value(b2, o, b.inputs@[p])
            &&& stores_read_positions(w, v, block_of(b.inputs@[p].index.den()))
            &&& 0 <= v.bounds[2].constant <= u64::MAX && exists|pre: Seq<AssertData>| #[trigger]
                starts_with(dx, q, u2, pre) && out_is_packed(
                    dx.plans@[q].frame,
                    k2,
                    b2,
                    o,
                    v.bounds[2].constant as u64,
                    pre,
                )
            &&& units_disjoint(dx, q, u2 + 1, u, k2.outputs@[o].view, b2.outputs@[o])
        }),
{
    reveal(write_known);
    reveal(write_found);
    reveal(closed_blocks_from);
    let (q, ((u, p), (u2, o))) = (r.invocations[kn.1].plan as int, us);
    lemma_named_alike(unit_data(dx, q, u2).1, o, unit_data(dx, q, u).1.inputs@[p]);
}

/// The unit and the body node that compute what the port reads.
proof fn lemma_maker(
    dx: DeploymentData,
    q: int,
    t: CellTables,
    by: (int, int),
    on: (int, int),
) -> (c: (int, int))
    requires
        write_found(dx, q, t, by, on),
    ensures
        computed_at(dx, q, by.0, on, c),
{
    reveal(write_found);
    reveal(closed_blocks_from);
    choose|c: (int, int)| #[trigger] computed_at(dx, q, by.0, on, c)
}

/// Two cells of one buffer and width at one offset have one address.
proof fn lemma_one_offset(ms: (Mem, Mem), args: Args, vs: (View, View), ps: (Point, Point), at: int)
    requires
        vs.0.cells[0].buffer == vs.1.write_units[0].buffer && args.base.contains_key(
            vs.0.cells[0].buffer,
        ),
        eval_affine(ms.0, args, ps.0, vs.0.cells[0].offset) == Some(at) && eval_affine(
            ms.1,
            args,
            ps.1,
            vs.1.write_units[0].offset,
        ) == Some(at),
    ensures
        cell_addr(ms.0, args, ps.0, vs.0.cells[0]) is Some,
        cell_addr(ms.1, args, ps.1, vs.1.write_units[0]) == cell_addr(
            ms.0,
            args,
            ps.0,
            vs.0.cells[0],
        ),
{
}

/// The numbers that the two views share.
proof fn lemma_rows_numbers(w: View, v: View, k: int)
    requires
        stores_read_positions(w, v, k),
    ensures
        w.write_units[0].offset.linear == packed_place(read_place(v)) && packed_positions(w)
            == v.bounds[5].constant,
        w.write_units[0].buffer == v.cells[0].buffer && w.write_units[0].dtype == v.cells[0].dtype,
        v.cells.len() == 1 && v.cells[0].offset.words.len() == 1,
        v.cells[0].offset.linear == dims_lin(
            read_place(v).0,
            seq![(read_place(v).2, 5), (read_place(v).3, 2)],
        ),
{
    reveal(stores_read_positions);
}

/// The batch token, the element, the page and the entry of a point of the read whose position is
/// new.
#[verifier::opaque]
spec fn stored_at(
    dx: DeploymentData,
    r: Run,
    kn: (nat, int),
    block: (SentBlock, Batch),
    us: ((int, int), (int, int)),
    pt: Point,
    x: StepPlace,
) -> (int, int, int, int) {
    let place = place_at(unit_data(dx, r.invocations[kn.1].plan as int, us.0.0).1, us.0.1, pt);
    (row_at(block.1, place, pt), pt[2], page_at(block.0, x.store_index, place, pt), pt[5])
}

/// The writer's side: the point of the output, and the address of its cell in the memory where the
/// writer ends.
proof fn lemma_stored_point(
    dx: DeploymentData,
    r: Run,
    kn: (nat, int),
    block: (SentBlock, Batch),
    us: ((int, int), (int, int)),
    pt: Point,
    x: StepPlace,
)
    requires
        write_known(dx, r, kn, block, us, pt, x),
    ensures
        ({
            let (st, q, (u2, o)) = (r.invocations[kn.1], r.invocations[kn.1].plan as int, us.1);
            let (w, v) = (
                unit_data(dx, q, u2).0.outputs@[o].view.den(),
                unit_data(dx, q, us.0.0).0.inputs@[us.0.1].view.den(),
            );
            let (at, m2) = (stored_at(dx, r, kn, block, us, pt, x), exit(st.units[u2]));
            let p2 = packed_point(packed_positions(w), at);
            &&& point_ok(m2, st.args, w, p2) && w.write_units.len() == 1
                && st.args.base.contains_key(w.write_units[0].buffer)
            &&& eval_affine(m2, st.args, p2, w.write_units[0].offset) == Some(
                cell_place(read_place(v), at),
            )
        }),
{
    let ((s, bt), ((u, p), (u2, o)), st, q) = (
        block,
        us,
        r.invocations[kn.1],
        r.invocations[kn.1].plan as int,
    );
    let ((k2, b2), (k, b)) = (unit_data(dx, q, u2), unit_data(dx, q, u));
    let (w, v) = (k2.outputs@[o].view.den(), k.inputs@[p].view.den());
    let at = stored_at(dx, r, kn, block, us, pt, x);
    lemma_new_slot(dx, r, kn, block, us, pt, x);
    lemma_known_write(dx, r, kn, block, us, pt, x);
    lemma_known_place(dx, r, kn, block, us, pt, x);
    lemma_rows_numbers(w, v, block_of(b.inputs@[p].index.den()));
    let (f, len) = (dx.plans@[q].frame, v.bounds[2].constant as u64);
    let pre = choose|pre: Seq<AssertData>| #[trigger]
        starts_with(dx, q, u2, pre) && out_is_packed(f, k2, b2, o, len, pre);
    let made = PackedOutput { f, k: k2, b: b2, o, len, pre };
    lemma_packed_starts(dx, r, kn, u2, made);
    reveal(stored_at);
    assert(eval_linear(st.args, Seq::empty(), k2.items.den().linear) matches Some(c) && 0 <= at.0
        < c) by {
        reveal(is_item);
    }
    lemma_position_stored(
        made,
        (entry(st.units[u2]), exit(st.units[u2])),
        st.args,
        at,
        read_place(v),
    );
}

/// The reader's side: the address of the port's cell in the memory where the reader starts.
proof fn lemma_loaded_point(
    dx: DeploymentData,
    r: Run,
    kn: (nat, int),
    block: (SentBlock, Batch),
    us: ((int, int), (int, int)),
    pt: Point,
    x: StepPlace,
)
    requires
        write_known(dx, r, kn, block, us, pt, x),
    ensures
        ({
            let (st, q, (u, p)) = (r.invocations[kn.1], r.invocations[kn.1].plan as int, us.0);
            let v = unit_data(dx, q, u).0.inputs@[p].view.den();
            eval_affine(entry(st.units[u]), st.args, pt, v.cells[0].offset) == Some(
                cell_place(read_place(v), stored_at(dx, r, kn, block, us, pt, x)),
            )
        }),
{
    let ((u, p), (u2, o), st, q) = (
        us.0,
        us.1,
        r.invocations[kn.1],
        r.invocations[kn.1].plan as int,
    );
    let (v, b) = (unit_data(dx, q, u).0.inputs@[p].view.den(), unit_data(dx, q, u).1);
    lemma_known_write(dx, r, kn, block, us, pt, x);
    lemma_known_place(dx, r, kn, block, us, pt, x);
    lemma_rows_numbers(
        unit_data(dx, q, u2).0.outputs@[o].view.den(),
        v,
        block_of(b.inputs@[p].index.den()),
    );
    let place = place_at(b, p, pt);
    reveal(stored_at);
    lemma_read_addr(
        entry(st.units[u]),
        st.args,
        v,
        pt,
        page_at(block.0, x.store_index, place, pt),
        row_at(block.1, place, pt),
    );
}

/// The token's row and the element of the place that the read's point names.
proof fn lemma_stored_parts(
    dx: DeploymentData,
    r: Run,
    kn: (nat, int),
    block: (SentBlock, Batch),
    us: ((int, int), (int, int)),
    pt: Point,
    x: StepPlace,
)
    ensures
        stored_at(dx, r, kn, block, us, pt, x).0 == row_at(
            block.1,
            place_at(unit_data(dx, r.invocations[kn.1].plan as int, us.0.0).1, us.0.1, pt),
            pt,
        ),
        stored_at(dx, r, kn, block, us, pt, x).1 == pt[2],
{
    reveal(stored_at);
}

/// The port's view and the output's: one cell each, of one buffer and one type.
proof fn lemma_known_cells(
    dx: DeploymentData,
    r: Run,
    kn: (nat, int),
    block: (SentBlock, Batch),
    us: ((int, int), (int, int)),
    pt: Point,
    x: StepPlace,
)
    requires
        write_known(dx, r, kn, block, us, pt, x),
    ensures
        ({
            let (q, ((u, p), (u2, o))) = (r.invocations[kn.1].plan as int, us);
            let (w, v) = (
                unit_data(dx, q, u2).0.outputs@[o].view.den(),
                unit_data(dx, q, u).0.inputs@[p].view.den(),
            );
            &&& v.cells.len() == 1 && w.write_units[0].buffer == v.cells[0].buffer
                && w.write_units[0].dtype == v.cells[0].dtype
        }),
{
    let (q, ((u, p), (u2, o))) = (r.invocations[kn.1].plan as int, us);
    lemma_known_write(dx, r, kn, block, us, pt, x);
    lemma_rows_numbers(
        unit_data(dx, q, u2).0.outputs@[o].view.den(),
        unit_data(dx, q, u).0.inputs@[p].view.den(),
        block_of(unit_data(dx, q, u).1.inputs@[p].index.den()),
    );
}

/// The output's cell where the writer ends and the port's where the reader starts have one
/// address.
proof fn lemma_same_addr(
    dx: DeploymentData,
    r: Run,
    kn: (nat, int),
    block: (SentBlock, Batch),
    us: ((int, int), (int, int)),
    pt: Point,
    x: StepPlace,
)
    requires
        write_known(dx, r, kn, block, us, pt, x),
    ensures
        ({
            let (st, q, (u2, o)) = (r.invocations[kn.1], r.invocations[kn.1].plan as int, us.1);
            let (w, v) = (
                unit_data(dx, q, u2).0.outputs@[o].view.den(),
                unit_data(dx, q, us.0.0).0.inputs@[us.0.1].view.den(),
            );
            let (m, m2) = (entry(st.units[us.0.0]), exit(st.units[u2]));
            let p2 = packed_point(packed_positions(w), stored_at(dx, r, kn, block, us, pt, x));
            &&& cell_addr(m, st.args, pt, v.cells[0]) is Some && cell_addr(
                m2,
                st.args,
                p2,
                w.write_units[0],
            ) == cell_addr(m, st.args, pt, v.cells[0])
        }),
{
    let ((u, p), (u2, o), st, q) = (
        us.0,
        us.1,
        r.invocations[kn.1],
        r.invocations[kn.1].plan as int,
    );
    let (w, v) = (
        unit_data(dx, q, u2).0.outputs@[o].view.den(),
        unit_data(dx, q, u).0.inputs@[p].view.den(),
    );
    let at = stored_at(dx, r, kn, block, us, pt, x);
    lemma_known_cells(dx, r, kn, block, us, pt, x);
    lemma_stored_point(dx, r, kn, block, us, pt, x);
    lemma_loaded_point(dx, r, kn, block, us, pt, x);
    lemma_one_offset(
        (entry(st.units[u]), exit(st.units[u2])),
        st.args,
        (v, w),
        (pt, packed_point(packed_positions(w), at)),
        cell_place(read_place(v), at),
    );
}

/// The point of the output that the writer stores: its six coordinates, its token's row and its
/// element.
proof fn lemma_point_parts(
    dx: DeploymentData,
    r: Run,
    kn: (nat, int),
    block: (SentBlock, Batch),
    us: ((int, int), (int, int)),
    pt: Point,
    x: StepPlace,
)
    requires
        write_known(dx, r, kn, block, us, pt, x),
    ensures
        ({
            let (q, (u2, o)) = (r.invocations[kn.1].plan as int, us.1);
            let w = unit_data(dx, q, u2).0.outputs@[o].view.den();
            let p2 = packed_point(packed_positions(w), stored_at(dx, r, kn, block, us, pt, x));
            &&& p2.len() == 6 && p2[0] == row_at(
                block.1,
                place_at(unit_data(dx, q, us.0.0).1, us.0.1, pt),
                pt,
            ) && p2[2] == pt[2]
        }),
{
    lemma_stored_parts(dx, r, kn, block, us, pt, x);
}

/// The write's point and the read's have one address, the output's where the writer ends and the
/// port's where the reader starts.
proof fn lemma_one_address(
    dx: DeploymentData,
    r: Run,
    kn: (nat, int),
    block: (SentBlock, Batch),
    us: ((int, int), (int, int)),
    pt: Point,
    x: StepPlace,
) -> (p2: Point)
    requires
        write_known(dx, r, kn, block, us, pt, x),
    ensures
        ({
            let (st, q, (u2, o)) = (r.invocations[kn.1], r.invocations[kn.1].plan as int, us.1);
            let (w, v) = (
                unit_data(dx, q, u2).0.outputs@[o].view.den(),
                unit_data(dx, q, us.0.0).0.inputs@[us.0.1].view.den(),
            );
            let (m, m2) = (entry(st.units[us.0.0]), exit(st.units[u2]));
            &&& p2.len() == 6 && p2[0] == row_at(
                block.1,
                place_at(unit_data(dx, q, us.0.0).1, us.0.1, pt),
                pt,
            ) && p2[2] == pt[2] && point_ok(m2, st.args, w, p2)
            &&& v.cells.len() == 1 && w.write_units.len() == 1 && v.cells[0].dtype
                == w.write_units[0].dtype
            &&& cell_addr(m, st.args, pt, v.cells[0]) is Some && cell_addr(
                m2,
                st.args,
                p2,
                w.write_units[0],
            ) == cell_addr(m, st.args, pt, v.cells[0])
        }),
{
    let (q, (u2, o)) = (r.invocations[kn.1].plan as int, us.1);
    let w = unit_data(dx, q, u2).0.outputs@[o].view.den();
    let p2 = packed_point(packed_positions(w), stored_at(dx, r, kn, block, us, pt, x));
    lemma_known_cells(dx, r, kn, block, us, pt, x);
    lemma_stored_point(dx, r, kn, block, us, pt, x);
    lemma_point_parts(dx, r, kn, block, us, pt, x);
    lemma_same_addr(dx, r, kn, block, us, pt, x);
    p2
}

/// A packed output stores in the same cells by which it is read.
proof fn lemma_cells_stored(f: FrameData, k: ContractData, b: BindingData, o: int, len: u64)
    requires
        exists|pre: Seq<AssertData>| #[trigger] out_is_packed(f, k, b, o, len, pre),
    ensures
        k.outputs@[o].view.den().cells == k.outputs@[o].view.den().write_units,
{
    reveal(out_is_packed);
    reveal(out_packed);
    reveal(PackedWriteForm::ok);
}

/// The units between the writer and the reader store no byte of the output's cell, at any of its
/// points: what each unit stores lies in its write views, which do not overlap the output in any
/// memory.
proof fn lemma_untouched(
    dx: DeploymentData,
    r: Run,
    kn: (nat, int),
    us: (int, int),
    o: (ViewData, TargetData),
    pt: Point,
)
    requires
        input_bounds_ok(dx) && unfinished_physical(dx.den(), r, kn.0) && 0 <= kn.1 <= kn.0 && 0
            <= r.invocations[kn.1].plan < dx.plans@.len(),
        0 <= us.0 < us.1 < dx.plans@[r.invocations[kn.1].plan as int].units@.len(),
        units_disjoint(dx, r.invocations[kn.1].plan as int, us.0 + 1, us.1, o.0, o.1),
        point_ok(exit(r.invocations[kn.1].units[us.0]), r.invocations[kn.1].args, o.0.den(), pt),
        o.0.den().write_units.len() == 1 && o.0.den().cells == o.0.den().write_units,
    ensures
        untouched(
            r.invocations[kn.1],
            us,
            cell_bytes(
                exit(r.invocations[kn.1].units[us.0]),
                r.invocations[kn.1].args,
                pt,
                o.0.den().write_units[0],
            ),
        ),
{
    let (st, q, d) = (r.invocations[kn.1], r.invocations[kn.1].plan as int, dx.den());
    let (m, args, a) = (
        exit(st.units[us.0]),
        st.args,
        MemAssert::Stores { view: o.0.den(), target: o.1.den() },
    );
    let bytes = cell_bytes(m, args, pt, o.0.den().write_units[0]);
    lemma_args_given(dx, r, kn);
    assert(bytes.subset_of(footprint(m, args, a))) by {
        assert(o.0.den().cells[0] == o.0.den().write_units[0]);
        assert forall|x: Addr| #[trigger] bytes.contains(x) implies footprint(m, args, a).contains(
            x,
        ) by {
            assert(cells_bytes(m, args, pt, o.0.den().cells).contains(x));
            assert(in_box(args, pt, o.0.den().rank, o.0.den().bounds));
        }
    }
    assert forall|v: int, j: int| us.0 < v < us.1 && 0 <= j < st.units[v].events.len() implies (
    #[trigger] st.units[v].events[j]).stores.disjoint(bytes) by {
        lemma_event_stores(dx, r, kn, (v, j));
        lemma_unit_starts(dx, r, kn, v);
        let (k, b) = unit_data(dx, q, v);
        assert(event_misses(dx.plans@[q].frame, unit_contract(dx, q, v).events@[j], o.0, o.1)) by {
            reveal(units_disjoint);
        }
        lemma_event_misses(d, q as nat, args, dx.plans@[q].frame, k.events@[j], o.0, o.1);
        assert(ints_hold(k.events@[j].den().int_pre, st.units[v].events[j].m0, args));
        assert(views_write_bytes(
            st.units[v].events[j].m0,
            args,
            k.events@[j].den().writes,
        ).disjoint(footprint(m, args, a)));
    }
    reveal(untouched);
}

/// An event of a finished record ran under its integer facts and stored only in its write views.
proof fn lemma_event_stores(dx: DeploymentData, r: Run, kn: (nat, int), at: (int, int))
    requires
        input_bounds_ok(dx) && unfinished_physical(dx.den(), r, kn.0) && 0 <= kn.1 <= kn.0 && 0
            <= r.invocations[kn.1].plan < dx.plans@.len(),
        0 <= at.0 < dx.plans@[r.invocations[kn.1].plan as int].units@.len() && 0 <= at.1
            < r.invocations[kn.1].units[at.0].events.len(),
    ensures
        ({
            let (st, q) = (r.invocations[kn.1], r.invocations[kn.1].plan as int);
            let (k, se) = (unit_data(dx, q, at.0).0, st.units[at.0].events[at.1]);
            &&& at.1 < k.events@.len() && dx.den().plans[q].frame == dx.plans@[q].frame.den()
            &&& ints_hold(k.events@[at.1].den().int_pre, se.m0, st.args) && se.stores.subset_of(
                views_write_bytes(se.m0, st.args, k.events@[at.1].den().writes),
            )
        }),
{
    let (st, q, d) = (r.invocations[kn.1], r.invocations[kn.1].plan as int, dx.den());
    let k = unit_data(dx, q, at.0).0;
    lemma_unit_starts(dx, r, kn, at.0);
    lemma_bounds_unit(dx, q, at.0);
    lemma_unit(dx, q, at.0);
    lemma_finished_invocations(d, r, kn.0);
    assert(invocation_physical(d, st));
    reveal(invocation_physical);
    assert(invocation_args_ok(d, st));
    assert(k.den().events.len() == k.events@.len()) by {
        reveal(ContractData::den);
    }
    assert(st.units[at.0].events.len() == contract_of(d, st.plan, at.0).events.len());
    assert(k.den().events[at.1] == k.events@[at.1].den()) by {
        reveal(ContractData::den);
    }
    assert(event_ok(
        contract_of(d, st.plan, at.0).events[at.1],
        st.args,
        st.units[at.0].events[at.1],
    ));
}

/// The port of the reader's unit, in the core's terms.
proof fn lemma_port_said(dx: DeploymentData, r: Run, kn: (nat, int), u: int, p: int)
    requires
        input_bounds_ok(dx) && unfinished_physical(dx.den(), r, kn.0) && 0 <= kn.1 <= kn.0 && 0
            <= r.invocations[kn.1].plan < dx.plans@.len(),
        0 <= u < dx.plans@[r.invocations[kn.1].plan as int].units@.len(),
        0 <= p < unit_data(dx, r.invocations[kn.1].plan as int, u).0.inputs@.len() && p < unit_data(
            dx,
            r.invocations[kn.1].plan as int,
            u,
        ).1.inputs@.len(),
    ensures
        ({
            let (plan, (k, b)) = (
                r.invocations[kn.1].plan,
                unit_data(dx, r.invocations[kn.1].plan as int, u),
            );
            &&& contract_of(dx.den(), plan, u).inputs[p].view == k.inputs@[p].view.den()
            &&& plan_unit(dx.den(), plan, u).binding.inputs[p] == b.inputs@[p].den()
        }),
{
    lemma_unit_starts(dx, r, kn, u);
    reveal(ContractData::den);
}

/// The output of the writer's unit, in the core's terms.
proof fn lemma_output_said(dx: DeploymentData, r: Run, kn: (nat, int), u: int, o: int)
    requires
        input_bounds_ok(dx) && unfinished_physical(dx.den(), r, kn.0) && 0 <= kn.1 <= kn.0 && 0
            <= r.invocations[kn.1].plan < dx.plans@.len(),
        0 <= u < dx.plans@[r.invocations[kn.1].plan as int].units@.len(),
        0 <= o < unit_data(dx, r.invocations[kn.1].plan as int, u).0.outputs@.len() && o
            < unit_data(dx, r.invocations[kn.1].plan as int, u).1.outputs@.len(),
    ensures
        ({
            let (plan, (k, b)) = (
                r.invocations[kn.1].plan,
                unit_data(dx, r.invocations[kn.1].plan as int, u),
            );
            &&& o < contract_of(dx.den(), plan, u).outputs.len() && contract_of(
                dx.den(),
                plan,
                u,
            ).outputs[o].view == k.outputs@[o].view.den()
            &&& plan_unit(dx.den(), plan, u).binding.outputs[o] == b.outputs@[o].den()
        }),
{
    lemma_unit_starts(dx, r, kn, u);
    reveal(ContractData::den);
}

/// The unit that computes the value: the writer or an earlier one.
proof fn lemma_made(
    dx: DeploymentData,
    r: Run,
    kn: (nat, int),
    block: (SentBlock, Batch),
    us: ((int, int), (int, int)),
    pt: Point,
    x: StepPlace,
) -> (c: int)
    requires
        write_known(dx, r, kn, block, us, pt, x),
    ensures
        ({
            let (st, d) = (r.invocations[kn.1], dx.den());
            let node = unit_data(dx, st.plan as int, us.0.0).1.inputs@[us.0.1].node.den();
            0 <= c <= us.1.0 && defines(
                contract_of(d, st.plan, c),
                plan_unit(d, st.plan, c).binding,
                st.units[c],
                st.names,
                ValueId { step: x.step, node },
            )
        }),
{
    let (st, q) = (r.invocations[kn.1], r.invocations[kn.1].plan as int);
    let (k, b) = unit_data(dx, q, us.0.0);
    let t = b.inputs@[us.0.1];
    let row = row_at(block.1, place_at(b, us.0.1, pt), pt);
    lemma_known_write(dx, r, kn, block, us, pt, x);
    lemma_known_place(dx, r, kn, block, us, pt, x);
    lemma_known_names(dx, r, kn, block, us, pt, x);
    assert(write_found(dx, q, block.0.table_places.cells@[x.store_index].at, us.1, us.0)) by {
        reveal(write_known);
    }
    let c = lemma_maker(dx, q, block.0.table_places.cells@[x.store_index].at, us.1, us.0);
    let (k1, b1) = unit_data(dx, q, c.0);
    lemma_unit_starts(dx, r, kn, c.0);
    let k2 = unit_data(dx, q, us.1.0).0;
    assert(k1.items.den() == k2.items.den()) by {
        reveal(computes_node);
    }
    assert(is_item(k1, st.args, row)) by {
        reveal(is_item);
    }
    lemma_row_item(entry(st.units[c.0]), st.args, k1, row);
    lemma_computed(st.units[c.0], st.names, (k1, b1, c.1), t, k2.items.den(), (row, x.step));
    c.0
}

/// The output's point `of.1`, where its unit ends, and the port's point `of.0`, where its unit
/// starts, name one element of one value. `ns` holds the output's name and the port's; the node is
/// the port's.
#[verifier::opaque]
spec fn named_as_one(
    ms: (Mem, Mem),
    args: Args,
    names: Names,
    ns: (TargetName, TargetName),
    of: (Point, Point),
    step: StepId,
) -> bool {
    let id = ValueId { step, node: ns.1.node };
    target_id(ms.0, args, names, ns.0, of.1) == Some((id, of.0[2])) && target_id(
        ms.1,
        args,
        names,
        ns.1,
        of.0,
    ) == Some((id, of.0[2]))
}

/// The output's point and the port's name one element of one value.
proof fn lemma_names_said(
    dx: DeploymentData,
    r: Run,
    kn: (nat, int),
    block: (SentBlock, Batch),
    us: ((int, int), (int, int)),
    of: (Point, Point),
    x: StepPlace,
)
    requires
        write_known(dx, r, kn, block, us, of.0, x),
        of.1.len() == 6 && of.1[0] == row_at(
            block.1,
            place_at(unit_data(dx, r.invocations[kn.1].plan as int, us.0.0).1, us.0.1, of.0),
            of.0,
        ) && of.1[2] == of.0[2],
    ensures
        ({
            let (st, q) = (r.invocations[kn.1], r.invocations[kn.1].plan as int);
            let (t, t2) = (
                unit_data(dx, q, us.0.0).1.inputs@[us.0.1],
                unit_data(dx, q, us.1.0).1.outputs@[us.1.1],
            );
            named_as_one(
                (exit(st.units[us.1.0]), entry(st.units[us.0.0])),
                st.args,
                st.names,
                (t2.den(), t.den()),
                of,
                x.step,
            )
        }),
{
    let (st, q, (pt, p2)) = (r.invocations[kn.1], r.invocations[kn.1].plan as int, of);
    let (b, b2) = (unit_data(dx, q, us.0.0).1, unit_data(dx, q, us.1.0).1);
    let place = place_at(b, us.0.1, pt);
    lemma_known_write(dx, r, kn, block, us, pt, x);
    lemma_known_place(dx, r, kn, block, us, pt, x);
    lemma_known_names(dx, r, kn, block, us, pt, x);
    lemma_named_alike(b2, us.1.1, b.inputs@[us.0.1]);
    lemma_one_value(
        st.names,
        b2,
        us.1.1,
        b.inputs@[us.0.1],
        (p2, pt),
        (row_at(block.1, place, pt), pt[3], place),
        x.step,
    );
    reveal(named_as_one);
}

/// The part of `written_there` about addresses.
#[verifier::opaque]
spec fn cells_said(
    d: Deployment,
    st: PlanInvocation,
    on: (int, int),
    pt: Point,
    by: (int, int),
    p2: Point,
) -> bool {
    let (m, m2, args) = (entry(st.units[on.0]), exit(st.units[by.0]), st.args);
    let (v, w) = (
        contract_of(d, st.plan, on.0).inputs[on.1].view,
        contract_of(d, st.plan, by.0).outputs[by.1].view,
    );
    &&& point_ok(m2, args, w, p2)
    &&& v.cells.len() == 1 && w.write_units.len() == 1 && v.cells[0].dtype == w.write_units[0].dtype
    &&& cell_addr(m, args, pt, v.cells[0]) is Some && cell_addr(m2, args, p2, w.write_units[0])
        == cell_addr(m, args, pt, v.cells[0])
}

/// The part about names.
#[verifier::opaque]
spec fn names_said(
    d: Deployment,
    st: PlanInvocation,
    on: (int, int),
    pt: Point,
    step: StepId,
    by: (int, int),
    p2: Point,
) -> bool {
    let (t, t2) = (
        plan_unit(d, st.plan, on.0).binding.inputs[on.1],
        plan_unit(d, st.plan, by.0).binding.outputs[by.1],
    );
    named_as_one(
        (exit(st.units[by.0]), entry(st.units[on.0])),
        st.args,
        st.names,
        (t2, t),
        (pt, p2),
        step,
    )
}

/// The part about the unit that computes the value.
#[verifier::opaque]
spec fn maker_said(
    d: Deployment,
    st: PlanInvocation,
    on: (int, int),
    step: StepId,
    c: int,
) -> bool {
    defines(
        contract_of(d, st.plan, c),
        plan_unit(d, st.plan, c).binding,
        st.units[c],
        st.names,
        ValueId { step, node: plan_unit(d, st.plan, on.0).binding.inputs[on.1].node },
    )
}

/// The part about the units between the two.
#[verifier::opaque]
spec fn units_between_said(
    d: Deployment,
    st: PlanInvocation,
    on: (int, int),
    by: (int, int),
    p2: Point,
) -> bool {
    untouched(
        st,
        (by.0, on.0),
        cell_bytes(
            exit(st.units[by.0]),
            st.args,
            p2,
            contract_of(d, st.plan, by.0).outputs[by.1].view.write_units[0],
        ),
    )
}

/// The four parts together give `written_there`.
proof fn lemma_said(
    d: Deployment,
    st: PlanInvocation,
    on: (int, int),
    pt: Point,
    step: StepId,
    y: StepWrite,
)
    requires
        0 <= y.computing_unit <= y.unit < on.0 && 0 <= y.out < contract_of(
            d,
            st.plan,
            y.unit,
        ).outputs.len(),
        cells_said(d, st, on, pt, (y.unit, y.out), y.point) && names_said(
            d,
            st,
            on,
            pt,
            step,
            (y.unit, y.out),
            y.point,
        ) && maker_said(d, st, on, step, y.computing_unit),
        units_between_said(d, st, on, (y.unit, y.out), y.point),
    ensures
        written_there(d, st, on, pt, step, y),
{
    reveal(written_there);
    reveal(cells_said);
    reveal(names_said);
    reveal(named_as_one);
    reveal(maker_said);
    reveal(units_between_said);
}

/// The reader's port and the writer's output, in the core's terms.
proof fn lemma_pair_said(
    dx: DeploymentData,
    r: Run,
    kn: (nat, int),
    block: (SentBlock, Batch),
    us: ((int, int), (int, int)),
    pt: Point,
    x: StepPlace,
)
    requires
        write_known(dx, r, kn, block, us, pt, x),
    ensures
        ({
            let (d, plan, ((u, p), (u2, o))) = (dx.den(), r.invocations[kn.1].plan, us);
            let ((k, b), (k2, b2)) = (
                unit_data(dx, plan as int, u),
                unit_data(dx, plan as int, u2),
            );
            &&& 0 <= u2 < u && 0 <= o < contract_of(d, plan, u2).outputs.len()
            &&& contract_of(d, plan, u).inputs[p].view == k.inputs@[p].view.den() && plan_unit(
                d,
                plan,
                u,
            ).binding.inputs[p] == b.inputs@[p].den()
            &&& contract_of(d, plan, u2).outputs[o].view == k2.outputs@[o].view.den() && plan_unit(
                d,
                plan,
                u2,
            ).binding.outputs[o] == b2.outputs@[o].den()
        }),
{
    let (q, ((u, p), (u2, o))) = (r.invocations[kn.1].plan as int, us);
    lemma_known_write(dx, r, kn, block, us, pt, x);
    lemma_named_alike(unit_data(dx, q, u2).1, o, unit_data(dx, q, u).1.inputs@[p]);
    lemma_port_said(dx, r, kn, u, p);
    lemma_output_said(dx, r, kn, u2, o);
}

/// The output's point, with the part about addresses.
proof fn lemma_cells_said(
    dx: DeploymentData,
    r: Run,
    kn: (nat, int),
    block: (SentBlock, Batch),
    us: ((int, int), (int, int)),
    pt: Point,
    x: StepPlace,
) -> (p2: Point)
    requires
        write_known(dx, r, kn, block, us, pt, x),
    ensures
        cells_said(dx.den(), r.invocations[kn.1], us.0, pt, us.1, p2),
        p2.len() == 6 && p2[0] == row_at(
            block.1,
            place_at(unit_data(dx, r.invocations[kn.1].plan as int, us.0.0).1, us.0.1, pt),
            pt,
        ) && p2[2] == pt[2],
{
    let p2 = lemma_one_address(dx, r, kn, block, us, pt, x);
    lemma_pair_said(dx, r, kn, block, us, pt, x);
    reveal(cells_said);
    p2
}

/// The part about names, at that point.
proof fn lemma_targets_said(
    dx: DeploymentData,
    r: Run,
    kn: (nat, int),
    block: (SentBlock, Batch),
    us: ((int, int), (int, int)),
    of: (Point, Point),
    x: StepPlace,
)
    requires
        write_known(dx, r, kn, block, us, of.0, x),
        of.1.len() == 6 && of.1[0] == row_at(
            block.1,
            place_at(unit_data(dx, r.invocations[kn.1].plan as int, us.0.0).1, us.0.1, of.0),
            of.0,
        ) && of.1[2] == of.0[2],
    ensures
        names_said(dx.den(), r.invocations[kn.1], us.0, of.0, x.step, us.1, of.1),
{
    lemma_names_said(dx, r, kn, block, us, of, x);
    lemma_pair_said(dx, r, kn, block, us, of.0, x);
    reveal(names_said);
}

/// The unit that computes the value, with the part about it.
proof fn lemma_maker_said(
    dx: DeploymentData,
    r: Run,
    kn: (nat, int),
    block: (SentBlock, Batch),
    us: ((int, int), (int, int)),
    pt: Point,
    x: StepPlace,
) -> (c: int)
    requires
        write_known(dx, r, kn, block, us, pt, x),
    ensures
        0 <= c <= us.1.0 && maker_said(dx.den(), r.invocations[kn.1], us.0, x.step, c),
{
    let c = lemma_made(dx, r, kn, block, us, pt, x);
    lemma_pair_said(dx, r, kn, block, us, pt, x);
    reveal(maker_said);
    c
}

/// The part about the units between the two, at the output's point.
proof fn lemma_units_between_said(
    dx: DeploymentData,
    r: Run,
    kn: (nat, int),
    block: (SentBlock, Batch),
    us: ((int, int), (int, int)),
    of: (Point, Point),
    x: StepPlace,
)
    requires
        write_known(dx, r, kn, block, us, of.0, x) && cells_said(
            dx.den(),
            r.invocations[kn.1],
            us.0,
            of.0,
            us.1,
            of.1,
        ),
    ensures
        units_between_said(dx.den(), r.invocations[kn.1], us.0, us.1, of.1),
{
    let (st, q, ((u, p), (u2, o))) = (r.invocations[kn.1], r.invocations[kn.1].plan as int, us);
    let ((k2, b2), v) = (unit_data(dx, q, u2), unit_data(dx, q, u).0.inputs@[p].view.den());
    lemma_pair_said(dx, r, kn, block, us, of.0, x);
    assert(point_ok(exit(st.units[u2]), st.args, k2.outputs@[o].view.den(), of.1)
        && k2.outputs@[o].view.den().write_units.len() == 1) by {
        reveal(cells_said);
    }
    lemma_known_write(dx, r, kn, block, us, of.0, x);
    lemma_cells_stored(dx.plans@[q].frame, k2, b2, o, v.bounds[2].constant as u64);
    lemma_untouched(dx, r, kn, (u2, u), (k2.outputs@[o].view, b2.outputs@[o]), of.1);
    reveal(units_between_said);
}

/// `lemma_written_there`, from what is known from verified startup and the record.
proof fn lemma_known_there(
    dx: DeploymentData,
    r: Run,
    kn: (nat, int),
    block: (SentBlock, Batch),
    us: ((int, int), (int, int)),
    pt: Point,
    x: StepPlace,
) -> (y: StepWrite)
    requires
        write_known(dx, r, kn, block, us, pt, x),
    ensures
        written_there(dx.den(), r.invocations[kn.1], us.0, pt, x.step, y),
{
    let p2 = lemma_cells_said(dx, r, kn, block, us, pt, x);
    let c = lemma_maker_said(dx, r, kn, block, us, pt, x);
    lemma_targets_said(dx, r, kn, block, us, (pt, p2), x);
    lemma_units_between_said(dx, r, kn, block, us, (pt, p2), x);
    lemma_pair_said(dx, r, kn, block, us, pt, x);
    let y = StepWrite { unit: us.1.0, out: us.1.1, computing_unit: c, point: p2 };
    lemma_said(dx.den(), r.invocations[kn.1], us.0, pt, x.step, y);
    y
}

/// **The write of a new position**: the unit that verified startup found stores the element that
/// the port loads at `pt`.
pub proof fn lemma_written_there(
    dx: DeploymentData,
    r: Run,
    kn: (nat, int),
    block: (SentBlock, Batch),
    us: ((int, int), (int, int)),
    pt: Point,
    x: StepPlace,
) -> (y: StepWrite)
    requires
        input_bounds_ok(dx) && unfinished_physical(dx.den(), r, kn.0),
        0 <= kn.1 <= kn.0 && rows_read(dx, r, kn.1, block.0, block.1),
        0 <= r.invocations[kn.1].plan < dx.plans@.len(),
        0 <= x.store_index < block.0.table_places.cells@.len() && write_found(
            dx,
            r.invocations[kn.1].plan as int,
            block.0.table_places.cells@[x.store_index].at,
            us.1,
            us.0,
        ),
        by_blocks(
            unit_data(dx, r.invocations[kn.1].plan as int, us.0.0).1.inputs@[us.0.1].index.den(),
        ),
        new_place(dx, r.invocations[kn.1], block.0, block.1, us, pt, x),
    ensures
        written_there(dx.den(), r.invocations[kn.1], us.0, pt, x.step, y),
{
    assert(write_known(dx, r, kn, block, us, pt, x)) by {
        reveal(write_known);
    }
    lemma_known_there(dx, r, kn, block, us, pt, x)
}

/// Item `row` is one of the unit's items, by the value of their count.
proof fn lemma_row_item(m: Mem, args: Args, k: ContractData, row: int)
    requires
        is_item(k, args, row),
    ensures
        0 <= row < item_count(m, args, k.den()),
{
    reveal(is_item);
    assert(k.den().items == k.items.den()) by {
        reveal(ContractData::den);
    }
    lemma_no_words(m, args, Seq::empty(), k.items.den().linear);
    assert(k.items.den() == Affine { linear: k.items.den().linear, words: k.items.den().words }
        && k.items.den().words =~= Seq::empty());
}

} // verus!
