//! **`words_held` of the finished records** (`lemma_words_held`): when a unit of a finished record
//! of tokens starts, memory holds the words that its names read, as the record's batch has them.
//!
//! The premises about the record (`rows_read`) are those of the cache slots
//! (`cache_slots::lemma_slots_checked`): the block passed the record check, it stays in the inbox
//! at every event (`block_everywhere`), and each device's upload staged it (`parts_arrive`, a named
//! fact of the staging slots). The premise about the plan is `names_words`, checked when the
//! session opens: a name reads the inbox, or a device block whose upload comes before the unit.
//!
//! Nothing is said of a record in flight, or of one that failed half way: their units may not have
//! run.
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, dead_code))]
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::staged_copy::StagedCopy;
#[cfg(verus_keep_ghost)]
use super::groups_held::of_group;
#[cfg(verus_keep_ghost)]
use super::items::olds_counted;
#[cfg(verus_keep_ghost)]
use super::join::{lemma_picks_named, names_world, picked, picks_named, unit_at, words_held, NamedRun};
#[cfg(verus_keep_ghost)]
use super::own_tokens::{lemma_port_back, lemma_said_blocks};
#[cfg(verus_keep_ghost)]
use super::pieces::of_piece;
#[cfg(verus_keep_ghost)]
use super::moved_pins::lemma_moved_index;
#[cfg(verus_keep_ghost)]
use super::pins::{
    lemma_param_range, lemma_pin_blocks, lemma_pin_of_batch_token, members_form, pin_form,
};
#[cfg(verus_keep_ghost)]
use super::plan_takes::lemma_unit;
#[cfg(verus_keep_ghost)]
use super::windows::{first_token, pin_at, pins_held, batched_request_pinned, NamedUnit};
#[cfg(verus_keep_ghost)]
use super::words::*;
#[cfg(verus_keep_ghost)]
use super::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::batch::BatchEntry;
#[cfg(verus_keep_ghost)]
use crate::session::cache_slots::{block_everywhere, lemma_part_copied, parts_arrive};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::{
    cell_facts::{lemma_cells_copied, lemma_parts_inside, tables_in},
    params_are,
    page_words::{table_word, table_words},
    record_cells::{cells_at, cells_say, slot_words_say, words_say, CellTables, BatchPages},
    record_check::{
        block_cells_say, block_checked, block_in, params_counted, part_in_memory, InboxPart,
    },
    record_exits::{lemma_picked_word, picked_index},
    record_feed::{feed_at, feed_say, lemma_feed_port, feeding_step_of, FeedAt, FeedGiven},
    record_open::{part_copy, part_of, places_opened, stands_before, within_copy},
    written::{
        cells::cells_of,
        placed_words::{
            block_words, cells_place, feed_in, lemma_cells_placed, lemma_placed_table,
            lemma_table_copied,
        },
    },
    record_open_feed::{feed_opened, feed_port, feed_read, covers_tokens, table_before},
    record_picks::{picks_match, PicksAt},
    rows_param::param_term,
};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::card_rows::{
    has_tokens,
    unit::{unit_as_step, unit_said},
    CardTokens,
};
#[cfg(verus_keep_ghost)]
use coral_plan_units::{
    key_ranges::range_key,
    key_forms::{by_blocks, from_token_word, is_const, members_of},
    paged_read::{lemma_no_words, lemma_param_at, scaled_param, TableAt},
    read_points::{lemma_held_params, lemma_read_held, ReadForm},
};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::asserts_den;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::inside::lemma_frame_params;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::EventData;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::{ints_hold, Port};
#[cfg(verus_keep_ghost)]
use coral_collections::ragged::Ragged;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::bounds::{input_bounds_ok, lemma_bounds_unit, unit_in_range};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::{BindingData, ContractData, DeploymentData, FrameData, PlanData};
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::WordKindData;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::entry;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::CodecEnv;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::unfinished_run::unfinished_physical;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::unfinished_run::lemma_finished_invocations;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::invocation_physical;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{invocation_args_ok, invocation_shape_ok};
use coral_runtime_table_checks::staged_facts::record_check::{InvocationCheckInputs, InvocationPlaces};
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// A record's block as it was sent, with what the record check concluded about it and the places of
/// its plan's tables.
pub ghost struct SentBlock {
    /// Where the plan's tables are.
    pub table_places: InvocationPlaces,
    /// The bytes.
    pub block: Seq<u8>,
    /// What the block was checked for.
    pub made: InvocationCheckInputs,
}

/// **Record `n`, of the batch tokens `bt`, has its block `s` in memory.** The plan's places and
/// names are as verified startup checked them. The block passed the record check for this batch
/// under the record's own parameters, is in the inbox at every event, and was uploaded to each
/// device. Nothing is said of the feed table, which neither the row tables nor the pick table need.
#[verifier::opaque]
pub open spec fn rows_read(dx: DeploymentData, r: Run, n: int, s: SentBlock, bt: Batch) -> bool {
    let q = r.invocations[n].plan as int;
    &&& places_opened(dx, q, s.table_places) && names_words(dx, q, s.table_places)
    &&& block_checked(s.block, s.made) && params_are(s.made.params, r.invocations[n].args)
    &&& s.made.parts == s.table_places.parts@ && s.made.cells == s.table_places.cells@
        && s.made.picks == s.table_places.picks && s.made.requests_param
        == s.table_places.requests_param
    &&& s.made.batch == Some(bt)
    &&& block_everywhere(r, n, s.table_places.parts@, s.block) && parts_arrive(
        dx,
        r,
        n,
        s.table_places.parts@,
        s.block,
    )
}

/// `rows_read`, and that the record check compared the plan's own feed table and its own tables of
/// auxiliary inputs and groups.
#[verifier::opaque]
pub open spec fn block_read(dx: DeploymentData, r: Run, n: int, s: SentBlock, bt: Batch) -> bool {
    rows_read(dx, r, n, s, bt) && s.made.feed == s.table_places.feed && s.made.aux_inputs
        == s.table_places.aux_inputs
}

/// What the block says of the memory where unit `u` starts: the inbox holds the batch's pick table.
proof fn lemma_block_tables(dx: DeploymentData, r: Run, n: int, s: SentBlock, bt: Batch, u: int)
    requires
        rows_read(dx, r, n, s, bt),
        0 <= u < r.invocations[n].units.len(),
        0 < r.invocations[n].units[u].events.len(),
    ensures
        s.table_places.picks matches Some(t) ==> (table_words(
            entry(r.invocations[n].units[u]),
            r.invocations[n].args,
            t.at,
            t.kind,
            t.entries as nat,
        ) matches Some(ws) && picks_match(ws, bt)),
{
    reveal(rows_read);
    reveal(block_everywhere);
    reveal(block_checked);
    let (m, args, parts) = (entry(r.invocations[n].units[u]), r.invocations[n].args, s.made.parts);
    assert(block_in(r.invocations[n].units[u].events[0].m0, args, parts, s.block));
    lemma_parts_inside(parts, s.block.len() as int);
    if let Some(k) = s.table_places.picks {
        lemma_placed_table(m, args, parts, s.block, k.at, k.kind, k.entries as nat);
    }
}

/// The row tables `of.1` that a pinned port of unit `u` reads, those of store `of.0`, hold the
/// batch when the unit starts.
pub proof fn lemma_tables_there(
    dx: DeploymentData,
    r: Run,
    kn: (nat, int),
    s: SentBlock,
    bt: Batch,
    u: int,
    of: (int, CellTables),
)
    requires
        unfinished_physical(dx.den(), r, kn.0),
        0 <= kn.1 <= kn.0,
        rows_read(dx, r, kn.1, s, bt),
        0 <= r.invocations[kn.1].plan < dx.plans@.len(),
        args_ok(dx.den(), r.invocations[kn.1].plan, r.invocations[kn.1].args),
        0 <= u < r.invocations[kn.1].units.len(),
        0 < r.invocations[kn.1].units[u].events.len(),
        0 <= of.0 < s.table_places.cells@.len(),
        tables_before(dx, r.invocations[kn.1].plan as int, s.table_places.cells@[of.0].at, of.1, u),
    ensures
        cells_say(
            cells_at(entry(r.invocations[kn.1].units[u]), r.invocations[kn.1].args, of.1),
            s.made.pages[of.0],
            bt,
            of.1,
        ),
        of.1.requests == s.table_places.cells@[of.0].at.requests,
{
    let (t, there) = (s.table_places.cells@[of.0].at, of.1);
    let q = r.invocations[kn.1].plan as int;
    let (m, args, parts) = (
        entry(r.invocations[kn.1].units[u]),
        r.invocations[kn.1].args,
        s.table_places.parts@,
    );
    reveal(rows_read);
    reveal(block_checked);
    reveal(block_cells_say);
    assert(cells_place(parts, t) matches Some(w) && cells_say(
        Some(cells_of(s.block, w)),
        s.made.pages[of.0],
        bt,
        t,
    ));
    reveal(tables_before);
    if there == t {
        assert(block_in(r.invocations[kn.1].units[u].events[0].m0, args, parts, s.block)) by {
            reveal(block_everywhere);
        }
        lemma_parts_inside(parts, s.block.len() as int);
        lemma_cells_placed(m, args, parts, s.block, t);
    } else {
        let c = choose|c: StagedCopy| #[trigger] copied_before(dx, q, t, there, u, c);
        reveal(copied_before);
        assert(part_of(parts, t.slots.buf)) by {
            reveal(places_opened);
        }
        let p = lemma_part_copied(dx, r, kn, (s.table_places, s.block), c);
        assert(part_in_memory(
            r.invocations[kn.1].units[u].events[0].m0,
            args,
            InboxPart { buffer: c.dst, ..p },
            s.block,
        ));
        lemma_cells_copied(m, args, parts, s.block, t, p, c.dst);
        reveal(tables_in);
    }
}

/// A pinned port's pin ranges over the batched requests.
pub proof fn lemma_pin_range(
    dx: DeploymentData,
    r: Run,
    n: int,
    s: SentBlock,
    bt: Batch,
    p: Pin,
    t: CellTables,
)
    requires
        rows_read(dx, r, n, s, bt),
        range_form(dx, r.invocations[n].plan as int, p.count, s.table_places.requests_param, t),
    ensures
        pin_count(r.invocations[n].args, p) == bt.requests@.len(),
{
    let x = s.table_places.requests_param->Some_0;
    let args = r.invocations[n].args;
    let requests = bt.requests@.len() as int;
    assert(args.ints.contains_key(ParamId(x as nat)) && args.ints[ParamId(x as nat)] == requests)
        by {
        reveal(rows_read);
        reveal(block_checked);
        reveal(params_are);
    }
    lemma_param_range(args, p, x as nat, requests);
}

/// The facts of a read of closed blocks hold when its unit starts: they are facts of the unit's
/// first event, and the record is finished.
pub proof fn lemma_blocks_held(
    dx: DeploymentData,
    r: Run,
    kn: (nat, int),
    x: NamedUnit,
    u: int,
    of: (ContractData, ReadForm),
)
    requires
        unfinished_physical(dx.den(), r, kn.0),
        0 <= kn.1 <= kn.0,
        0 <= r.invocations[kn.1].plan < dx.plans@.len(),
        args_ok(dx.den(), r.invocations[kn.1].plan, r.invocations[kn.1].args),
        0 <= u < r.invocations[kn.1].units.len()
            == dx.plans@[r.invocations[kn.1].plan as int].units@.len(),
        0 < r.invocations[kn.1].units[u].events.len(),
        x.memory == entry(r.invocations[kn.1].units[u]) && x.args == r.invocations[kn.1].args,
        x.contract == contract_of(dx.den(), r.invocations[kn.1].plan, u) && x.contract
            == of.0.den(),
        of.0.events@.len() > 0 && of.1.facts(
            of.0.events@[0].int_pre@,
            dx.plans@[r.invocations[kn.1].plan as int].frame.params@,
        ),
    ensures
        of.1.held(x.memory, x.args),
{
    let (st, d, (k, f)) = (r.invocations[kn.1], dx.den(), of);
    let e = k.events@[0];
    lemma_finished_invocations(d, r, kn.0);
    assert(invocation_physical(d, st));
    reveal(invocation_physical);
    assert(x.contract.events[0] == e.den() && x.contract.events.len() == k.events@.len()) by {
        reveal(ContractData::den);
    }
    assert(e.den().int_pre =~= asserts_den(e.int_pre@)) by {
        reveal(EventData::den);
    }
    assert(ints_hold(e.den().int_pre, st.units[u].events[0].m0, st.args));
    assert(d.plans[st.plan as int].frame == dx.plans@[st.plan as int].frame.den()) by {
        reveal(DeploymentData::den);
        reveal(PlanData::den);
    }
    lemma_frame_params(d, st.plan, st.args, dx.plans@[st.plan as int].frame);
    lemma_read_held(x.memory, x.args, f, e.int_pre@, dx.plans@[st.plan as int].frame.params@);
}

/// The batch tokens that the read counts are the unit's items.
proof fn lemma_blocks_live(x: NamedUnit, p: Port, f: ReadForm)
    requires
        f.port(p, x.contract.items) && f.held(x.memory, x.args),
    ensures
        x.items() == f.live(x.args),
{
    reveal(ReadForm::port);
    lemma_held_params(x.memory, x.args, f);
    lemma_param_at(x.args, Seq::empty(), 1, f.token_count_param as nat);
    lemma_no_words(x.memory, x.args, Seq::empty(), scaled_param(1, f.token_count_param));
}

/// The pin and the member count at batch token `at.1` of batched request `at.0`, for a port that
/// reads a value kept once a block, over tables `read.0` that hold the batch's. The unit is `at.2`
/// of record `run.1.1`.
proof fn lemma_port_blocks(
    dx: DeploymentData,
    run: (Run, (nat, int)),
    by: (BatchPages, Batch),
    x: NamedUnit,
    on: (ContractData, BindingData, int),
    read: (CellTables, ReadForm),
    at: (int, int, int),
)
    requires
        unfinished_physical(dx.den(), run.0, run.1.0),
        0 <= run.1.1 <= run.1.0,
        0 <= run.0.invocations[run.1.1].plan < dx.plans@.len(),
        args_ok(dx.den(), run.0.invocations[run.1.1].plan, run.0.invocations[run.1.1].args),
        0 <= at.2 < run.0.invocations[run.1.1].units.len()
            == dx.plans@[run.0.invocations[run.1.1].plan as int].units@.len(),
        0 < run.0.invocations[run.1.1].units[at.2].events.len(),
        x.memory == entry(run.0.invocations[run.1.1].units[at.2]) && x.args
            == run.0.invocations[run.1.1].args,
        x.contract == contract_of(dx.den(), run.0.invocations[run.1.1].plan, at.2) && x.contract
            == on.0.den(),
        x.contract.inputs[on.2] == on.0.inputs@[on.2].den(),
        blocks_read(
            dx.plans@[run.0.invocations[run.1.1].plan as int].frame,
            on.0,
            on.1,
            on.2,
            read.0,
            read.1,
        ),
        by.1.wf() && cells_say(cells_at(x.memory, x.args, read.0), by.0, by.1, read.0),
        x.contract.inputs[on.2].pin.get() matches Some(p) && pin_form(p, read.0)
            && by.1.requests@.len() <= pin_count(x.args, p) <= read.0.requests,
        0 <= at.0 < by.1.requests@.len(),
        0 <= at.1 < by.1.requests@[at.0].count,
        first_token_index(by.1.den(), at.0) + at.1 < x.items(),
    ensures
        ({
            let (item, index) = (
                first_token_index(by.1.den(), at.0) + at.1,
                on.1.inputs@[on.2].index.den(),
            );
            &&& pinned_at(x.memory, x.args, x.contract.inputs[on.2].pin.get()->Some_0, item)
                == Some(at.0)
            &&& by_blocks(index) && member_count(x.memory, x.args, x.contract.inputs[on.2], item)
                == members_of(index, by.1.requests@[at.0].old + at.1 + 1)
        }),
{
    reveal(blocks_read);
    assert(x.contract.items == on.0.items.den()) by {
        reveal(ContractData::den);
    }
    lemma_blocks_held(dx, run.0, run.1, x, at.2, (on.0, read.1));
    lemma_blocks_live(x, x.contract.inputs[on.2], read.1);
    lemma_pin_blocks(
        x.memory,
        x.args,
        by,
        read.0,
        (x.contract.inputs[on.2], x.contract.items, read.1),
        on.1.inputs@[on.2].index.den(),
        (at.0, at.1),
    );
}

/// At the item of a batch token, a pinned port has that batch token's request as pin and the
/// request's steps up to there as members. A unit that has the batch tokens of one GPU is asked as
/// the step's, and its item is counted from the first batch token that it has.
proof fn lemma_port_held(
    dx: DeploymentData,
    r: Run,
    kn: (nat, int),
    s: SentBlock,
    bt: Batch,
    x: NamedUnit,
    at: (int, int, int, int),
)
    requires
        input_bounds_ok(dx),
        unfinished_physical(dx.den(), r, kn.0),
        0 <= kn.1 <= kn.0,
        rows_read(dx, r, kn.1, s, bt),
        bt.wf(),
        0 <= r.invocations[kn.1].plan < dx.plans@.len(),
        args_ok(dx.den(), r.invocations[kn.1].plan, r.invocations[kn.1].args),
        0 <= at.0 < r.invocations[kn.1].units.len()
            == dx.plans@[r.invocations[kn.1].plan as int].units@.len(),
        0 < r.invocations[kn.1].units[at.0].events.len(),
        x.memory == entry(r.invocations[kn.1].units[at.0]) && x.args == r.invocations[kn.1].args,
        x.contract == contract_of(dx.den(), r.invocations[kn.1].plan, at.0),
        x.binding == plan_unit(dx.den(), r.invocations[kn.1].plan, at.0).binding,
        0 <= at.1 < x.contract.inputs.len(),
        0 <= at.2 < bt.requests@.len(),
        0 <= at.3 < bt.requests@[at.2].count,
        range_key(x.binding.item_group, x.binding.item_index, 0),
        0 <= first_token_index(bt.den(), at.2) + at.3 - first_token(x.binding) < x.items(),
    ensures
        batched_request_pinned(x, bt.den(), at.1, at.2, at.3),
{
    let (u, p, w, i) = at;
    let q = r.invocations[kn.1].plan as int;
    lemma_bounds_unit(dx, q, u);
    lemma_unit(dx, q, u);
    let bd = dx.plans@[q].units@[u].binding;
    let kd = dx.contracts@[dx.plans@[q].units@[u].contract.0 as int];
    reveal(ContractData::den);
    assert(x.contract.inputs[p] == kd.inputs@[p].den());
    bt.lemma_batch();
    if x.binding.inputs[p].pin.get() is Some && !of_piece(x, p) {
        assert(unit_words(dx, q, s.table_places, u)) by {
            reveal(rows_read);
            reveal(names_words);
        }
        reveal(unit_words);
        assert(x.binding.inputs[p] == bd.inputs@[p].den());
        lemma_no_pin();
        assert(bd.inputs@[p].pin is Some);
        assert(port_words(dx, q, s.table_places, u, p));
        reveal(port_words);
        let (ks, e, there) = choose|ks: (ContractData, BindingData), e: int, there: CellTables|
            0 <= e < s.table_places.cells@.len() && #[trigger] unit_said(dx, q, u, ks)
                && from_first_token(ks.1) && #[trigger] port_reads(
                dx,
                q,
                s.table_places.requests_param,
                ks.0,
                ks.1,
                p,
                (s.table_places.cells@[e].at, there),
            ) && tables_before(dx, q, s.table_places.cells@[e].at, there, u) && counts_own_alike(
                kd,
                ks.0,
                p,
            );
        assert(x.binding.item_index == bd.item_index.den() && x.binding.item_group
            == bd.item_group.den());
        lemma_asked_port(dx, (r, kn), s, bt, x, (u, p, ks, e, there), (w, i));
    }
}

/// `lemma_port_held`, for the unit as it was asked and the tables that its port reads.
proof fn lemma_asked_port(
    dx: DeploymentData,
    (r, kn): (Run, (nat, int)),
    s: SentBlock,
    bt: Batch,
    x: NamedUnit,
    (u, p, ks, e, there): (int, int, (ContractData, BindingData), int, CellTables),
    (w, i): (int, int),
)
    requires
        input_bounds_ok(dx),
        unfinished_physical(dx.den(), r, kn.0),
        0 <= kn.1 <= kn.0,
        rows_read(dx, r, kn.1, s, bt),
        bt.wf(),
        0 <= r.invocations[kn.1].plan < dx.plans@.len(),
        args_ok(dx.den(), r.invocations[kn.1].plan, r.invocations[kn.1].args),
        0 <= u < r.invocations[kn.1].units.len()
            == dx.plans@[r.invocations[kn.1].plan as int].units@.len(),
        0 < r.invocations[kn.1].units[u].events.len(),
        x.memory == entry(r.invocations[kn.1].units[u]) && x.args == r.invocations[kn.1].args,
        x.contract == contract_of(dx.den(), r.invocations[kn.1].plan, u),
        x.binding == plan_unit(dx.den(), r.invocations[kn.1].plan, u).binding,
        0 <= w < bt.requests@.len(),
        0 <= i < bt.requests@[w].count,
        range_key(x.binding.item_group, x.binding.item_index, 0),
        0 <= first_token_index(bt.den(), w) + i - first_token(x.binding) < x.items(),
        ({
            let q = r.invocations[kn.1].plan as int;
            let un = dx.plans@[q].units@[u];
            let kd = dx.contracts@[un.contract.0 as int];
            &&& un.contract.0 < dx.contracts@.len()
            &&& 0 <= p < un.binding.inputs@.len() == kd.inputs@.len()
            &&& x.contract.inputs[p] == kd.inputs@[p].den() && x.binding.inputs[p]
                == un.binding.inputs@[p].den()
            &&& x.binding.item_index == un.binding.item_index.den() && x.binding.item_group
                == un.binding.item_group.den()
            &&& own_pin(kd, un.binding, p)
            &&& 0 <= e < s.table_places.cells@.len() && unit_said(dx, q, u, ks) && from_first_token(
                ks.1,
            ) && port_reads(
                dx,
                q,
                s.table_places.requests_param,
                ks.0,
                ks.1,
                p,
                (s.table_places.cells@[e].at, there),
            ) && tables_before(dx, q, s.table_places.cells@[e].at, there, u) && counts_own_alike(
                kd,
                ks.0,
                p,
            )
        }),
    ensures
        batched_request_pinned(x, bt.den(), p, w, i),
{
    let q = r.invocations[kn.1].plan as int;
    let bd = dx.plans@[q].units@[u].binding;
    let kd = dx.contracts@[dx.plans@[q].units@[u].contract.0 as int];
    bt.lemma_batch();
    let t = s.table_places.cells@[e].at;
    let (c, item) = (first_token(x.binding), first_token_index(bt.den(), w) + i);
    lemma_port_moved(dx, q, u, ks, p);
    assert(p < ks.0.inputs@.len()) by {
        reveal(port_moved);
    }
    reveal(port_reads);
    let (port, pin, index) = (
        ks.0.inputs@[p].den(),
        ks.1.inputs@[p].pin->Some_0.den(),
        ks.1.inputs@[p].index.den(),
    );
    lemma_pinned(pin);
    assert(port.pin == pinned(pin));
    lemma_tables_there(dx, r, kn, s, bt, u, (e, there));
    lemma_pin_range(dx, r, kn.1, s, bt, pin, t);
    assert(bt.requests@.len() <= there.requests) by {
        reveal(cells_say);
        reveal(words_say);
        reveal(slot_words_say);
    }
    assert(bt.den()[w].chain.len() == bt.requests@[w].old + bt.requests@[w].count) by {
        reveal(Batch::wf);
        reveal(BatchEntry::wf);
        assert(bt.requests@[w].wf());
    }
    let n = bt.requests@[w].old + i + 1;
    if by_blocks(index) {
        let f = lemma_blocks_form(
            dx,
            q,
            s.table_places.requests_param,
            (ks.0, ks.1, p),
            (t, there),
        );
        lemma_asked_blocks(dx, (r, kn), (s.made.pages[e], bt), x, (u, p, ks), (there, f), (w, i));
        assert(!from_token_word(index));
        lemma_port_back(x, (kd, bd), ks, p, c, (item, w, n));
    } else if !group_form(port.members, index) {
        lemma_pin_of_batch_token(
            x.memory,
            x.args,
            (s.made.pages[e], bt),
            there,
            port,
            index,
            (w, i),
        );
        lemma_port_back(x, (kd, bd), ks, p, c, (item, w, n));
    } else {
        lemma_group_back(x, (kd, bd), ks, p, c);
    }
    assert(pin_at(x, p, item - c, w, bt.den()[w].chain.len() - bt.den()[w].count + i + 1));
}

/// A port that the asked unit counts by a group is one of a group.
proof fn lemma_group_back(
    x: NamedUnit,
    kb: (ContractData, BindingData),
    ks: (ContractData, BindingData),
    p: int,
    c: int,
)
    requires
        port_moved(kb, ks, p, c),
        x.contract.inputs[p] == kb.0.inputs@[p].den() && x.binding.inputs[p]
            == kb.1.inputs@[p].den(),
        group_form(ks.0.inputs@[p].members.den(), ks.1.inputs@[p].index.den()),
    ensures
        of_group(x, p),
{
    reveal(port_moved);
    let a = kb.1.inputs@[p].index.den();
    if ks.1.inputs@[p].index.den() != a {
        lemma_moved_index(x.memory, x.args, a, c, 0);
    }
}

/// `lemma_port_blocks` for the unit as it was asked: as it stands, or as the step's.
proof fn lemma_asked_blocks(
    dx: DeploymentData,
    run: (Run, (nat, int)),
    by: (BatchPages, Batch),
    x: NamedUnit,
    on: (int, int, (ContractData, BindingData)),
    read: (CellTables, ReadForm),
    at: (int, int),
)
    requires
        input_bounds_ok(dx) && unfinished_physical(dx.den(), run.0, run.1.0),
        0 <= run.1.1 <= run.1.0,
        0 <= run.0.invocations[run.1.1].plan < dx.plans@.len(),
        args_ok(dx.den(), run.0.invocations[run.1.1].plan, run.0.invocations[run.1.1].args),
        0 <= on.0 < run.0.invocations[run.1.1].units.len()
            == dx.plans@[run.0.invocations[run.1.1].plan as int].units@.len(),
        0 < run.0.invocations[run.1.1].units[on.0].events.len(),
        x.memory == entry(run.0.invocations[run.1.1].units[on.0]) && x.args
            == run.0.invocations[run.1.1].args,
        x.contract == contract_of(dx.den(), run.0.invocations[run.1.1].plan, on.0),
        x.binding == plan_unit(dx.den(), run.0.invocations[run.1.1].plan, on.0).binding,
        unit_said(dx, run.0.invocations[run.1.1].plan as int, on.0, on.2) && from_first_token(
            on.2.1,
        ),
        0 <= on.1 < on.2.0.inputs@.len(),
        blocks_read(
            dx.plans@[run.0.invocations[run.1.1].plan as int].frame,
            on.2.0,
            on.2.1,
            on.1,
            read.0,
            read.1,
        ),
        by.1.wf() && cells_say(cells_at(x.memory, x.args, read.0), by.0, by.1, read.0),
        on.2.0.inputs@[on.1].den().pin.get() matches Some(p) && pin_form(p, read.0) && pin_count(
            x.args,
            p,
        ) == by.1.requests@.len() <= read.0.requests,
        0 <= at.0 < by.1.requests@.len(),
        0 <= at.1 < by.1.requests@[at.0].count,
        range_key(x.binding.item_group, x.binding.item_index, 0),
        0 <= first_token_index(by.1.den(), at.0) + at.1 - first_token(x.binding) < x.items(),
    ensures
        ({
            let port = on.2.0.inputs@[on.1].den();
            let (item, index) = (
                first_token_index(by.1.den(), at.0) + at.1,
                on.2.1.inputs@[on.1].index.den(),
            );
            &&& pinned_at(x.memory, x.args, port.pin.get()->Some_0, item) == Some(at.0)
            &&& by_blocks(index) && member_count(x.memory, x.args, port, item) == members_of(
                index,
                by.1.requests@[at.0].old + at.1 + 1,
            )
        }),
{
    let ((u, p, ks), st) = (on, run.0.invocations[run.1.1]);
    let q = st.plan as int;
    lemma_bounds_unit(dx, q, u);
    lemma_unit(dx, q, u);
    let un = dx.plans@[q].units@[u];
    let kd = dx.contracts@[un.contract.0 as int];
    assert(x.binding.item_index == un.binding.item_index.den() && x.binding.item_group
        == un.binding.item_group.den());
    reveal(unit_said);
    if ks == (kd, un.binding) {
        assert(x.contract.inputs[p] == kd.inputs@[p].den()) by {
            reveal(ContractData::den);
        }
        lemma_port_blocks(dx, run, by, x, (kd, un.binding, p), read, (at.0, at.1, u));
    } else {
        let y = choose|y: CardTokens| #[trigger] unit_as_step(dx, q, u, ks, y);
        assert(has_tokens(dx.den(), st.plan, u, y)) by {
            reveal(unit_as_step);
        }
        assert(first_token(x.binding) == y.c) by {
            reveal(has_tokens);
        }
        lemma_finished_invocations(dx.den(), run.0, run.1.0);
        assert(invocation_physical(dx.den(), st));
        lemma_said_blocks(dx, st, by, (u, p, ks, y), read, at);
    }
}

/// A picked unit reads the words of the pick table, which are the batch's.
proof fn lemma_picks_there(
    dx: DeploymentData,
    r: Run,
    at: (int, int),
    s: SentBlock,
    bt: Batch,
    x: NamedUnit,
    parts: KeyParts,
)
    requires
        input_bounds_ok(dx),
        rows_read(dx, r, at.0, s, bt),
        bt.wf(),
        0 <= r.invocations[at.0].plan < dx.plans@.len(),
        0 <= at.1 < r.invocations[at.0].units.len()
            == dx.plans@[r.invocations[at.0].plan as int].units@.len(),
        0 < r.invocations[at.0].units[at.1].events.len(),
        x.memory == entry(r.invocations[at.0].units[at.1]) && x.args == r.invocations[at.0].args,
        x.binding == plan_unit(dx.den(), r.invocations[at.0].plan, at.1).binding,
    ensures
        picks_named(parts, x, SubmittedAs::Tokens(bt)),
{
    let (n, u) = at;
    let q = r.invocations[n].plan as int;
    lemma_bounds_unit(dx, q, u);
    lemma_unit(dx, q, u);
    assert(unit_words(dx, q, s.table_places, u)) by {
        reveal(rows_read);
        reveal(names_words);
    }
    reveal(unit_words);
    assert(olds_counted(x.at(), SubmittedAs::Tokens(bt))) by {
        reveal(olds_counted);
    }
    if picked(parts, x) {
        let t = s.table_places.picks->Some_0;
        assert(x.binding.item_index == picked_index(t));
        lemma_block_tables(dx, r, n, s, bt, u);
        assert forall|i: int|
            0 <= i < output_count_before(
                bt,
                bt.requests@.len() as int,
            ) implies #[trigger] eval_affine(x.memory, x.args, seq![i], x.binding.item_index)
            == table_word(x.memory, x.args, t.at, t.kind, i) by {
            lemma_picked_word(x.memory, x.args, t, i);
        }
        lemma_picks_named(parts, x, bt, t);
    } else {
        reveal(picks_named);
    }
}

/// **Where unit `u` starts, the table `there` holds the block's words of table `x`**: the inbox by
/// its part, a device's copy by the part it was sent.
pub(super) proof fn lemma_table_there(
    dx: DeploymentData,
    r: Run,
    kn: (nat, int),
    s: SentBlock,
    bt: Batch,
    u: int,
    of: (TableAt, TableAt, nat),
)
    requires
        unfinished_physical(dx.den(), r, kn.0),
        0 <= kn.1 <= kn.0,
        rows_read(dx, r, kn.1, s, bt),
        0 <= r.invocations[kn.1].plan < dx.plans@.len(),
        args_ok(dx.den(), r.invocations[kn.1].plan, r.invocations[kn.1].args),
        0 <= u < r.invocations[kn.1].units.len(),
        0 < r.invocations[kn.1].units[u].events.len(),
        table_before(dx, r.invocations[kn.1].plan as int, of.0, of.1, of.2 as int, u),
        part_of(s.table_places.parts@, of.0.buf),
        block_words(s.table_places.parts@, s.block, of.0, WordKindData::I32, of.2) is Some,
    ensures
        table_words(
            entry(r.invocations[kn.1].units[u]),
            r.invocations[kn.1].args,
            of.1,
            WordKindData::I32,
            of.2,
        ) == block_words(s.table_places.parts@, s.block, of.0, WordKindData::I32, of.2),
{
    let (x, there, n) = of;
    let q = r.invocations[kn.1].plan as int;
    let (m, args, parts) = (
        entry(r.invocations[kn.1].units[u]),
        r.invocations[kn.1].args,
        s.table_places.parts@,
    );
    let kind = WordKindData::I32;
    reveal(table_before);
    reveal(rows_read);
    reveal(block_checked);
    if there == x {
        assert(block_in(r.invocations[kn.1].units[u].events[0].m0, args, parts, s.block)) by {
            reveal(block_everywhere);
        }
        lemma_parts_inside(parts, s.block.len() as int);
        lemma_placed_table(m, args, parts, s.block, x, kind, n);
    } else {
        let c = choose|c: StagedCopy| #[trigger]
            part_copy(dx, q, c) && stands_before((c.upload, 0usize), u, 0) && x.buf == c.inbox.0
                && there == (TableAt { buf: c.dst.0, ..x }) && within_copy(
                x.at as int,
                n as int,
                kind,
                c.len as int,
            );
        let p = lemma_part_copied(dx, r, kn, (s.table_places, s.block), c);
        assert(part_in_memory(
            r.invocations[kn.1].units[u].events[0].m0,
            args,
            InboxPart { buffer: c.dst, ..p },
            s.block,
        ));
        lemma_table_copied((m, args), parts, s.block, x, kind, n, (p, c.dst));
    }
}

/// A unit has no more items than the batch tokens that the check of the feed table covers.
proof fn lemma_items_most(
    dx: DeploymentData,
    q: int,
    k: ContractData,
    m: Mem,
    args: Args,
    of: (TableAt, TableAt, int),
)
    requires
        0 <= q < dx.plans@.len(),
        args_ok(dx.den(), q as nat, args),
        covers_tokens(dx, q, k, of.0, of.1, of.2),
    ensures
        item_count(m, args, k.den()) <= of.2,
{
    reveal(covers_tokens);
    reveal(ContractData::den);
    reveal(FrameData::den);
    reveal(PlanData::den);
    let x = choose|x: u64| #[trigger]
        param_term(x as nat) == k.items.linear.den() && x < dx.plans@[q].frame.params@.len()
            && dx.plans@[q].frame.params@[x as int].1 <= of.2;
    let f = dx.den().plans[q].frame;
    assert(f == dx.plans@[q].frame.den());
    assert(f.params.contains_key(ParamId(x as nat)));
    let a = k.items.den();
    assert(a.linear == param_term(x as nat) && a.words.len() == 0);
    reveal_with_fuel(sum_words, 1);
    reveal_with_fuel(sum_terms, 2);
    reveal_with_fuel(sum_strides, 1);
    let ts = a.linear.terms;
    assert(ts.len() == 1 && ts[0] == (1int, Var::Param(ParamId(x as nat))));
    assert(var_val(args, Seq::empty(), ts[0].1) == Some(args.ints[ParamId(x as nat)]));
    assert(1 * args.ints[ParamId(x as nat)] == args.ints[ParamId(x as nat)]);
}

/// **At batch token `t`, port `p` has the one member that `g` gives, or none**: its count is 1 if
/// the batch token's step takes an output on the GPU, and its index is then an entry that holds
/// this output.
#[verifier::opaque]
pub(crate) open spec fn feed_there(x: NamedUnit, g: FeedGiven, p: int, t: int) -> bool {
    &&& member_count(x.memory, x.args, x.contract.inputs[p], t) == if feeding_step_of(
        g.ups,
        t,
    ) is Some {
        1int
    } else {
        0
    }
    &&& feeding_step_of(g.ups, t) matches Some(q) ==> (eval_affine(
        x.memory,
        x.args,
        seq![t],
        x.binding.inputs[p].index,
    ) matches Some(i) && 0 <= i < g.prev.len() && g.prev[i] == q)
}

/// What the block says of feed port `at.1` of unit `at.0`: the port reads the plan's feed table,
/// whose words in the inbox are the record's when the unit starts.
proof fn lemma_feed_block(
    dx: DeploymentData,
    r: Run,
    n: int,
    s: SentBlock,
    bt: Batch,
    at: (int, int),
)
    requires
        block_read(dx, r, n, s, bt),
        0 <= at.0 < r.invocations[n].units.len()
            == dx.plans@[r.invocations[n].plan as int].units@.len(),
        0 < r.invocations[n].units[at.0].events.len(),
        0 <= at.1 < dx.plans@[r.invocations[n].plan as int].units@[at.0].binding.inputs@.len(),
        is_const(
            dx.plans@[r.invocations[n].plan as int].units@[at.0].binding.inputs@[at.1].group.den(),
            -4,
        ),
    ensures
        s.table_places.feed matches Some(f) && feed_read(
            dx,
            r.invocations[n].plan as int,
            f,
            at.0,
            at.1,
        ) && part_of(s.table_places.parts@, f.has.buf) && part_of(s.table_places.parts@, f.src.buf),
        s.made.fed matches Some(g) && feed_in(
            s.table_places.parts@,
            s.block,
            s.table_places.feed->Some_0,
        ) matches Some(fw) && feed_say(fw, g.ups, g.prev),
{
    reveal(block_read);
    reveal(rows_read);
    assert(s.table_places.feed matches Some(f) && feed_read(
        dx,
        r.invocations[n].plan as int,
        f,
        at.0,
        at.1,
    )) by {
        reveal(places_opened);
        reveal(feed_opened);
    }
    let f = s.table_places.feed->Some_0;
    assert(part_of(s.table_places.parts@, f.has.buf) && part_of(s.table_places.parts@, f.src.buf))
        by {
        reveal(places_opened);
    }
    reveal(block_checked);
}

/// If the tables `there` agree with `g`, so does the port that reads them, at each item of its
/// unit.
proof fn lemma_feed_items(
    x: NamedUnit,
    kd: ContractData,
    bd: BindingData,
    p: int,
    there: FeedAt,
    g: FeedGiven,
)
    requires
        x.contract == kd.den(),
        feed_port(kd, bd, p, there.has, there.src),
        x.binding.inputs[p] == bd.inputs@[p].den(),
        feed_at(x.memory, x.args, there) matches Some(fw) && feed_say(fw, g.ups, g.prev),
        x.items() <= there.tokens,
    ensures
        forall|t: int| 0 <= t < x.items() ==> #[trigger] feed_there(x, g, p, t),
{
    assert(x.contract.inputs[p] == kd.inputs@[p].den()) by {
        reveal(ContractData::den);
        reveal(feed_port);
    }
    lemma_no_pin();
    assert forall|t: int| 0 <= t < x.items() implies #[trigger] feed_there(x, g, p, t) by {
        reveal(feed_port);
        reveal(feed_there);
        lemma_feed_port(
            x.memory,
            x.args,
            there,
            g,
            x.contract.inputs[p],
            x.binding.inputs[p].index,
            t,
        );
    }
}

/// **A port that reads an output kept on the GPU reads the feed table that the record check
/// compared with the step graph**, at each item of its unit: the block is in the inbox, and the
/// unit's device has its words since the upload before it. The names proof adds that key `(-4, i)`
/// names step `prev[i]`, and that `ups` are the graph's parents.
pub(crate) proof fn lemma_feeds_there(
    dx: DeploymentData,
    r: Run,
    kn: (nat, int),
    s: SentBlock,
    bt: Batch,
    x: NamedUnit,
    at: (int, int),
)
    requires
        input_bounds_ok(dx),
        unfinished_physical(dx.den(), r, kn.0),
        0 <= kn.1 <= kn.0,
        block_read(dx, r, kn.1, s, bt),
        0 <= r.invocations[kn.1].plan < dx.plans@.len(),
        args_ok(dx.den(), r.invocations[kn.1].plan, r.invocations[kn.1].args),
        0 <= at.0 < r.invocations[kn.1].units.len()
            == dx.plans@[r.invocations[kn.1].plan as int].units@.len(),
        0 < r.invocations[kn.1].units[at.0].events.len(),
        x.memory == entry(r.invocations[kn.1].units[at.0]) && x.args == r.invocations[kn.1].args,
        x.contract == contract_of(dx.den(), r.invocations[kn.1].plan, at.0),
        x.binding == plan_unit(dx.den(), r.invocations[kn.1].plan, at.0).binding,
        0 <= at.1 < x.binding.inputs.len(),
        is_const(x.binding.inputs[at.1].group, -4),
    ensures
        s.made.fed matches Some(g) && forall|t: int|
            0 <= t < x.items() ==> #[trigger] feed_there(x, g, at.1, t),
{
    let (u, p) = at;
    let q = r.invocations[kn.1].plan as int;
    lemma_bounds_unit(dx, q, u);
    lemma_unit(dx, q, u);
    let bd = dx.plans@[q].units@[u].binding;
    let kd = dx.contracts@[dx.plans@[q].units@[u].contract.0 as int];
    assert(x.binding.inputs[p] == bd.inputs@[p].den());
    lemma_feed_block(dx, r, kn.1, s, bt, at);
    assert(rows_read(dx, r, kn.1, s, bt)) by {
        reveal(block_read);
    }
    let (f, g) = (s.table_places.feed->Some_0, s.made.fed->Some_0);
    reveal(feed_read);
    let (has, src) = choose|has: TableAt, src: TableAt| #[trigger]
        feed_port(kd, bd, p, has, src) && table_before(dx, q, f.has, has, f.tokens as int, u)
            && table_before(dx, q, f.src, src, f.tokens as int, u) && covers_tokens(
            dx,
            q,
            kd,
            has,
            src,
            f.tokens as int,
        );
    lemma_table_there(dx, r, kn, s, bt, u, (f.has, has, f.tokens as nat));
    lemma_table_there(dx, r, kn, s, bt, u, (f.src, src, f.tokens as nat));
    let there = FeedAt { has, src, ..f };
    assert(feed_at(x.memory, x.args, there) == feed_in(s.table_places.parts@, s.block, f));
    lemma_items_most(dx, q, kd, x.memory, x.args, (has, src, f.tokens as int));
    lemma_feed_items(x, kd, bd, p, there, g);
}

/// **Record `n` is a copy, named as the one batched request `bt` that runs no step**, and each of
/// its units whose items are old positions names positions of that request.
#[verifier::opaque]
pub open spec fn copy_read(cx: CodecEnv, d: Deployment, r: Run, n: int, bt: Batch) -> bool {
    runs_none(bt) && forall|u: int|
        0 <= u < r.invocations[n].units.len() ==> olds_counted(
            (#[trigger] unit_at(cx, d, r, n, u)).at(),
            SubmittedAs::Tokens(bt),
        )
}

/// In unit `nu.1` of such a record no batch token is pinned and no output is picked.
proof fn lemma_copy_held(
    cx: CodecEnv,
    d: Deployment,
    r: Run,
    nu: (int, int),
    bt: Batch,
    parts: KeyParts,
)
    requires
        copy_read(cx, d, r, nu.0, bt) && bt.wf(),
        0 <= nu.1 < r.invocations[nu.0].units.len(),
    ensures
        pins_held(unit_at(cx, d, r, nu.0, nu.1), SubmittedAs::Tokens(bt)) && picks_named(
            parts,
            unit_at(cx, d, r, nu.0, nu.1),
            SubmittedAs::Tokens(bt),
        ),
{
    let x = unit_at(cx, d, r, nu.0, nu.1);
    reveal(copy_read);
    reveal(runs_none);
    bt.lemma_batch();
    assert(bt.den().len() == 1 && bt.den()[0].count == 0);
    assert(pins_held(x, SubmittedAs::Tokens(bt))) by {
        reveal(pins_held);
    }
    assert(output_count_before(bt, 1) == 0) by {
        reveal_with_fuel(output_count_before, 2);
        reveal(Batch::wf);
        reveal(BatchEntry::wf);
        assert(bt.requests@[0].wf());
    }
    assert(olds_counted(x.at(), SubmittedAs::Tokens(bt)));
    reveal(picks_named);
}

/// **`words_held` of records 0 to `k`**, which have finished. `sent` gives the block of each record
/// of tokens. A copy is one batched request that runs no step and has no block. It has no pin and
/// no pick; that its items are positions of the request is a premise (`olds_counted`).
pub proof fn lemma_words_held(
    cx: CodecEnv,
    dx: DeploymentData,
    r: Run,
    j: NamedRun,
    k: nat,
    sent: spec_fn(int) -> SentBlock,
)
    requires
        input_bounds_ok(dx),
        unfinished_physical(dx.den(), r, k),
        forall|n: int|
            0 <= n <= k && n < r.invocations.len() ==> ((
            #[trigger] j.kinds[n]) matches SubmittedAs::Tokens(bt) ==> bt.wf() && (rows_read(
                dx,
                r,
                n,
                sent(n),
                bt,
            ) || copy_read(cx, dx.den(), r, n, bt))),
        forall|n: int, u: int|
            0 <= n <= k && n < r.invocations.len() && 0 <= u < r.invocations[n].units.len() ==> (
            #[trigger] r.invocations[n].units[u]).events.len() > 0,
    ensures
        words_held(cx, dx.den(), r, j, k),
{
    let d = dx.den();
    reveal(words_held);
    lemma_finished_invocations(d, r, k);
    assert forall|n: int, u: int|
        0 <= n <= k && n < r.invocations.len() && 0 <= u
            < r.invocations[n].units.len() implies pins_held(
        #[trigger] unit_at(cx, d, r, n, u),
        j.kinds[n],
    ) && picks_named(j.key_forms.parts, unit_at(cx, d, r, n, u), j.kinds[n]) by {
        let x = unit_at(cx, d, r, n, u);
        reveal(pins_held);
        reveal(picks_named);
        reveal(olds_counted);
        if let SubmittedAs::Tokens(bt) = j.kinds[n] {
            if copy_read(cx, d, r, n, bt) {
                lemma_copy_held(cx, d, r, (n, u), bt, j.key_forms.parts);
            } else {
                assert(invocation_physical(d, r.invocations[n]));
                assert(invocation_shape_ok(d, r.invocations[n]) && invocation_args_ok(
                    d,
                    r.invocations[n],
                )) by {
                    reveal(invocation_physical);
                }
                assert(d.plans[r.invocations[n].plan as int].units.len()
                    == dx.plans@[r.invocations[n].plan as int].units@.len()) by {
                    reveal(PlanData::den);
                }
                bt.lemma_batch();
                assert forall|p: int, s: int, i: int|
                    0 <= p < x.contract.inputs.len() && 0 <= s < bt.den().len() && 0 <= i
                        < bt.den()[s].count && range_key(
                        x.binding.item_group,
                        x.binding.item_index,
                        0,
                    ) && 0 <= first_token_index(bt.den(), s) + i - first_token(x.binding)
                        < x.items() implies #[trigger] batched_request_pinned(
                    x,
                    bt.den(),
                    p,
                    s,
                    i,
                ) by {
                    lemma_port_held(dx, r, (k, n), sent(n), bt, x, (u, p, s, i));
                }
                lemma_picks_there(dx, r, (n, u), sent(n), bt, x, j.key_forms.parts);
            }
        }
    }
}

} // verus!
