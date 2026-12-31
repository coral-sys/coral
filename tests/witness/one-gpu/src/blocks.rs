//! **What the fills of a session of this deployment read** (`lemma_records_like`): the table's
//! bytes, and those of each token record's block. The engine's record check compared each block
//! with the values of the record's step: at every memory that holds the block, the plan's entry
//! facts hold. At one such memory each number of the block is a value of the step, and a number has
//! one form in bytes, so the values give the bytes back. What a block has at the places where no
//! value stands is each example's `past_values` (`told::lemma_past_values`).
#[cfg(verus_keep_ghost)]
use super::data::ValuePlace;
#[cfg(verus_keep_ghost)]
use super::deploy::*;
#[cfg(verus_keep_ghost)]
use super::plan_numbers::*;
#[cfg(verus_keep_ghost)]
use super::env::*;
#[cfg(verus_keep_ghost)]
use super::fit::{record_like, rows_like};
#[cfg(verus_keep_ghost)]
use super::fits::{lemma_parts, lemma_runs_on};
#[cfg(verus_keep_ghost)]
use super::host::bytes_in;
#[cfg(verus_keep_ghost)]
use super::is_run::OneParts;
#[cfg(verus_keep_ghost)]
use super::like::steps_like;
#[cfg(verus_keep_ghost)]
use super::kept_list::lemma_kept_list;
#[cfg(verus_keep_ghost)]
use super::rows::{lemma_row_cell, lemma_row_length, lemma_times, row_first};
#[cfg(verus_keep_ghost)]
use super::size::*;
#[cfg(verus_keep_ghost)]
use super::path_run::run_subs;
#[cfg(verus_keep_ghost)]
use super::plans::*;
#[cfg(verus_keep_ghost)]
use super::run::*;
#[cfg(verus_keep_ghost)]
use super::told::*;
#[cfg(verus_keep_ghost)]
use super::values::{bytes_there, lemma_num, lemma_plain, lemma_term};
#[cfg(verus_keep_ghost)]
use super::world::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::{
    control::{
        inbox_given::{inbox_given, part_item, part_taken},
        item_lines::lemma_item_lines,
        PageReusePolicy,
    },
    opened_ok::{lemma_opened_plan, opened_ok, plan_ok, OpenCtx},
    opened_plans::OpenedPlans,
    path::{
        for_reader::lemma_state_for_reader,
        groups::path_state,
        load_read::{lemma_load_read, lemma_records_whole},
        view::PathView,
    },
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::SubmittedAs;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_covers::lemma_plain_not_paged;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::step_across::lemma_over_keys;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::{
    byte_in,
    leaves::{client_fact, leaf_fact_ok, leaf_point_ok, made_env, LeafEnv},
    params_are,
    record_check::{
        block_checked, block_in, leaves_hold, part_in_memory, parts_cover, InboxPart,
        InvocationCheckInputs,
    },
};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::{
    lemma_host_owner, lemma_item_parts,
    listed::{lemma_listed_entries, lemma_listed_item, one_owner::lemma_same_item},
    occurrence, owner_id, Doing, LogOwner,
};
#[cfg(verus_keep_ghost)]
use coral_kernel_host::fill::{FillKernel, FillUnit};
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::args::ints_den;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::{asserts_den, AssertData, DeploymentData, PlanData};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::ids::BufferIx;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::Backend;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::contract_of;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View; // explicit: vstd's prelude also exports a `View` trait
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;
// The `@` of a slice: vstd's View trait, which the core's `View` type hides in the globs above.
#[cfg(verus_keep_ghost)]
use vstd::view::View as _;

verus! {

// ---------------------------------------------------------------- The values
/// The seven settings of step `s`.
pub open spec fn settings_nums(s: nat) -> Tensor {
    Seq::new(7, |i: int| setting_num(s, i) as real)
}

/// The client values that step `s` took in, by `v`: its position, its token and its settings.
pub open spec fn step_took(v: IMap<ValueId, Tensor>, s: nat) -> bool {
    &&& v[value_at(s, 1)] == seq![place_num(s) as real]
    &&& v[value_at(s, 0)] == seq![leaf_num(s) as real]
    &&& v[value_at(s, 2)] == settings_nums(s)
}

/// The name of batched request `r`'s step.
pub open spec fn batch_key(r: nat) -> ItemKey {
    ItemKey { group: -2, index: r as int }
}

/// The table's bytes.
// verus-lint: allow(bytes): the checkpoint's bytes, as the load's fill reads them
pub open spec fn table_bytes() -> Seq<u8> {
    Seq::new(16, |o: int| table_byte(o as nat))
}

/// Record `k`'s block.
// verus-lint: allow(bytes): the host's bytes, as the inbox holds them
pub open spec fn block_bytes(k: nat) -> Seq<u8> {
    Seq::new(block_len(), |o: int| block_byte(k, o as nat))
}

/// The token plan's block is one part: all bytes of the inbox.
pub open spec fn one_part() -> Seq<InboxPart> {
    seq![InboxPart { buffer: BufferIx(SOURCE), start: 0, end: block_len() as usize }]
}

// ---------------------------------------------------------------- Numbers back to bytes
/// Four bytes that read as a number below 256 are that number and three zeros, in the format of a
/// token and in that of a setting.
proof fn lemma_word_back(b: Seq<u8>, n: int, codec: u64)
    requires
        b.len() == 4 && 0 <= n < 256 && (codec == LEAF_FORMATS.1 || codec == LEAF_FORMATS.2),
        (one_codecs().decode)(CodecId(codec as nat), 0, seq![b]) == Scalar::Finite(n as real),
    ensures
        b[0] == n && b[1] == 0 && b[2] == 0 && b[3] == 0,
{
    assert(seq![b][0] == b);
    let (u, i) = (decode_word(WordKind::U32, b), decode_word(WordKind::I32, b));
    assert(u as real == n as real || i as real == n as real);
    assert(u == n || i == n);
    assert(le_u32(b) == n);
}

/// Eight bytes that read as a number below 256 are that number and seven zeros.
proof fn lemma_long_back(b: Seq<u8>, n: int)
    requires
        b.len() == 8 && 0 <= n < 256,
        (one_codecs().decode)(CodecId(LEAF_FORMATS.0 as nat), 0, seq![b]) == Scalar::Finite(
            n as real,
        ),
    ensures
        b[0] == n,
        forall|i: int| 1 <= i < 8 ==> b[i] == 0,
{
    assert(seq![b][0] == b);
    let (lo, hi) = (b.subrange(0, 4), b.subrange(4, 8));
    assert(decode_word(WordKind::I64, b) as real == n as real);
    assert(decode_word(WordKind::I64, b) == n);
    assert(0 <= le_u32(lo) < 4294967296 && 0 <= le_u32(hi) < 4294967296);
    assert(le_u64(b) == n);
    assert(le_u32(hi) == 0 && le_u32(lo) == n);
    assert(lo[0] == b[0] && lo[1] == b[1] && lo[2] == b[2] && lo[3] == b[3]);
    assert(hi[0] == b[4] && hi[1] == b[5] && hi[2] == b[6] && hi[3] == b[7]);
}

// ---------------------------------------------------------------- The block
/// A memory that holds the block where record `k`'s inbox is, and nothing else.
// verus-lint: allow(bytes): the block's bytes, which the example compares one by one
pub(crate) open spec fn block_mem(k: nat, block: Seq<u8>) -> Mem {
    let a = run_args(k).base[BufferId(SOURCE as nat)];
    Mem {
        bytes: IMap::new(
            |x: Addr| x.device == a.device && 0 <= x.offset - a.offset < block.len(),
            |x: Addr| block[x.offset - a.offset],
        ),
    }
}

/// It does.
pub(crate) proof fn lemma_block_mem(k: nat, block: Seq<u8>)
    requires
        0 < k < n_records() && block.len() == block_len(),
    ensures
        block_in(block_mem(k, block), run_args(k), one_part(), block),
        bytes_there(block_mem(k, block), run_args(k), SOURCE as nat, block),
{
    lemma_run_args(k);
    let (m, a) = (block_mem(k, block), run_args(k));
    assert(a.base.contains_key(BufferId(SOURCE as nat)));
    assert forall|o: int| 0 <= o < block_len() implies byte_in(
        m,
        addr_plus(a.base[BufferId(SOURCE as nat)], o),
        #[trigger] block[o],
    ) by {}
    reveal(bytes_there);
    assert(part_in_memory(m, a, one_part()[0], block)) by {
        reveal(part_in_memory);
        assert forall|i: int| 0 <= i < block_len() implies byte_in(
            m,
            addr_plus(a.base[BufferId(SOURCE as nat)], i - 0),
            #[trigger] block[i],
        ) by {}
    }
    reveal(block_in);
}

/// What the record check says of client fact `x`, at one memory that holds the block.
proof fn lemma_fact_there(block: Seq<u8>, m: InvocationCheckInputs, mem: Mem, a: Args, x: int)
    requires
        leaves_hold(block, m) && block_in(mem, a, m.parts, block) && params_are(m.params, a)
            && m.carried.len() == 0,
        0 <= x < m.leaves.facts.len() && client_fact(m.leaves.graph, m.leaves.facts[x]),
    ensures
        leaf_fact_ok(made_env(m.leaves, mem, a), m.leaves.facts[x].den()),
{
    reveal(leaves_hold);
    assert(!m.carried.contains(x as usize));
}

/// What that is at one point, which names element `e` of value `id`.
proof fn lemma_point_there(
    env: LeafEnv,
    a: MemAssert,
    view: View,
    t: TargetName,
    q: Point,
    id: ValueId,
    e: int,
    v: Tensor,
)
    requires
        leaf_fact_ok(env, a) && a == (MemAssert::Stores { view, target: t }),
        in_box(env.args, q, view.rank, view.bounds) && view.guards.len() == 0,
        target_id(env.mem, env.args, env.names, t, q) == Some((id, e)),
        env.env.contains_key(id) ==> env.env[id] == Outcome::Ok(v),
    ensures
        0 <= e < v.len() && view_scalar(env.cx, env.mem, env.args, view, q) == Some(
            Scalar::Finite(v[e]),
        ),
{
    reveal(leaf_fact_ok);
    match a {
        MemAssert::Stores { view: w, target: u } => {
            assert(w == view && u == t);
            assert(in_box(env.args, q, w.rank, w.bounds));
            assert(leaf_point_ok(env, w, u, q));
            assert(guards_hold(env.mem, env.args, q, w.guards));
            assert(stores_at(env.cx, env.mem, env.args, env.names, w, u, env.env, q));
        },
        _ => {},
    }
}

/// The point of number `e` of row `r`: it lies in the box, and node `n` of the row's step is named
/// there.
proof fn lemma_number_point(k: nat, r: nat, mem: Mem, names: Names, p: ValuePlace, n: nat, e: int)
    requires
        0 < k < n_records() && r < n_rows(k) && 0 <= e < p.count,
    ensures
        in_box(run_args(k), seq![r as int, 0, e], 3, value_view(p, row_count(), false).bounds),
        names.contains_key(batch_key(r)) && names[batch_key(r)] == StepId(step_at(k, r))
            ==> target_id(mem, run_args(k), names, row_name(n), seq![r as int, 0, e]) == Some(
            (value_at(step_at(k, r), n), e),
        ),
{
    lemma_run_args(k);
    let a = run_args(k);
    let q: Point = seq![r as int, 0, e];
    let bounds = value_view(p, row_count(), false).bounds;
    let row = Var::Param(rows_param());
    let rows = n_rows(k) as int;
    assert(var_val(a, q, row) == Some(rows));
    lemma_term(a, q, 0, 1, row, rows);
    lemma_num(a, q, 1);
    lemma_num(a, q, p.count as int);
    assert forall|i: int|
        #![trigger eval_linear(a, q, bounds[i])]
        0 <= i < 3 implies match eval_linear(a, q, bounds[i]) {
        Some(b) => 0 <= q[i] < b,
        None => false,
    } by {
        assert(i == 0 || i == 1 || i == 2);
    }
    lemma_num(a, q, -2);
    lemma_term(a, q, 0, 1, dim(0), r as int);
    lemma_term(a, q, 0, 1, dim(2), e);
    lemma_plain(mem, a, q, num(-2));
    lemma_plain(mem, a, q, term(0, 1, dim(0)));
    lemma_plain(mem, a, q, term(0, 1, dim(2)));
}

/// A fact that names node 0, 1 or 2 is on a client leaf.
proof fn lemma_client_fact(f: AssertData, p: ValuePlace, n: nat)
    requires
        n < 3 && f.den() == states(p, row_count(), row_name(n)),
    ensures
        client_fact(one_graph(), f),
{
    reveal(AssertData::den);
    assert(one_graph().nodes.contains_key(node_id(n)));
    assert(one_kinds()[n as int] == OpKind::ClientInput);
    lemma_plain_not_paged(f);
}

/// The number that a value's view reads at a point of row `r` is the one that the block's bytes
/// there mean.
proof fn lemma_cell_reads(
    cx: CodecEnv,
    mem: Mem,
    a: Args,
    p: ValuePlace,
    items: Linear,
    r: nat,
    e: int,
    block: Seq<u8>,
    x: Scalar,
)
    requires
        bytes_there(mem, a, p.buffer as nat, block),
        0 <= row_first(p, r as int) && 0 < p.width && row_first(p, r as int) + p.width * p.count
            <= block.len() && 0 <= e < p.count,
        view_scalar(cx, mem, a, value_view(p, items, false), seq![r as int, 0, e]) == Some(x),
    ensures
        ({
            let o = row_first(p, r as int) + p.width * e;
            (cx.decode)(CodecId(p.codec as nat), 0, seq![block.subrange(o, o + p.width)]) == x
        }),
{
    let (view, q) = (value_view(p, items, false), seq![r as int, 0, e]);
    lemma_row_cell(mem, a, p, q, block);
    lemma_num(a, q, 0);
    let o = row_first(p, r as int) + p.width * e;
    let b = block.subrange(o, o + p.width);
    assert(view.cells.len() == 1 && view.cells[0] == value_cell(p));
    assert(Seq::new(view.cells.len(), |i: int| cell_value(mem, a, q, view.cells[i]).unwrap())
        =~= seq![b]);
}

/// What a block was checked for, as the record check says it of record `k`: the example's inbox and
/// arguments, the record's steps as the rows' names, and the values `v`.
// verus-lint: allow(bytes): the block's bytes, as the record check holds them
#[verifier::opaque]
spec fn made_for(
    k: nat,
    block: Seq<u8>,
    m: InvocationCheckInputs,
    v: IMap<ValueId, Tensor>,
) -> bool {
    &&& leaves_hold(block, m) && m.parts == one_part() && ints_den(m.params) == run_args(k).ints
        && m.carried.len() == 0
    &&& m.leaves.cx == one_codecs() && m.leaves.graph == one_graph()
    &&& forall|r: nat|
        r < n_rows(k) ==> m.leaves.names.contains_key(#[trigger] batch_key(r))
            && m.leaves.names[batch_key(r)] == StepId(step_at(k, r))
    &&& forall|id: ValueId| #[trigger]
        m.leaves.values.contains_key(id) ==> m.leaves.values[id] == Outcome::Ok(v[id])
}

/// What the record check of a block gives a point's proof: fact `x` at the memory with the block,
/// the name of row `r`, and the value of the row's node `n`.
proof fn lemma_block_fact(
    k: nat,
    r: nat,
    block: Seq<u8>,
    m: InvocationCheckInputs,
    v: IMap<ValueId, Tensor>,
    x: int,
    p: ValuePlace,
    n: nat,
)
    requires
        0 < k < n_records() && r < n_rows(k) && block.len() == block_len() && made_for(
            k,
            block,
            m,
            v,
        ),
        0 <= x < m.leaves.facts.len() && m.leaves.facts[x].den() == states(
            p,
            row_count(),
            row_name(n),
        ),
        n < 3,
    ensures
        leaf_fact_ok(made_env(m.leaves, block_mem(k, block), run_args(k)), m.leaves.facts[x].den()),
        m.leaves.cx == one_codecs() && m.leaves.names.contains_key(batch_key(r))
            && m.leaves.names[batch_key(r)] == StepId(step_at(k, r)),
        ({
            let id = value_at(step_at(k, r), n);
            m.leaves.values.contains_key(id) ==> m.leaves.values[id] == Outcome::Ok(v[id])
        }),
{
    let (mem, a) = (block_mem(k, block), run_args(k));
    reveal(made_for);
    assert(m.leaves.names.contains_key(batch_key(r)));
    lemma_block_mem(k, block);
    lemma_client_fact(m.leaves.facts[x], p, n);
    assert(params_are(m.params, a)) by {
        reveal(params_are);
    }
    lemma_fact_there(block, m, mem, a, x);
}

/// The memory with the block reads number `e` of the step's value at the point that names it, of
/// row `r`.
proof fn lemma_block_scalar(
    k: nat,
    r: nat,
    block: Seq<u8>,
    m: InvocationCheckInputs,
    v: IMap<ValueId, Tensor>,
    x: int,
    p: ValuePlace,
    n: nat,
    e: int,
)
    requires
        0 < k < n_records() && r < n_rows(k) && block.len() == block_len() && made_for(
            k,
            block,
            m,
            v,
        ),
        0 <= x < m.leaves.facts.len() && m.leaves.facts[x].den() == states(
            p,
            row_count(),
            row_name(n),
        ),
        n < 3 && 0 <= e < p.count,
    ensures
        e < v[value_at(step_at(k, r), n)].len(),
        view_scalar(
            one_codecs(),
            block_mem(k, block),
            run_args(k),
            value_view(p, row_count(), false),
            seq![r as int, 0, e],
        ) == Some(Scalar::Finite(v[value_at(step_at(k, r), n)][e])),
{
    let (mem, a, id) = (block_mem(k, block), run_args(k), value_at(step_at(k, r), n));
    lemma_block_fact(k, r, block, m, v, x, p, n);
    lemma_number_point(k, r, mem, m.leaves.names, p, n, e);
    lemma_value_view(p, row_count());
    lemma_point_there(
        made_env(m.leaves, mem, a),
        m.leaves.facts[x].den(),
        value_view(p, row_count(), false),
        row_name(n),
        seq![r as int, 0, e],
        id,
        e,
        v[id],
    );
}

/// The two fields of a value's view that a point's proof reads.
proof fn lemma_value_view(p: ValuePlace, items: Linear)
    ensures
        value_view(p, items, false).rank == 3 && value_view(p, items, false).guards.len() == 0,
{
}

/// **Number `e` of the value at row `r` of place `p` of the block is the step's**: what the record
/// check says of the entry fact that names node `n` there.
proof fn lemma_block_number(
    k: nat,
    r: nat,
    block: Seq<u8>,
    m: InvocationCheckInputs,
    v: IMap<ValueId, Tensor>,
    x: int,
    p: ValuePlace,
    n: nat,
    e: int,
)
    requires
        0 < k < n_records() && r < n_rows(k) && block.len() == block_len() && made_for(
            k,
            block,
            m,
            v,
        ),
        0 <= x < m.leaves.facts.len() && m.leaves.facts[x].den() == states(
            p,
            row_count(),
            row_name(n),
        ),
        n < 3 && p.buffer == SOURCE && 0 <= row_first(p, r as int) && 0 < p.width && row_first(
            p,
            r as int,
        ) + p.width * p.count <= block_len(),
        0 <= e < p.count,
    ensures
        e < v[value_at(step_at(k, r), n)].len(),
        ({
            let o = row_first(p, r as int) + p.width * e;
            (one_codecs().decode)(CodecId(p.codec as nat), 0, seq![block.subrange(o, o + p.width)])
                == Scalar::Finite(v[value_at(step_at(k, r), n)][e])
        }),
{
    lemma_block_mem(k, block);
    lemma_block_scalar(k, r, block, m, v, x, p, n, e);
    let x = Scalar::Finite(v[value_at(step_at(k, r), n)][e]);
    lemma_cell_reads(
        one_codecs(),
        block_mem(k, block),
        run_args(k),
        p,
        row_count(),
        r,
        e,
        block,
        x,
    );
}

/// The token plan's entry facts about the client's words (`LEAF_FACTS`).
proof fn lemma_token_entry()
    ensures
        ({
            let e = token_execution_plan().entry;
            &&& e.len() >= 4 && e[LEAF_FACTS.0 as int] == states(
                position_place(SOURCE),
                row_count(),
                row_name(1),
            )
            &&& e[LEAF_FACTS.1 as int] == states(token_place(SOURCE), row_count(), row_name(0))
                && e[LEAF_FACTS.2 as int] == states(
                settings_place(SOURCE),
                row_count(),
                row_name(2),
            )
        }),
{
}

/// The entry facts of a block that was checked for the token plan have these three.
#[verifier::opaque]
spec fn client_facts(facts: Seq<AssertData>) -> bool {
    &&& facts.len() >= 4 && facts[LEAF_FACTS.0 as int].den() == states(
        position_place(SOURCE),
        row_count(),
        row_name(1),
    )
    &&& facts[LEAF_FACTS.1 as int].den() == states(token_place(SOURCE), row_count(), row_name(0))
        && facts[LEAF_FACTS.2 as int].den() == states(
        settings_place(SOURCE),
        row_count(),
        row_name(2),
    )
}

/// So the token plan's entry facts are.
proof fn lemma_entry_facts(facts: Seq<AssertData>)
    requires
        asserts_den(facts) == token_execution_plan().entry,
    ensures
        client_facts(facts),
{
    lemma_token_entry();
    let ds = asserts_den(facts);
    assert(ds.len() == facts.len());
    assert(ds[1] == facts[1].den() && ds[2] == facts[2].den() && ds[3] == facts[3].den());
    reveal(client_facts);
}

/// Every step of record `k` took in what the example says.
spec fn rows_took(v: IMap<ValueId, Tensor>, k: nat) -> bool {
    forall|r: nat| r < n_rows(k) ==> step_took(v, #[trigger] step_at(k, r))
}

/// The eight bytes of row `r`'s position.
proof fn lemma_position_back(
    k: nat,
    r: nat,
    block: Seq<u8>,
    m: InvocationCheckInputs,
    v: IMap<ValueId, Tensor>,
)
    requires
        0 < k < n_records() && r < n_rows(k) && block.len() == block_len() && made_for(
            k,
            block,
            m,
            v,
        ) && client_facts(m.leaves.facts) && rows_took(v, k),
    ensures
        forall|o: int|
            POSITION_AT + 8 * r <= o < POSITION_AT + 8 * r + 8 ==> #[trigger] block[o]
                == block_byte(k, o as nat),
{
    reveal(client_facts);
    let (p, s, at) = (position_place(SOURCE), step_at(k, r), POSITION_AT + 8 * r);
    assert(step_took(v, s));
    lemma_rows_full(k);
    lemma_row_bytes(k, r);
    lemma_times(p.stride as int, 8, r as int);
    lemma_row_length(p, 8, 1, 8);
    assert(p.width * 0 == 0);
    lemma_block_number(k, r, block, m, v, LEAF_FACTS.0 as int, p, 1, 0);
    let b = block.subrange(at, at + 8);
    lemma_long_back(b, place_num(s));
    assert forall|o: int| at <= o < at + 8 implies #[trigger] block[o] == block_byte(
        k,
        o as nat,
    ) by {
        assert(block[o] == b[o - at]);
    }
}

/// The four bytes of the word in the token's leaf of row `r`.
proof fn lemma_token_back(
    k: nat,
    r: nat,
    block: Seq<u8>,
    m: InvocationCheckInputs,
    v: IMap<ValueId, Tensor>,
)
    requires
        0 < k < n_records() && r < n_rows(k) && block.len() == block_len() && made_for(
            k,
            block,
            m,
            v,
        ) && client_facts(m.leaves.facts) && rows_took(v, k),
    ensures
        forall|o: int|
            TOKEN_AT + 4 * r <= o < TOKEN_AT + 4 * r + 4 ==> #[trigger] block[o] == block_byte(
                k,
                o as nat,
            ),
{
    reveal(client_facts);
    let (p, s, at) = (token_place(SOURCE), step_at(k, r), TOKEN_AT + 4 * r);
    assert(step_took(v, s));
    lemma_rows_full(k);
    lemma_times(p.stride as int, 4, r as int);
    lemma_row_length(p, 4, 1, 4);
    assert(p.width * 0 == 0);
    lemma_block_number(k, r, block, m, v, LEAF_FACTS.1 as int, p, 0, 0);
    let b = block.subrange(at, at + 4);
    lemma_word_back(b, leaf_num(s), p.codec);
    lemma_leaf_back(k, r, b);
    assert forall|o: int| at <= o < at + 4 implies #[trigger] block[o] == block_byte(
        k,
        o as nat,
    ) by {
        assert(block[o] == b[o - at]);
        assert(b[o - at] == block_byte(k, (TOKEN_AT + 4 * r + (o - at)) as nat));
    }
}

/// The four bytes of setting `e` of row `r`.
proof fn lemma_setting_back(
    k: nat,
    r: nat,
    block: Seq<u8>,
    m: InvocationCheckInputs,
    v: IMap<ValueId, Tensor>,
    e: int,
)
    requires
        0 < k < n_records() && r < n_rows(k) && block.len() == block_len() && made_for(
            k,
            block,
            m,
            v,
        ) && client_facts(m.leaves.facts) && rows_took(v, k),
        0 <= e < 7,
    ensures
        forall|o: int|
            SETTINGS_AT + 28 * r + 4 * e <= o < SETTINGS_AT + 28 * r + 4 * e + 4
                ==> #[trigger] block[o] == block_byte(k, o as nat),
{
    reveal(client_facts);
    let (p, s, at) = (settings_place(SOURCE), step_at(k, r), SETTINGS_AT + 28 * r + 4 * e);
    assert(step_took(v, s));
    lemma_rows_full(k);
    lemma_times(p.stride as int, 28, r as int);
    lemma_times(p.width as int, 4, e);
    lemma_row_length(p, 4, 7, 28);
    lemma_block_number(k, r, block, m, v, LEAF_FACTS.2 as int, p, 2, e);
    let b = block.subrange(at, at + 4);
    lemma_row_bytes(k, r);
    lemma_word_back(b, setting_num(s, e), p.codec);
    assert forall|o: int| at <= o < at + 4 implies #[trigger] block[o] == block_byte(
        k,
        o as nat,
    ) by {
        assert(block[o] == b[o - at]);
        assert(at % 4 == 0);
        assert(o - at == 0 || o - at == 1 || o - at == 2 || o - at == 3);
    }
}

/// **A block that was checked for record `k`'s steps is the example's**: each byte is one of a
/// row's position, token or settings, or stands where no value does.
proof fn lemma_block_back(
    k: nat,
    block: Seq<u8>,
    m: InvocationCheckInputs,
    v: IMap<ValueId, Tensor>,
)
    requires
        0 < k < n_records() && block.len() == block_len() && made_for(k, block, m, v)
            && client_facts(m.leaves.facts) && rows_took(v, k) && past_values(k, block),
    ensures
        block == block_bytes(k),
{
    lemma_rows_full(k);
    assert forall|o: int| 0 <= o < block_len() implies block[o] == block_bytes(k)[o] by {
        if POSITION_AT <= o < POSITION_AT + 8 * ROWS {
            lemma_position_back(k, ((o - POSITION_AT) / 8) as nat, block, m, v);
        } else if TOKEN_AT <= o < TOKEN_AT + 4 * ROWS {
            lemma_token_back(k, ((o - TOKEN_AT) / 4) as nat, block, m, v);
        } else if SETTINGS_AT <= o < SETTINGS_AT + 28 * ROWS {
            let r = ((o - SETTINGS_AT) / 28) as nat;
            let e = (o - SETTINGS_AT - 28 * r) / 4;
            lemma_setting_back(k, r, block, m, v, e);
        }
        assert(block[o] == block_byte(k, o as nat));
    }
    assert(block =~= block_bytes(k));
}

// ---------------------------------------------------------------- One fill a record
/// What the path says of item `i` of record `k`: it is a part of one of the record's events, on its
/// row.
proof fn lemma_item_event<B: Backend>(p: PathView<B, FillKernel>, r: Run, k: nat, i: int)
    requires
        path_state(p, one_d()) && p.lists.2 == run_subs() && steps_like(r),
        k < n_records() && k < p.lists.0.len() && 0 <= i < p.lists.0[k as int].ws.len(),
    ensures
        ({
            let w = p.lists.0[k as int].ws[i];
            &&& p.lists.0[k as int].k == k && w.unit < n_units(k)
            &&& w.local < contract_of(one_d(), plan_of(k), w.unit as int).events.len()
            &&& parts(one_d(), r, occurrence(k, w)).contains(owner_id(p.sides, w.owner))
        }),
{
    hide(one_d);
    lemma_runs_on();
    lemma_state_for_reader(p, one_d());
    lemma_records_whole(p, one_d());
    lemma_run_record(k);
    assert(p.lists.2[k as int] == run_subs()[k as int]);
    assert(r.invocations[k as int] == run_invocation(k));
    lemma_item_lines(
        one_d(),
        p.sides,
        (p.host, p.opened.0),
        (p.lists.0, p.lists.2),
        r,
        (k as int, i),
        run_mem(0),
    );
}

/// Event `j`'s contract has one event.
pub(crate) proof fn lemma_one_event(j: nat)
    requires
        j < n_events(),
    ensures
        contract_of(one_d(), plan_of(record_of(j)), unit_of(j) as int).events.len() == 1,
{
    hide(one_d);
    lemma_runs_on();
    assert(event_right(one_d(), j));
    reveal(event_right);
}

/// A host unit of record `k` is unit 0, on the row of the host that fills.
proof fn lemma_fill_item<B: Backend>(p: PathView<B, FillKernel>, k: nat, i: int)
    requires
        path_state(p, one_d()) && rows_like(p.sides) && p.lists.2 == run_subs(),
        k < n_records() && k < p.lists.0.len() && 0 <= i < p.lists.0[k as int].ws.len()
            && p.lists.0[k as int].ws[i].work is Host,
    ensures
        p.lists.0[k as int].ws[i].unit == 0 && p.lists.0[k as int].ws[i].local == 0
            && p.lists.0[k as int].ws[i].owner == LogOwner::Host(0),
{
    hide(one_d);
    let d = one_d();
    let w = p.lists.0[k as int].ws[i];
    let r = Run { invocations: run_records(), ..arbitrary() };
    lemma_item_event(p, r, k, i);
    lemma_runs_on();
    lemma_unit_at(k, w.unit as nat);
    let j = event_at(k, w.unit as nat);
    lemma_event_in(d, r, j);
    lemma_one_event(j);
    lemma_item_parts(p.sides, k, w);
    assert(owner_id(p.sides, w.owner) == row_of(j));
    lemma_state_for_reader(p, d);
    lemma_listed_item(p.host, p.sides, p.lists, d, k as int, i);
    lemma_host_owner(p.sides, w.owner->Host_0);
}

/// So a record has one host unit at most.
proof fn lemma_one_fill<B: Backend>(p: PathView<B, FillKernel>, k: nat, i: int, i2: int)
    requires
        path_state(p, one_d()) && rows_like(p.sides) && p.lists.2 == run_subs(),
        k < n_records() && k < p.lists.0.len(),
        0 <= i < p.lists.0[k as int].ws.len() && p.lists.0[k as int].ws[i].work is Host,
        0 <= i2 < p.lists.0[k as int].ws.len() && p.lists.0[k as int].ws[i2].work is Host,
    ensures
        i == i2,
{
    hide(one_d);
    let x = p.lists.0[k as int];
    lemma_fill_item(p, k, i);
    lemma_fill_item(p, k, i2);
    lemma_state_for_reader(p, one_d());
    lemma_records_whole(p, one_d());
    lemma_listed_entries(p.host, p.sides, p.lists, one_d());
    lemma_item_parts(p.sides, x.k, x.ws[i]);
    lemma_item_parts(p.sides, x.k, x.ws[i2]);
    lemma_same_item(x.k, x.ws, i, i2);
}

// ---------------------------------------------------------------- What the state holds
/// **What the state holds that its fills' bytes are read from**: its records, token records after
/// the load, the values that its steps took in, the token plan's one inbox, what the state says of
/// the words past the settings, and the table's bytes as verified startup has them.
pub open spec fn blocks_values<P: PageReusePolicy, B: Backend, W>(
    x: OneParts<P, B, W>,
    c: OpenCtx,
) -> bool {
    &&& x.startup.d == one_d() && c.deployment == one_d() && c.policy_env == one_env()
        && opened_ok::<B, FillKernel>(x.path.opened.0, c, x.path.host.0)
    &&& rows_like(x.path.sides) && x.path.next == n_records() && x.path.lists.2 == run_subs()
    &&& x.kinds.len() == n_records() && forall|k: int|
        0 < k < n_records() ==> (#[trigger] x.kinds[k]) is Tokens
    &&& forall|s: nat| 1 <= s < n_steps() ==> #[trigger] step_took(x.took.values, s)
    &&& x.path.opened.0.spec_plans()[TOKEN_PLAN as int].spec_table_places().parts@ == one_part()
        && feed_there(x)
    &&& x.path.load.facts == seq![(BufferId(TABLE_SOURCE as nat), table_bytes())]
}

/// The source of record `k`'s fill, in the example.
proof fn lemma_source_bytes(k: nat)
    requires
        k < n_records(),
    ensures
        bytes_in(first_event(k), name_slot(k)) == if k == 0 {
            table_bytes()
        } else {
            block_bytes(k)
        },
{
    assert(bytes_in(first_event(k), name_slot(k)) =~= if k == 0 {
        table_bytes()
    } else {
        block_bytes(k)
    });
}

/// Plan 1 of plan data is what its denotation says.
proof fn lemma_plan_entry(raw: DeploymentData)
    requires
        raw.den().plans.len() == 2,
    ensures
        raw.plans@.len() == 2 && asserts_den(raw.plans@[TOKEN_PLAN as int].entry@)
            == raw.den().plans[TOKEN_PLAN as int].entry && raw.reference_graph.den()
            == raw.den().reference_graph,
{
    assert(raw.den().plans.len() == raw.plans@.len());
    assert(raw.den().plans[TOKEN_PLAN as int] == raw.plans@[TOKEN_PLAN as int].den());
    reveal(PlanData::den);
}

/// The token plan as it opened states the plan's entry facts, over the deployment's graph and
/// number formats.
proof fn lemma_token_plan<B: Backend>(o: OpenedPlans<FillUnit>, c: OpenCtx, h: FillKernel)
    requires
        c.deployment == one_d() && c.policy_env == one_env() && opened_ok::<B, FillKernel>(o, c, h),
    ensures
        o.spec_plans().len() == 2,
        client_facts(o.spec_plans()[TOKEN_PLAN as int].spec_plan_entry_facts().facts()),
        o.spec_plans()[TOKEN_PLAN as int].spec_plan_entry_facts().graph() == one_graph()
            && o.spec_plans()[TOKEN_PLAN as int].spec_plan_entry_facts().cx() == one_codecs(),
{
    hide(one_d);
    lemma_parts();
    assert(c.raw.den() == one_d() && o.spec_plans().len() == c.raw.plans@.len()) by {
        reveal(opened_ok);
    }
    lemma_plan_entry(c.raw);
    lemma_opened_plan::<B, FillKernel>(o, c, h, TOKEN_PLAN as int);
    assert(o.spec_plans()[TOKEN_PLAN as int].spec_plan_entry_facts().facts()
        == c.raw.plans@[TOKEN_PLAN as int].entry@
        && o.spec_plans()[TOKEN_PLAN as int].spec_plan_entry_facts().graph()
        == c.raw.reference_graph.den()
        && o.spec_plans()[TOKEN_PLAN as int].spec_plan_entry_facts().cx() == c.policy_env.codecs)
        by {
        reveal(plan_ok);
    }
    lemma_entry_facts(o.spec_plans()[TOKEN_PLAN as int].spec_plan_entry_facts().facts());
}

/// Record `k` as it was submitted, for a token record.
proof fn lemma_token_sub(k: nat)
    requires
        0 < k < n_records(),
    ensures
        run_subs()[k as int].plan == TOKEN_PLAN && run_subs()[k as int].args == run_args(k)
            && run_subs()[k as int].names == run_names(k),
        run_subs()[k as int].steps == steps_of(k),
        forall|r: nat|
            r < n_rows(k) ==> run_names(k).contains_key(#[trigger] batch_key(r)) && run_names(
                k,
            )[batch_key(r)] == StepId(step_at(k, r)),
{
}

/// Each record runs one of the two plans.
proof fn lemma_sub_plans()
    ensures
        forall|j: int|
            0 <= j < n_records() ==> (#[trigger] run_subs()[j]).plan == plan_of(j as nat),
{
}

/// A row's step is one of the run's, after the load's.
proof fn lemma_step_there(k: nat, r: nat)
    requires
        0 < k < n_records() && r < n_rows(k),
    ensures
        1 <= step_at(k, r) < n_steps(),
{
}

/// A token record's fill read the record's block.
proof fn lemma_token_fill<P: PageReusePolicy, B: Backend, W>(
    x: OneParts<P, B, W>,
    c: OpenCtx,
    k: nat,
    i: int,
)
    requires
        x.state_holds() && path_state(x.path, one_d()) && blocks_values(x, c),
        0 < k < n_records() && 0 <= i < x.path.lists.0[k as int].ws.len()
            && x.path.lists.0[k as int].ws[i].work is Host,
    ensures
        x.path.lists.0[k as int].ws[i].work->Host_from@ == block_bytes(k),
{
    hide(one_d);
    let rec = x.path.lists.0[k as int];
    lemma_token_sub(k);
    let (m, block) = x.lemma_block_read(k as int);
    lemma_token_plan::<B>(x.path.opened.0, c, x.path.host.0);
    lemma_sub_plans();
    lemma_kept_list(x, c, k);
    // The block was compared under the names of the rows alone. The record's own have the kept
    // outputs beside them, under other keys.
    if let SubmittedAs::Tokens(b) = x.kinds[k as int] {
        lemma_over_keys(x.path.lists.2[k as int].names, b, m.leaves.names, kept_before(k));
    }
    assert(block.len() == block_len() && leaves_hold(block, m)) by {
        reveal(block_checked);
        reveal(parts_cover);
    }
    assert(made_for(k, block, m, x.took.values)) by {
        reveal(made_for);
    }
    assert(rows_took(x.took.values, k)) by {
        assert forall|r: nat| r < n_rows(k) implies step_took(
            x.took.values,
            #[trigger] step_at(k, r),
        ) by {
            lemma_step_there(k, r);
        }
    }
    reveal(inbox_given);
    assert(part_taken(rec.frame, rec.ws, m.parts[0], block));
    reveal(part_taken);
    let h = choose|h: int| #[trigger] part_item(rec.frame, rec.ws, m.parts[0], block, h);
    reveal(part_item);
    lemma_one_fill(x.path, k, i, h);
    assert(block.subrange(0, block_len() as int) =~= block);
    lemma_past_values(x, k, i, block);
    lemma_block_back(k, block, m, x.took.values);
}

/// **Each record went out whole, and its fill read the example's bytes**: the middle line of
/// `fit::state_like`.
pub proof fn lemma_records_like<P: PageReusePolicy, B: Backend, W>(x: OneParts<P, B, W>, c: OpenCtx)
    requires
        x.state_holds() && path_state(x.path, one_d()),
        blocks_values(x, c),
    ensures
        x.path.lists.0.len() == n_records(),
        forall|k: int| 0 <= k < n_records() ==> record_like(#[trigger] x.path.lists.0[k], k as nat),
{
    hide(one_d);
    let p = x.path;
    lemma_records_whole(p, one_d());
    assert forall|k: int| 0 <= k < n_records() implies record_like(
        #[trigger] p.lists.0[k],
        k as nat,
    ) by {
        lemma_source_bytes(k as nat);
        let rec = p.lists.0[k];
        assert forall|i: int| 0 <= i < rec.ws.len() implies ((
        #[trigger] rec.ws[i]).work matches Doing::Host { from, .. } ==> from@ == bytes_in(
            first_event(k as nat),
            name_slot(k as nat),
        )) by {
            if rec.ws[i].work is Host {
                if k == 0 {
                    let h = lemma_load_read(p, one_d(), 0);
                    lemma_one_fill(p, 0, i, h);
                } else {
                    lemma_token_fill(x, c, k as nat, i);
                }
            }
        }
    }
}

} // verus!
