//! **The outputs that a session of the example wrote down are the run's** (`world::run_emission`),
//! and the bytes that the host read are the tokens' (`ran::words_like`).
//!
//! A running session is asked for one thing here: the number that each output means. Everything
//! else about an output follows from what the engine keeps of it
//! (`ExecutionParts::lemma_emission_says`): which record and step it is of, which exit fact and
//! which read, and that its number is what the read's bytes say. Eight bytes are one number only,
//! so the number gives the bytes back.
#[cfg(verus_keep_ghost)]
use {
    super::data::one_words,
    super::deploy::*,
    super::plan_numbers::*,
    super::env::*,
    super::fits::{lemma_contract_at, lemma_parts, lemma_unit_contract, lemma_unit_contracts},
    super::host::*,
    super::is_run::OneParts,
    super::kinds::{row_len, rows_here},
    super::linked::*,
    super::ran::words_like,
    super::plans::*,
    super::run::*,
    super::size::ROWS,
    super::told::*,
    super::values::{lemma_num, lemma_term, lemma_terms},
    super::world::*,
    coral_decode_rules::token::rule::{lemma_node, lemma_token_links},
    coral_runtime_execution::session::{
        control::PageReusePolicy,
        host_read::listed_read,
        names::SubmittedAs,
        startup_gives::sem_of,
        path::{for_reader::lemma_read_back_from, groups::read_back},
    },
    coral_runtime_session::execution_state::built_of::output_step::{
        lemma_output_not_of_load, lemma_output_of_rows,
    },
    coral_runtime_table_checks::staged_facts::record_picks::{
        output_count_before, gives, output_step,
    },
    coral_runtime_runner::runner::record::kept::LoggedHostRead,
    coral_plan_ir::plugin::decode::DecodeSpec,
    coral_plan_devices::host_reads::{holds_view, host_read_unit},
    coral_plan_verifier::output_fact::{dense_rows, output_fact_ok, OutputFact},
    coral_runtime_plugin::plugin::{backend::Backend, step_rule::emitted_at, StepRule},
    coral_spec::execution::plan_verifier::*,
    coral_spec::execution::kernel_contract::*,
    coral_spec::model::eval::{CodecEnv, CodecId, Scalar, Tensor},
    coral_spec::model::graph::*,
    coral_spec::execution::memory::*,
    coral_spec::execution::run::{Emission, EventRef},
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::HostWorkEntry;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::Served;
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::{numel, TensorCodec, TensorDataV};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::lemma_fundamental_div_mod_converse,
    mul::{lemma_mul_basics, lemma_mul_inequality, lemma_mul_is_commutative, lemma_mul_nonzero},
};
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _;

verus! {

// ---------------------------------------------------------------- Eight bytes and their number
/// The eight bytes of step `s`'s token, at its row of its record's outbox.
// verus-lint: allow(bytes): the outbox's host bytes, as `HostWorkEntry` holds them
pub open spec fn token_bytes(s: nat) -> Seq<u8> {
    Seq::new(8, |o: int| token_byte(step_record(s), (8 * step_row(s) + o) as nat))
}

/// Row `r` of the bytes `b`, eight a row.
// verus-lint: allow(bytes): the outbox's host bytes, as `HostWorkEntry` holds them
pub open spec fn row_bytes(b: Seq<u8>, r: nat) -> Seq<u8> {
    b.subrange(8 * r as int, 8 * r as int + 8)
}

/// Where a step of a record's row stands, and back.
proof fn lemma_step_here(k: nat, r: nat)
    requires
        0 < k < n_records() && r < n_rows(k),
    ensures
        1 <= step_at(k, r) < n_steps() && step_record(step_at(k, r)) == k && step_row(step_at(k, r))
            == r,
{
}

/// Four bytes whose number is 0 are 0, and those whose number is 1 are 1, 0, 0, 0.
proof fn lemma_small_word(b: Seq<u8>)
    requires
        b.len() == 4,
    ensures
        0 <= le_u32(b) < 4294967296,
        le_u32(b) == 0 ==> b[0] == 0 && b[1] == 0 && b[2] == 0 && b[3] == 0,
        le_u32(b) == 1 ==> b[0] == 1 && b[1] == 0 && b[2] == 0 && b[3] == 0,
{
}

/// **Eight bytes that mean step `s`'s token, as a signed or an unsigned number, are the token's.**
pub proof fn lemma_token_bytes(kind: WordKind, b: Seq<u8>, s: nat)
    requires
        1 <= s < n_steps(),
        kind is U64 || kind is I64,
        b.len() == 8,
        decode_word(kind, b) == token_num(s),
    ensures
        b == token_bytes(s),
{
    let (lo, hi) = (b.subrange(0, 4), b.subrange(4, 8));
    lemma_small_word(lo);
    lemma_small_word(hi);
    assert(le_u64(b) == le_u32(lo) + 4294967296 * le_u32(hi));
    assert(le_u32(hi) == 0 && le_u32(lo) == token_num(s));
    assert(lo[0] == b[0] && lo[1] == b[1] && lo[2] == b[2] && lo[3] == b[3]);
    assert(hi[0] == b[4] && hi[1] == b[5] && hi[2] == b[6] && hi[3] == b[7]);
    assert(b =~= token_bytes(s));
}

/// The outbox of record `k`, when the host reads it, has the tokens of the record's steps, row by
/// row.
proof fn lemma_outbox_row(k: nat, r: nat)
    requires
        0 < k < n_records() && r < n_rows(k),
    ensures
        bytes_in(event_at(k, 5), outbox_of(k)).len() == 8 * ROWS,
        row_bytes(bytes_in(event_at(k, 5), outbox_of(k)), r) == token_bytes(step_at(k, r)),
{
    lemma_step_here(k, r);
    lemma_rows_full(k);
    assert(row_bytes(bytes_in(event_at(k, 5), outbox_of(k)), r) =~= token_bytes(step_at(k, r)));
}

/// **Bytes that have each of the record's tokens at its row are the outbox's.**
pub proof fn lemma_outbox_bytes(k: nat, b: Seq<u8>)
    requires
        0 < k < n_records() && b.len() == 8 * ROWS,
        forall|r: nat| r < n_rows(k) ==> #[trigger] row_bytes(b, r) == token_bytes(step_at(k, r)),
    ensures
        bytes_in(event_at(k, 5), outbox_of(k)) == b,
{
    let c = bytes_in(event_at(k, 5), outbox_of(k));
    lemma_rows_full(k);
    lemma_outbox_row(k, 0);
    assert forall|o: int| 0 <= o < 8 * ROWS implies c[o] == b[o] by {
        let r = (o / 8) as nat;
        lemma_outbox_row(k, r);
        assert(row_bytes(b, r) == row_bytes(c, r));
        assert(row_bytes(b, r)[o - 8 * r] == b[o] && row_bytes(c, r)[o - 8 * r] == c[o]);
    }
    assert(c =~= b);
}

// ---------------------------------------------------------------- Where the token plan gives its
// output
/// The sampled token in the outbox, as the plan's exit fact has it.
spec fn out_view() -> coral_spec::execution::memory::View {
    value_view(picked_place(OUTBOX), row_count(), OUT_WRITTEN)
}

/// The token plan's exit facts: 0 is the table's, which is no output, and 1 the sampled token's in
/// the outbox. Any other is of the token in the buffer that keeps it.
proof fn lemma_exits()
    ensures
        ({
            let e = one_d().plans[TOKEN_PLAN as int].exit;
            &&& e.len() >= 2 && e[0] == states(table_place(TABLE), num(1), load_name(3)) && e[1]
                == (MemAssert::Stores { view: out_view(), target: row_name(5) })
            &&& forall|i: int|
                2 <= i < e.len() ==> #[trigger] e[i] == states(
                    picked_place(PICKED),
                    row_count(),
                    row_name(5),
                )
        }),
{
    hide(one_d);
    lemma_parts();
    lemma_more_facts();
}

/// The contracts of the token plan's first five units write one view each.
proof fn lemma_five_write(u: nat)
    requires
        u < 5,
    ensures
        one_contracts()[unit_contract(TOKEN_PLAN as nat, u) as int].events[0].writes.len() == 1,
{
    // Hidden: 264,314 with it, 253,791 without (dearest of four seeds).
    hide(one_contracts);
    lemma_contract_list();
}

/// The token plan has six units.
proof fn lemma_six_units()
    ensures
        one_d().plans[TOKEN_PLAN as int].units.len() == 6,
{
    lemma_parts();
    lemma_unit_contracts();
}

/// The host's read is one of the plan's six units and writes nothing.
proof fn lemma_read_writes_nothing(u: int, h: DeviceId, v: coral_spec::execution::memory::View)
    requires
        host_read_unit(one_d(), TOKEN_PLAN as nat, u, h, v),
    ensures
        0 <= u < 6 && contract_of(one_d(), TOKEN_PLAN as nat, u).events[0].writes.len() == 0,
{
    lemma_six_units();
    reveal(host_read_unit);
}

/// Each of the token plan's first five units writes one view.
proof fn lemma_unit_writes(u: int)
    requires
        0 <= u < 5,
    ensures
        contract_of(one_d(), TOKEN_PLAN as nat, u).events[0].writes.len() == 1,
{
    hide(one_d);
    hide(one_contracts);
    hide(unit_contract);
    lemma_unit_contract(TOKEN_PLAN as nat, u as nat);
    lemma_five_write(u as nat);
}

/// Of the token plan's units, only the last writes nothing.
proof fn lemma_read_is_last(u: int, h: DeviceId, v: coral_spec::execution::memory::View)
    requires
        host_read_unit(one_d(), TOKEN_PLAN as nat, u, h, v),
    ensures
        u == 5,
{
    hide(one_d);
    lemma_read_writes_nothing(u, h, v);
    if u < 5 {
        lemma_unit_writes(u);
    }
}

/// What the host reads in the token plan is the outbox.
proof fn lemma_read_of_outbox(u: int, h: DeviceId, v: coral_spec::execution::memory::View)
    requires
        host_read_unit(one_d(), TOKEN_PLAN as nat, u, h, v) && v.cells.len() == 1,
    ensures
        v.cells[0].buffer == BufferId(OUTBOX as nat),
{
    // Hidden: 259,541 with it, 319,449 without (dearest of four seeds).
    hide(one_d);
    lemma_read_is_last(u, h, v);
    lemma_event_at(7);
    lemma_contract_at(7);
    lemma_contract_list();
    reveal(host_read_unit);
    reveal(holds_view);
    assert(contract_of(one_d(), TOKEN_PLAN as nat, 5).events[0] == read_contract().events[0]);
    assert(v.cells[0].buffer == read_contract().events[0].reads[0].cells[0].buffer);
}

/// Packed rows of the outbox's view have one place: one number of eight bytes from byte 0.
proof fn lemma_one_place(f: OutputFact)
    requires
        dense_rows(out_view(), BufferId(f.buffer as nat), f.at as nat, f.n as nat, f.width as nat),
    ensures
        f.at == 0 && f.n == 1 && f.width == 8,
{
    reveal(dense_rows);
    let v = out_view();
    assert(v.bounds[2] == num(1));
    assert(num(1).constant == f.n);
    let (a, pt) = (run_args(1), seq![0int, 0, 0]);
    lemma_run_args(1);
    lemma_num(a, pt, 1);
    let n = n_rows(1) as int;
    lemma_term(a, pt, 0, 1, Var::Param(rows_param()), n);
    lemma_terms(a, pt, 0, 8, dim(0), 0, 8, dim(2), 0);
    assert(n >= 1 && eval_linear(a, pt, v.bounds[0]) == Some(n) && eval_linear(a, pt, v.bounds[1])
        == Some(1int) && eval_linear(a, pt, v.bounds[2]) == Some(1int));
    assert(in_box(a, pt, v.rank, v.bounds));
    let l = v.cells[0].offset.linear;
    assert(l == terms(0, 8, dim(0), 8, dim(2)));
    assert(eval_linear(a, pt, l) == Some(0int));
    assert((pt[0] * f.n + pt[2]) * f.width == 0) by {
        lemma_mul_nonzero(pt[0], f.n as int);
        lemma_mul_nonzero(pt[0] * f.n + pt[2], f.width as int);
    }
}

/// **Any place where the token plan gives its output is the one place**: exit fact 1, read by unit
/// 5, one number of eight bytes from byte 0.
proof fn lemma_one_fact(f: OutputFact)
    requires
        output_fact_ok(one_d(), TOKEN_PLAN as nat, node(5), f),
    ensures
        f.exit == 1 && f.unit == 5 && f.at == 0 && f.n == 1 && f.width == 8,
{
    hide(one_d);
    reveal(output_fact_ok);
    lemma_exits();
    assert(f.exit == 1) by {
        assert(load_name(3).node == node(3) && node(3) != node(5));
        if f.exit >= 2 {
            lemma_read_of_outbox(
                f.unit as int,
                DeviceId(f.host as nat),
                value_view(picked_place(PICKED), row_count(), false),
            );
        }
    }
    lemma_read_is_last(f.unit as int, DeviceId(f.host as nat), out_view());
    lemma_one_place(f);
}

// ---------------------------------------------------------------- One output
/// **Output `i` of record `k`'s token rows is of the step of its token row `i`**: each batched
/// request gives an output for each of its steps, and the rows stand one after the other.
proof fn lemma_row_gives(kind: SubmittedAs, k: nat, i: int, s: StepId, x: (int, int))
    requires
        0 < k < n_records() && rows_here(kind, k),
        gives(kind->Tokens_0, x.0, x.1) && output_count_before(kind->Tokens_0, x.0) + x.1 == i && s
            == output_step(kind->Tokens_0, x.0, x.1),
    ensures
        0 <= i < n_rows(k) && s == StepId(step_at(k, i as nat)),
{
    let b = kind->Tokens_0;
    assert(b.requests@[x.0].emit_count() == row_len(k) && b.requests@[x.0].first == step_at(
        k,
        x.0 as nat,
    ));
    reveal_with_fuel(output_count_before, 3);
    assert(n_batch(k) == 1 || n_batch(k) == 2);
    if x.0 == 1 {
        assert(b.requests@[0].emit_count() == row_len(k));
    }
}

/// Rows of one number are as many numbers as rows.
proof fn lemma_two_dims(shape: Seq<nat>)
    requires
        shape.len() == 2 && shape[1] == 1,
    ensures
        numel(shape) == shape[0],
{
    let (n, none) = (shape[0], Seq::<nat>::empty());
    assert(shape.drop_last() =~= seq![n] && seq![n].drop_last() =~= none);
    assert(numel(none) == 1);
    assert(numel(seq![n]) == numel(none) * n);
    assert(numel(shape) == numel(seq![n]) * 1);
    lemma_mul_basics(n as int);
}

/// The meaning that a run of the example is stated at has the example's number formats.
proof fn lemma_formats(pe: SemanticsEnv)
    requires
        pe == one_env(),
    ensures
        sem_of(pe).codecs == one_codecs(),
{
}

/// Row `row` of a tensor of rows of one eight-byte number: its own eight bytes, whose number is the
/// row's.
proof fn lemma_one_number(t: TensorDataV, row: int, cx: CodecEnv, out: Tensor)
    requires
        t.codec matches TensorCodec::Int(c) && word_width(c.den()) == 8,
        t.shape.len() == 2 && t.shape[1] == 1 && t.wf(),
        0 <= row < t.shape[0],
        t.row(row).meaning(cx) == Some(out),
    ensures
        t.bytes.len() == 8 * t.shape[0] && out.len() == 1,
        out[0] == decode_word(t.codec->Int_0.den(), row_bytes(t.bytes, row as nat)) as real,
{
    let (n, all) = (t.shape[0], t.bytes.len());
    let r = t.row(row);
    lemma_two_dims(t.shape);
    assert(t.count() == n && t.cell_width() == 8 && t.rows() == n);
    assert(all == 8 * n) by {
        lemma_mul_is_commutative(n as int, 8);
    }
    // A row's width is a quotient: known to be 8 before any product with it is read.
    let m = (all / t.rows()) as int;
    assert(m == 8) by {
        lemma_fundamental_div_mod_converse(all as int, n as int, 8, 0);
    }
    assert(row * m == 8 * row) by {
        lemma_mul_is_commutative(row, 8);
    }
    assert(r.bytes == t.bytes.subrange(row * m, row * m + m));
    assert(r.bytes == row_bytes(t.bytes, row as nat) && r.bytes.len() == 8);
    lemma_one_element(r);
}

/// A tensor of one number of eight bytes: one element, which is all its bytes.
proof fn lemma_one_element(r: TensorDataV)
    requires
        r.codec matches TensorCodec::Int(c) && word_width(c.den()) == 8,
        r.shape.len() == 1 && r.shape[0] == 1 && r.bytes.len() == 8,
    ensures
        r.count() == 1,
        r.words()[0] == decode_word(r.codec->Int_0.den(), r.bytes),
{
    let (none, w) = (Seq::<nat>::empty(), r.cell_width() as int);
    assert(r.shape.drop_last() =~= none && numel(none) == 1);
    assert(numel(r.shape) == 1) by {
        assert(numel(r.shape) == numel(none) * r.shape.last());
        lemma_mul_basics(1);
    }
    assert(w == 8);
    lemma_mul_basics(w);
    assert(r.cell(0) == r.bytes.subrange(0 * w, 0 * w + w));
    assert(r.cell(0) =~= r.bytes);
}

/// **Bytes of step `s`'s token, as a tensor of one number, mean the token**, whatever number format
/// the tensor names: of the deployment's formats only the 8-byte one reads eight bytes as one
/// number.
proof fn lemma_bytes_mean_token(t: TensorDataV, s: nat, out: Tensor)
    requires
        1 <= s < n_steps(),
        t.wf() && t.bytes == token_bytes(s),
        t.meaning(one_codecs()) == Some(out) && out.len() == 1,
    ensures
        out == token_of(s),
{
    let b = token_bytes(s);
    let (lo, hi) = (b.subrange(0, 4), b.subrange(4, 8));
    assert(le_u32(lo) == token_num(s) && le_u32(hi) == 0);
    assert(le_u64(b) == token_num(s));
    match t.codec {
        TensorCodec::Int(c) => {
            assert(t.count() == 1);
            let w = word_width(c.den()) as int;
            assert(t.bytes.len() == t.count() * w);
            assert(w == 8) by {
                lemma_mul_basics(w);
                lemma_mul_inequality(1, t.count() as int, w);
                lemma_mul_inequality(t.count() as int, 1, w);
            }
            assert(t.cell(0) =~= b);
            assert(t.words()[0] == decode_word(c.den(), b));
        },
        TensorCodec::Table(c) => {
            reveal(TensorDataV::table_meaning);
            assert(t.count() == 1);
            assert(8nat / 1 == 8);
            assert(t.cell_width() == 8);
            assert(t.cell(0) =~= b);
            assert((one_codecs().decode)(CodecId(c.0 as nat), 0, seq![t.cell(0)]) is Finite);
            assert(seq![t.cell(0)][0] == b);
        },
    }
    assert(out =~= token_of(s));
}

/// **What is asked of a state of the example's session**: it holds, `w` is a run of it, its startup
/// is the example's, and of its collected records the first is the load and each other one is the
/// run's token rows (`rows_here`). Each host read returned the whole outbox.
pub open spec fn tells<P: PageReusePolicy, B: Backend, W>(x: OneParts<P, B, W>, w: Served) -> bool {
    &&& x.holds() && x.is_run(w)
    &&& x.startup.d == one_d() && x.startup.pe == one_env() && x.startup.rule.words() == one_words()
    &&& x.own.ghost_readouts().collected <= n_records() && x.own.ghost_readouts().collected
        <= x.path.lists.2.len() && x.path.lists.2.len() <= x.kinds.len()
    &&& x.own.ghost_readouts().collected > 0 ==> x.kinds[0] is Load
    &&& forall|k: int|
        0 < k < x.own.ghost_readouts().collected ==> (#[trigger] x.path.lists.2[k]).plan
            == TOKEN_PLAN && rows_here(x.kinds[k], k as nat)
    &&& forall|q: int|
        0 <= q < x.path.lists.1.len() ==> read_len(x, #[trigger] x.path.lists.1[q]) == 8 * ROWS
}

/// How many bytes host read `y` returned.
pub open spec fn read_len<P: PageReusePolicy, B: Backend, W>(
    x: OneParts<P, B, W>,
    y: LoggedHostRead,
) -> nat {
    read_bytes_of(x, y).len()
}

/// The bytes that host read `y` returned.
// verus-lint: allow(bytes): the bytes a host read returned, as `HostWorkEntry` keeps them
pub open spec fn read_bytes_of<P: PageReusePolicy, B: Backend, W>(
    x: OneParts<P, B, W>,
    y: LoggedHostRead,
) -> Seq<u8> {
    x.path.sides.hosts()[y.j as int].ran()[y.n as int]->Read_bytes
}

/// The step rule gives the sampled token, node 5.
proof fn lemma_output_node(rule: OneRule)
    requires
        rule.words() == one_words(),
    ensures
        OneRule::links(rule.words()).output == node(5),
{
    rule.lemma_reads();
    lemma_token_links(one_words());
    lemma_node(5);
    assert(one_words()[8] == 5);
}

/// Of a run of a session's parts: the deployment, and the plan of each record.
proof fn lemma_run_plans<P: PageReusePolicy, B: Backend, W>(x: OneParts<P, B, W>, w: Served)
    requires
        x.holds() && x.is_run(w),
    ensures
        w.d == x.startup.d,
        w.r.invocations.len() == x.path.lists.2.len(),
        forall|k: int|
            0 <= k < w.r.invocations.len() ==> (#[trigger] w.r.invocations[k]).plan
                == x.path.lists.2[k].plan,
{
    x.lemma_run_says(w);
}

/// Of a run of such a state, what an output's place reads: the deployment, and the plan of a
/// collected token record.
proof fn lemma_run_short<P: PageReusePolicy, B: Backend, W>(x: OneParts<P, B, W>, w: Served)
    requires
        tells(x, w),
    ensures
        w.d == one_d(),
        w.r.invocations.len() == x.path.lists.2.len(),
        forall|k: int|
            0 < k < x.own.ghost_readouts().collected ==> (#[trigger] w.r.invocations[k]).plan
                == TOKEN_PLAN,
{
    hide(one_d);
    lemma_run_plans(x, w);
    assert forall|k: int| 0 < k < x.own.ghost_readouts().collected implies (
    #[trigger] w.r.invocations[k]).plan == TOKEN_PLAN by {
        assert(x.path.lists.2[k].plan == TOKEN_PLAN);
    }
}

/// A collected record after the load is a token record.
proof fn lemma_token_record<P: PageReusePolicy, B: Backend, W>(
    x: OneParts<P, B, W>,
    w: Served,
    k: nat,
)
    requires
        tells(x, w),
        0 < k < x.own.ghost_readouts().collected,
    ensures
        x.path.lists.2[k as int].plan == TOKEN_PLAN && rows_here(x.kinds[k as int], k),
{
    let i = k as int;
    assert(0 < i < x.own.ghost_readouts().collected);
    assert(x.path.lists.2[i].plan == TOKEN_PLAN && rows_here(x.kinds[i], i as nat));
}

/// Where an output of such a state is from: a token record, the plan's one place, a host read of
/// the whole outbox; and its row of what came back, which is its step's.
proof fn lemma_place<P: PageReusePolicy, B: Backend, W>(
    x: OneParts<P, B, W>,
    w: Served,
    i: int,
) -> (at: (int, TensorDataV, int))
    requires
        tells(x, w),
        0 <= i < x.own.ghost_readouts().emitted.len(),
    ensures
        ({
            let e = x.own.ghost_readouts().emitted[i];
            let (q, t, row) = at;
            let y = x.path.lists.1[q];
            &&& 0 < e.invocation < n_records() && e.invocation < x.own.ghost_readouts().collected
            &&& 0 <= row < n_rows(e.invocation) && e.value == value_at(
                step_at(e.invocation, row as nat),
                5,
            )
            &&& e.via == 1 && e.read == (EventRef { step: e.invocation, unit: 5, local: 0 })
            &&& 0 <= q < x.path.lists.1.len() && listed_read(x.path.sides, y) && y.at == e.read
                && read_bytes_of(x, y).len() == 8 * ROWS
            &&& t.codec matches TensorCodec::Int(c) && word_width(c.den()) == 8
            &&& t.shape.len() == 2 && t.shape[1] == 1 && t.wf() && t.bytes.len() <= 8 * ROWS
                && t.bytes == read_bytes_of(x, y).subrange(0, t.bytes.len() as int)
            &&& row < t.shape[0] && t.row(row).meaning(w.sem.codecs) == Some(e.out)
        }),
{
    hide(one_d);
    lemma_run_short(x, w);
    let (q, f, t, row) = x.lemma_emission_says(w, i);
    let e = x.own.ghost_readouts().emitted[i];
    let k = e.invocation;
    lemma_output_node(x.startup.rule);
    lemma_output_not_of_load(x.kinds[k as int], row, e.value.step);
    assert(0 < k);
    lemma_token_record(x, w, k);
    assert(w.r.invocations[k as int].plan == TOKEN_PLAN);
    lemma_one_fact(f);
    let g = lemma_output_of_rows(x.kinds[k as int], row, e.value.step);
    lemma_row_gives(x.kinds[k as int], k, row, e.value.step, g);
    assert(read_len(x, x.path.lists.1[q]) == 8 * ROWS);
    (q, t, row)
}

/// **Any output of such a state is one of a step of the run, at the plan's one place**, and its
/// number is what the eight bytes of its row say; and the read after it. `at`: the read's place in
/// the list, the format of the number, and the step.
proof fn lemma_entry<P: PageReusePolicy, B: Backend, W>(
    x: OneParts<P, B, W>,
    w: Served,
    i: int,
) -> (at: (int, WordKind, nat))
    requires
        tells(x, w),
        0 <= i < x.own.ghost_readouts().emitted.len(),
    ensures
        ({
            let e = x.own.ghost_readouts().emitted[i];
            let y = x.path.lists.1[at.0];
            let s = at.2;
            &&& 1 <= s < n_steps() && step_record(s) < x.own.ghost_readouts().collected
            &&& e == (Emission { out: e.out, ..run_emission(s) })
            &&& 0 <= at.0 < x.path.lists.1.len() && listed_read(x.path.sides, y) && y.at == e.read
            &&& read_bytes_of(x, y).len() == 8 * ROWS && 8 * step_row(s) + 8 <= 8 * ROWS
            &&& (at.1 is U64 || at.1 is I64) && e.out.len() == 1 && e.out[0] == decode_word(
                at.1,
                row_bytes(read_bytes_of(x, y), step_row(s)),
            ) as real
        }),
{
    hide(tells);
    let (q, t, row) = lemma_place(x, w, i);
    let e = x.own.ghost_readouts().emitted[i];
    let (k, r) = (e.invocation, row as nat);
    lemma_step_here(k, r);
    lemma_rows_full(k);
    lemma_one_number(t, row, w.sem.codecs, e.out);
    assert(row_bytes(t.bytes, r) =~= row_bytes(read_bytes_of(x, x.path.lists.1[q]), r));
    (q, t.codec->Int_0.den(), step_at(k, r))
}

/// **An output that means its step's token is the run's, and the read after it returned the token's
/// bytes at the step's row.**
proof fn lemma_emission<P: PageReusePolicy, B: Backend, W>(
    x: OneParts<P, B, W>,
    w: Served,
    i: int,
    s: nat,
) -> (q: int)
    requires
        tells(x, w),
        0 <= i < x.own.ghost_readouts().emitted.len(),
        1 <= s < n_steps() && x.own.ghost_readouts().emitted[i].value == value_at(s, 5)
            && x.own.ghost_readouts().emitted[i].out == token_of(s),
    ensures
        x.own.ghost_readouts().emitted[i] == run_emission(s),
        0 <= q < x.path.lists.1.len() && listed_read(x.path.sides, x.path.lists.1[q])
            && x.path.lists.1[q].at == run_emission(s).read,
        read_bytes_of(x, x.path.lists.1[q]).len() == 8 * ROWS && row_bytes(
            read_bytes_of(x, x.path.lists.1[q]),
            step_row(s),
        ) == token_bytes(s),
{
    hide(tells);
    let (q, c, s2) = lemma_entry(x, w, i);
    assert(value_at(s2, 5) == value_at(s, 5) && s2 == s);
    let b = row_bytes(read_bytes_of(x, x.path.lists.1[q]), step_row(s));
    assert(decode_word(c, b) as real == token_of(s)[0]);
    assert(decode_word(c, b) == token_num(s));
    lemma_token_bytes(c, b, s);
    q
}

// ---------------------------------------------------------------- The outputs
/// An output that waits stands after an entry of its record and step, whose number is what its
/// bytes mean.
proof fn lemma_waits_name_earlier<P: PageReusePolicy, B: Backend, W>(
    x: OneParts<P, B, W>,
    w: Served,
    r: int,
) -> (i: int)
    requires
        tells(x, w),
        0 <= r < x.own.ghost_readouts().ready.len(),
    ensures
        0 <= i < x.own.ghost_readouts().emitted.len()
            && x.own.ghost_readouts().emitted[i].invocation
            == x.own.ghost_readouts().ready[r].record,
        x.own.ghost_readouts().emitted[i].value == value_at(
            x.own.ghost_readouts().ready[r].note.step as nat,
            5,
        ),
        x.own.ghost_readouts().ready[r].out.wf() && x.own.ghost_readouts().ready[r].out.meaning(
            one_codecs(),
        ) == Some(x.own.ghost_readouts().emitted[i].out),
{
    hide(one_d);
    x.lemma_run_says(w);
    x.lemma_ready_emitted(w, r);
    lemma_formats(x.startup.pe);
    lemma_output_node(x.startup.rule);
    let y = x.own.ghost_readouts().ready[r];
    let v = ValueId {
        step: StepId(y.note.step as nat),
        node: OneRule::links(x.startup.rule.words()).output,
    };
    reveal(emitted_at);
    choose|i: int|
        0 <= i < w.r.emitted.len() && (#[trigger] w.r.emitted[i]).invocation == y.record
            && w.r.emitted[i].value == v && y.out.meaning(w.sem.codecs) == Some(w.r.emitted[i].out)
}

/// **An output of step `s` that waits for its delivery with the token's bytes was written down as
/// the run's**: what running code saw of it (`look_output`, and its step) is enough.
pub proof fn lemma_seen_output<P: PageReusePolicy, B: Backend, W>(
    x: OneParts<P, B, W>,
    w: Served,
    r: int,
    s: nat,
) -> (i: int)
    requires
        tells(x, w),
        0 <= r < x.own.ghost_readouts().ready.len() && 1 <= s < n_steps(),
        x.own.ghost_readouts().ready[r].note.step == s,
        x.own.ghost_readouts().ready[r].out.bytes == token_bytes(s),
    ensures
        0 <= i < x.own.ghost_readouts().emitted.len(),
        x.own.ghost_readouts().emitted[i] == run_emission(s),
{
    hide(tells);
    let i = lemma_waits_name_earlier(x, w, r);
    let _ = lemma_entry(x, w, i);
    lemma_bytes_mean_token(
        x.own.ghost_readouts().ready[r].out,
        s,
        x.own.ghost_readouts().emitted[i].out,
    );
    let _ = lemma_emission(x, w, i, s);
    i
}

/// Output `s` of the run stands in the list, by its place.
pub open spec fn stands_at(es: Seq<Emission>, at: Seq<int>, s: nat) -> bool {
    0 <= at[s - 1] < es.len() && es[at[s - 1]] == run_emission(s)
}

/// The run's outputs are those of its steps, in order.
proof fn lemma_run_emitted(s: nat)
    requires
        1 <= s < n_steps(),
    ensures
        run_emitted().len() == n_steps() - 1 && run_emitted()[s - 1] == run_emission(s),
{
}

/// Any output of such a state is one of the run's: another would have the value of one of them.
proof fn lemma_no_other<P: PageReusePolicy, B: Backend, W>(
    x: OneParts<P, B, W>,
    w: Served,
    at: Seq<int>,
    i: int,
) -> (s: nat)
    requires
        tells(x, w),
        at.len() == n_steps() - 1 && forall|s: nat|
            1 <= s < n_steps() ==> #[trigger] stands_at(x.own.ghost_readouts().emitted, at, s),
        0 <= i < x.own.ghost_readouts().emitted.len(),
    ensures
        1 <= s < n_steps() && i == at[s - 1],
{
    let es = x.own.ghost_readouts().emitted;
    x.lemma_emitted_apart();
    let (_, _, s) = lemma_entry(x, w, i);
    assert(stands_at(es, at, s));
    assert(es[i].value == es[at[s - 1]].value);
    s
}

/// The outputs of two steps stand at two places.
proof fn lemma_places_apart(es: Seq<Emission>, at: Seq<int>)
    requires
        at.len() == n_steps() - 1 && forall|s: nat|
            1 <= s < n_steps() ==> #[trigger] stands_at(es, at, s),
    ensures
        at.no_duplicates(),
        forall|v: int| #[trigger] at.contains(v) ==> 0 <= v < es.len(),
{
    assert forall|a: int, b: int| 0 <= a < at.len() && 0 <= b < at.len() && a != b implies at[a]
        != at[b] by {
        assert(stands_at(es, at, (a + 1) as nat) && stands_at(es, at, (b + 1) as nat));
        assert(run_emission((a + 1) as nat).value.step != run_emission((b + 1) as nat).value.step);
    }
    assert forall|v: int| #[trigger] at.contains(v) implies 0 <= v < es.len() by {
        let a = choose|a: int| 0 <= a < at.len() && at[a] == v;
        assert(stands_at(es, at, (a + 1) as nat));
    }
}

/// **The outputs of such a state are the run's**, once each of the run's is known to be one of them
/// (`lemma_seen_output`), at the places `at`. Where a record has one step they stand in the run's
/// order.
pub proof fn lemma_all_outputs<P: PageReusePolicy, B: Backend, W>(
    x: OneParts<P, B, W>,
    w: Served,
    at: Seq<int>,
)
    requires
        tells(x, w),
        at.len() == n_steps() - 1 && forall|s: nat|
            1 <= s < n_steps() ==> #[trigger] stands_at(x.own.ghost_readouts().emitted, at, s),
    ensures
        outputs_here(x.own.ghost_readouts().emitted),
{
    hide(one_d);
    let (es, n) = (x.own.ghost_readouts().emitted, at.len());
    lemma_places_apart(es, at);
    lemma_run_emitted(1);
    // As many: the places are the numbers below the length, each once.
    let (places, all) = (at.to_set(), vstd::set_lib::set_int_range(0, es.len() as int));
    assert(places =~= all) by {
        assert forall|i: int| all.contains(i) implies places.contains(i) by {
            let s = lemma_no_other(x, w, at, i);
            assert(at[s - 1] == i);
        }
        assert forall|i: int| places.contains(i) implies all.contains(i) by {
            assert(at.contains(i));
        }
    }
    vstd::set_lib::lemma_int_range(0, es.len() as int);
    at.unique_seq_to_set();
    assert(es.len() == n);
    assert forall|i: int| 0 <= i < es.len() implies run_emitted().contains(#[trigger] es[i]) by {
        let s = lemma_no_other(x, w, at, i);
        lemma_run_emitted(s);
        assert(stands_at(es, at, s));
        assert(run_emitted()[s - 1] == es[i]);
    }
    assert forall|i: int| 0 <= i < run_emitted().len() implies es.contains(
        #[trigger] run_emitted()[i],
    ) by {
        let s = (i + 1) as nat;
        lemma_run_emitted(s);
        assert(stands_at(es, at, s));
        assert(es[at[s - 1]] == run_emitted()[i]);
    }
    if ROWS == 1 {
        lemma_one_a_record(x, w, at);
    }
}

/// The record of an output of the run.
proof fn lemma_record_of(s: nat)
    ensures
        run_emission(s).invocation == step_record(s),
{
}

/// The run's outputs at the places `at` of a list as long, in the order of their records, with one
/// step a record: the list is the run's.
proof fn lemma_in_turn(es: Seq<Emission>, at: Seq<int>)
    requires
        ROWS == 1,
        at.len() == n_steps() - 1 && forall|s: nat|
            1 <= s < n_steps() ==> #[trigger] stands_at(es, at, s),
        es.len() == at.len(),
        forall|i: int, j: int|
            0 <= i < j < es.len() ==> (#[trigger] es[i]).invocation <= (
            #[trigger] es[j]).invocation,
    ensures
        es == run_emitted(),
{
    lemma_run_emitted(1);
    lemma_run_emitted(2);
    lemma_record_of(1);
    lemma_record_of(2);
    assert(n_steps() == 3 && step_record(1) == 1 && step_record(2) == 2);
    assert(stands_at(es, at, 1) && stands_at(es, at, 2));
    let (a, b) = (at[0], at[1]);
    assert(es[a] == run_emission(1) && es[b] == run_emission(2));
    assert(a != b);
    if b < a {
        assert(es[b].invocation <= es[a].invocation);
    }
    assert(a == 0 && b == 1);
    assert(es =~= run_emitted());
}

/// With one step a record, the order of the records is that of the steps.
proof fn lemma_one_a_record<P: PageReusePolicy, B: Backend, W>(
    x: OneParts<P, B, W>,
    w: Served,
    at: Seq<int>,
)
    requires
        tells(x, w) && ROWS == 1,
        at.len() == n_steps() - 1 && forall|s: nat|
            1 <= s < n_steps() ==> #[trigger] stands_at(x.own.ghost_readouts().emitted, at, s),
        x.own.ghost_readouts().emitted.len() == at.len(),
    ensures
        x.own.ghost_readouts().emitted == run_emitted(),
{
    hide(one_d);
    assert(x.holds());
    x.lemma_emitted_in_turn();
    lemma_in_turn(x.own.ghost_readouts().emitted, at);
}

// ---------------------------------------------------------------- The words
/// Read `q` of the list is of record `q + 1`, which reads its outbox.
pub open spec fn reads_listed<P: PageReusePolicy, B: Backend, W>(x: OneParts<P, B, W>) -> bool {
    &&& x.path.lists.1.len() == n_reads()
    &&& forall|q: int|
        0 <= q < n_reads() ==> (#[trigger] x.path.lists.1[q]).at.step == q + 1
            && x.path.lists.1[q].src == range_of(outbox_of((q + 1) as nat))
}

/// Read `q` returned the token of row `r` of its record there.
proof fn lemma_word_read<P: PageReusePolicy, B: Backend, W>(
    x: OneParts<P, B, W>,
    w: Served,
    q: int,
    r: nat,
)
    requires
        tells(x, w) && reads_listed(x) && outputs_here(x.own.ghost_readouts().emitted),
        0 <= q < n_reads() && r < n_rows((q + 1) as nat),
    ensures
        read_bytes_of(x, x.path.lists.1[q]).len() == 8 * ROWS && listed_read(
            x.path.sides,
            x.path.lists.1[q],
        ),
        row_bytes(read_bytes_of(x, x.path.lists.1[q]), r) == token_bytes(
            step_at((q + 1) as nat, r),
        ),
{
    hide(tells);
    let k = (q + 1) as nat;
    let s = step_at(k, r);
    let es = x.own.ghost_readouts().emitted;
    lemma_step_here(k, r);
    lemma_run_emitted(s);
    assert(es.contains(run_emitted()[s - 1]));
    let i = choose|i: int| 0 <= i < es.len() && es[i] == run_emission(s);
    let p = lemma_emission(x, w, i, s);
    assert(x.path.lists.1[p].at.step == p + 1 && x.path.lists.1[p].at.step == k);
}

/// **The words that came back are the run's**, of a state with the run's outputs.
pub proof fn lemma_words<P: PageReusePolicy, B: Backend, W>(x: OneParts<P, B, W>, w: Served)
    requires
        tells(x, w),
        reads_listed(x),
        outputs_here(x.own.ghost_readouts().emitted),
    ensures
        words_like(x.path),
{
    hide(one_d);
    let l = x.path.lists.1;
    assert forall|q: int| 0 <= q < n_reads() implies read_back(
        x.path.sides,
        #[trigger] l[q],
        bytes_in(event_at((q + 1) as nat, 5), outbox_of((q + 1) as nat)),
    ) && l[q].src == range_of(outbox_of((q + 1) as nat)) by {
        let k = (q + 1) as nat;
        let b = read_bytes_of(x, l[q]);
        lemma_rows_full(k);
        lemma_word_read(x, w, q, 0);
        assert forall|r: nat| r < n_rows(k) implies #[trigger] row_bytes(b, r) == token_bytes(
            step_at(k, r),
        ) by {
            lemma_word_read(x, w, q, r);
        }
        lemma_outbox_bytes(k, b);
        reveal(listed_read);
        let s = x.path.sides;
        assert(s.hosts()[l[q].j as int].ran()[l[q].n as int] == (HostWorkEntry::Read {
            src: l[q].src@,
            bytes: b,
        }));
        lemma_read_back_from(s, l[q], b);
    }
}

} // verus!
