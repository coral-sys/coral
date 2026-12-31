//! **The two outputs of the real session are the example's** (`lemma_two_outputs`): the block of
//! record 2, a mask and token 1, and the block of record 3, with both tokens. Running code sees
//! each while it waits for its delivery (`lemma_seen_output`); that no other output was written
//! down follows from the records: only the two rounds give one.
#[cfg(verus_keep_ghost)]
use {
    super::deploy::one_d,
    super::fits::lemma_runs_on,
    super::host::{bytes_in, range_of},
    super::is_run::OneParts,
    super::kinds::record_like,
    super::linked::*,
    super::plans::*,
    super::ran::words_like,
    super::run::*,
    super::world::*,
    crate::model::{block_codecs, block_env, block_words, word32},
    crate::plans::{
        block_fact, contract_at, lemma_block_deployment, lemma_units, num, round_plan, BlockPart,
    },
    crate::rule_from_list::lemma_links_are,
    coral_runtime_execution::session::{
        control::PageReusePolicy,
        host_read::listed_read,
        names::SubmittedAs,
        startup_gives::sem_of,
        path::{for_reader::lemma_read_back_from, groups::read_back},
    },
    coral_runtime_session::execution_state::built_of::output_step::{
        lemma_output_not_of_load, lemma_output_of_last,
    },
    coral_runtime_runner::runner::record::kept::LoggedHostRead,
    coral_plan_ir::plugin::decode::DecodeSpec,
    coral_plan_devices::host_reads::{holds_view, host_read_unit},
    coral_plan_verifier::output_fact::{dense_rows, output_fact_ok, OutputFact},
    coral_runtime_plugin::plugin::{backend::Backend, step_rule::emitted_at, StepRule},
    coral_spec::execution::plan_verifier::*,
    coral_spec::execution::kernel_contract::*,
    coral_spec::model::eval::{CodecEnv, Tensor},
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
use coral_spec::model::value::WordKindData;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::lemma_fundamental_div_mod_converse,
    mul::{lemma_mul_basics, lemma_mul_strict_inequality},
};
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _;

verus! {

/// The eight bytes of the block that round `k` gives.
// verus-lint: allow(bytes): the outbox's host bytes, as `HostWorkEntry` holds them
pub open spec fn block_out(k: nat) -> Seq<u8> {
    if k == 2 {
        seq![2u8, 0, 0, 0, 1, 0, 0, 0]
    } else {
        seq![0u8, 0, 0, 0, 1, 0, 0, 0]
    }
}

/// The outbox of round `k` has these bytes when the host reads it.
pub proof fn lemma_outbox_bytes(k: nat)
    requires
        k == 2 || k == 3,
    ensures
        bytes_in(event_at(k, 2), outbox_of(k)) == block_out(k),
{
    assert(bytes_in(event_at(k, 2), outbox_of(k)) =~= block_out(k));
}

/// Word `e` of eight bytes.
// verus-lint: allow(bytes): the outbox's host bytes, as `HostWorkEntry` holds them
pub open spec fn word_at(b: Seq<u8>, e: int) -> Seq<u8> {
    b.subrange(4 * e, 4 * e + 4)
}

/// `c` reads four bytes as one number.
pub open spec fn four_wide(c: WordKind) -> bool {
    c is U32 || c is I32
}

/// Four bytes that mean 0, 1 or 2 are that number's.
proof fn lemma_small_word(c: WordKind, b: Seq<u8>)
    requires
        b.len() == 4 && four_wide(c) && 0 <= decode_word(c, b) < 3,
    ensures
        b[0] as int == decode_word(c, b) && b[1] == 0 && b[2] == 0 && b[3] == 0,
{
}

/// **Eight bytes that mean round `k`'s block are the block's.**
proof fn lemma_block_bytes(c: WordKind, b: Seq<u8>, k: nat)
    requires
        k == 2 || k == 3,
        b.len() == 8 && four_wide(c),
        decode_word(c, word_at(b, 0)) as real == block_of(k)[0] && decode_word(
            c,
            word_at(b, 1),
        ) as real == block_of(k)[1],
    ensures
        b == block_out(k),
{
    let (lo, hi) = (word_at(b, 0), word_at(b, 1));
    lemma_small_word(c, lo);
    lemma_small_word(c, hi);
    assert(lo[0] == b[0] && lo[1] == b[1] && lo[2] == b[2] && lo[3] == b[3]);
    assert(hi[0] == b[4] && hi[1] == b[5] && hi[2] == b[6] && hi[3] == b[7]);
    assert(b =~= block_out(k));
}

// ---------------------------------------------------------------- Where a round gives its output
/// The round plan's exit facts about its block: where the GPU has it, and the outbox.
proof fn lemma_exits()
    ensures
        one_d().plans.len() == 3 && one_d().plans[1].exit.len() == 4,
        one_d().plans[1].exit[0]->Stores_target.node == node(0)
            && one_d().plans[1].exit[1]->Stores_target.node == node(2),
        one_d().plans[1].exit[2] == block_fact(2, BlockPart::RequestPart)
            && one_d().plans[1].exit[3] == block_fact(3, BlockPart::Moved),
{
    lemma_block_deployment();
    assert(one_d().plans[1] == round_plan());
}

/// The host's read is the plan's last unit, and it reads buffer 3.
proof fn lemma_read_is_last(u: int, h: DeviceId, v: coral_spec::execution::memory::View)
    requires
        host_read_unit(one_d(), 1, u, h, v) && v.cells.len() == 1,
    ensures
        u == 2 && v.cells[0].buffer == BufferId(3),
{
    lemma_runs_on();
    lemma_block_deployment();
    lemma_units();
    reveal(host_read_unit);
    let d = one_d();
    let j = event_at(2, u as nat);
    assert(d.plans[1] == round_plan());
    lemma_unit_at(2, u as nat);
    assert(event_right(d, j));
    reveal(event_right);
    assert(row_of(j) == h);
    assert(u == 2);
    assert(contract_of(d, 1, 2) == contract_at(4));
    let r = contract_of(d, 1, 2).events[0].reads[0];
    assert(r.cells[0].buffer == BufferId(3));
    reveal(holds_view);
    assert(v.cells[0].buffer == r.cells[0].buffer);
}

/// Packed rows of the outbox's view have one place: two numbers of four bytes from byte 0.
proof fn lemma_one_place(f: OutputFact)
    requires
        dense_rows(
            block_fact(3, BlockPart::Moved)->Stores_view,
            BufferId(f.buffer as nat),
            f.at as nat,
            f.n as nat,
            f.width as nat,
        ),
    ensures
        f.at == 0 && f.n == 2 && f.width == 4,
{
    reveal(dense_rows);
    let v = block_fact(3, BlockPart::Moved)->Stores_view;
    assert(v.bounds[2] == num(2));
    assert(num(2).constant == f.n);
    let (a, pt) = (run_args(2), seq![0int, 0, 0]);
    lemma_run_args(2);
    assert(a.ints.contains_key(ParamId(0)) && a.ints[ParamId(0)] == 1 && a.ints.contains_key(
        ParamId(3),
    ) && a.ints[ParamId(3)] == 0);
    crate::bytes::lemma_num(a, 1);
    crate::bytes::lemma_num(a, 2);
    crate::bytes::lemma_param_term_value(a, 0);
    assert(eval_linear(a, pt, v.bounds[0]) == Some(1int) && eval_linear(a, pt, v.bounds[1]) == Some(
        1int,
    ) && eval_linear(a, pt, v.bounds[2]) == Some(2int));
    assert(in_box(a, pt, v.rank, v.bounds));
    let l = v.cells[0].offset.linear;
    assert(eval_linear(a, pt, l) == Some(0int)) by {
        crate::bytes::lemma_words_offset(
            run_mem(0),
            a,
            crate::plans::BlockForm::Rows,
            BlockPart::Moved,
            pt,
        );
        reveal_with_fuel(sum_words, 1);
    }
    assert((pt[0] * f.n + pt[2]) * f.width == 0) by {
        lemma_mul_basics(f.n as int);
        lemma_mul_basics(f.width as int);
    }
}

/// **Any place where the round plan gives its output is the one place**: exit fact 3, read by unit
/// 2, two numbers of four bytes from byte 0.
proof fn lemma_one_fact(f: OutputFact)
    requires
        output_fact_ok(one_d(), 1, node(4), f),
    ensures
        f.exit == 3 && f.unit == 2 && f.at == 0 && f.n == 2 && f.width == 4,
{
    reveal(output_fact_ok);
    lemma_exits();
    let v = one_d().plans[1].exit[f.exit as int]->Stores_view;
    assert(f.exit == 2 || f.exit == 3) by {
        assert(node(0) != node(4) && node(2) != node(4));
    }
    assert(v.cells.len() == 1);
    lemma_read_is_last(f.unit as int, DeviceId(f.host as nat), v);
    assert(f.exit == 3);
    lemma_one_place(f);
}

// ---------------------------------------------------------------- One output
/// The number of a shape of two dimensions.
proof fn lemma_two_dims(shape: Seq<nat>)
    requires
        shape.len() == 2 && shape[1] == 2,
    ensures
        numel(shape) == shape[0] * 2,
{
    let (n, none) = (shape[0], Seq::<nat>::empty());
    assert(shape.drop_last() =~= seq![n] && seq![n].drop_last() =~= none);
    assert(numel(none) == 1);
    assert(numel(seq![n]) == numel(none) * n);
    assert(numel(shape) == numel(seq![n]) * 2);
}

/// `n` rows of two words of four bytes are eight bytes each.
proof fn lemma_eight_a_row(n: nat, len: nat)
    requires
        len == (n * 2) * 4,
    ensures
        len == n * 8,
{
}

/// Row 0 of a tensor of rows of two four-byte numbers that has at most eight bytes: the tensor's
/// own eight bytes, whose two numbers are the row's.
proof fn lemma_one_row(t: TensorDataV, row: int, cx: CodecEnv, out: Tensor)
    requires
        t.codec matches TensorCodec::Int(c) && four_wide(c.den()),
        t.shape.len() == 2 && t.shape[1] == 2 && t.wf() && t.bytes.len() <= 8,
        0 <= row < t.shape[0],
        t.row(row).meaning(cx) == Some(out),
    ensures
        t.bytes.len() == 8 && out.len() == 2,
        out[0] == decode_word(t.codec->Int_0.den(), word_at(t.bytes, 0)) as real,
        out[1] == decode_word(t.codec->Int_0.den(), word_at(t.bytes, 1)) as real,
{
    let n = t.shape[0];
    let (one, none) = (seq![2nat], Seq::<nat>::empty());
    lemma_two_dims(t.shape);
    assert(t.count() == n * 2 && t.cell_width() == 4);
    lemma_eight_a_row(n, t.bytes.len());
    assert(n == 1) by {
        if n > 1 {
            lemma_mul_strict_inequality(1, n as int, 8);
        }
    }
    assert(t.bytes.len() == 8);
    assert(row == 0 && t.rows() == 1);
    let r = t.row(0);
    assert(t.bytes.len() / t.rows() == 8) by {
        lemma_fundamental_div_mod_converse(t.bytes.len() as int, t.rows() as int, 8, 0);
    }
    assert(r.shape =~= one);
    assert(r.bytes =~= t.bytes);
    assert(r.count() == 2) by {
        assert(one.drop_last() =~= none);
        assert(numel(none) == 1 && numel(one) == numel(none) * 2);
    }
    assert(r.cell(0) =~= word_at(t.bytes, 0) && r.cell(1) =~= word_at(t.bytes, 1));
    assert(r.words()[0] == decode_word(t.codec->Int_0.den(), word_at(t.bytes, 0)));
    assert(r.words()[1] == decode_word(t.codec->Int_0.den(), word_at(t.bytes, 1)));
}

/// **The bytes of round `k`'s block, as two whole numbers, mean the block.**
proof fn lemma_bytes_mean_block(t: TensorDataV, k: nat, out: Tensor)
    requires
        k == 2 || k == 3,
        t.codec == TensorCodec::Int(WordKindData::U32),
        t.wf() && t.bytes == block_out(k),
        t.meaning(block_codecs()) == Some(out),
    ensures
        out == block_of(k),
{
    let b = block_out(k);
    assert(t.cell_width() == 4 && t.bytes.len() == t.count() * 4);
    assert(t.count() == 2);
    assert(t.cell(0) =~= word_at(b, 0) && t.cell(1) =~= word_at(b, 1));
    assert(le_u32(word_at(b, 0)) as real == block_of(k)[0] && le_u32(word_at(b, 1)) as real
        == block_of(k)[1]);
    assert(t.words()[0] == decode_word(WordKind::U32, t.cell(0)) && t.words()[1] == decode_word(
        WordKind::U32,
        t.cell(1),
    ));
    assert(out =~= block_of(k));
}

/// The meaning that a run of the example is stated at has the example's number formats.
proof fn lemma_formats(pe: SemanticsEnv)
    requires
        pe == block_env(),
    ensures
        sem_of(pe).codecs == block_codecs(),
{
}

/// The step rule gives the block, node 4.
proof fn lemma_output_node(rule: OneRule)
    requires
        <OneRule as DecodeSpec<OneOps>>::words(&rule) == block_words(),
    ensures
        <OneRule as DecodeSpec<OneOps>>::links(<OneRule as DecodeSpec<OneOps>>::words(&rule)).output
            == node(4),
{
    lemma_links_are();
    crate::rule_from_list::lemma_params();
}

/// The bytes that host read `y` returned.
// verus-lint: allow(bytes): the bytes a host read returned, as `HostWorkEntry` keeps them
pub open spec fn read_bytes_of<P: PageReusePolicy, B: Backend, W>(
    x: OneParts<P, B, W>,
    y: LoggedHostRead,
) -> Seq<u8> {
    x.path.sides.hosts()[y.j as int].ran()[y.n as int]->Read_bytes
}

/// **What is asked of a state of the example's session**: it holds, `w` is a run of it, its startup
/// is the example's, and of its collected records, four at most, each has the example's plan, step
/// and rows. Each host read returned eight bytes.
pub open spec fn tells<P: PageReusePolicy, B: Backend, W>(x: OneParts<P, B, W>, w: Served) -> bool {
    &&& x.holds() && x.is_run(w)
    &&& x.startup.d == one_d() && x.startup.pe == block_env() && <OneRule as DecodeSpec<
        OneOps,
    >>::words(&x.startup.rule) == block_words()
    &&& x.own.ghost_readouts().collected <= 4 && x.own.ghost_readouts().collected
        <= x.path.lists.2.len() && x.path.lists.2.len() <= x.kinds.len()
    &&& forall|k: nat|
        k < x.own.ghost_readouts().collected ==> {
            let s = #[trigger] x.path.lists.2[k as int];
            super::kinds::record_like(s.plan, s.steps, x.kinds[k as int], k)
        }
    &&& forall|q: int|
        0 <= q < x.path.lists.1.len() ==> read_bytes_of(x, #[trigger] x.path.lists.1[q]).len() == 8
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

/// A record that gives an output `row` at step `s` is a round, and the step is its own.
proof fn lemma_round_gives(
    plan: nat,
    steps: Seq<StepId>,
    kind: SubmittedAs,
    k: nat,
    row: int,
    s: StepId,
)
    requires
        k < 4 && record_like(plan, steps, kind, k),
        coral_runtime_session::execution_state::built_of::reads::output_at(kind, row, s),
    ensures
        k >= 2 && s == StepId(k) && plan == 1,
{
    lemma_output_not_of_load(kind, row, s);
    lemma_output_of_last(kind, row, s);
}

/// Where an output of such a state is from: a round, the plan's one place, a host read of eight
/// bytes; and its row of what came back.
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
            &&& (e.invocation == 2 || e.invocation == 3) && e.invocation
                < x.own.ghost_readouts().collected
            &&& e.value == value_at(e.invocation, 4) && e.via == 3 && e.read == (EventRef {
                step: e.invocation,
                unit: 2,
                local: 0,
            })
            &&& 0 <= q < x.path.lists.1.len() && listed_read(x.path.sides, y) && y.at == e.read
                && read_bytes_of(x, y).len() == 8
            &&& t.codec matches TensorCodec::Int(c) && four_wide(c.den())
            &&& t.shape.len() == 2 && t.shape[1] == 2 && t.wf() && t.bytes.len() <= 8 && t.bytes
                == read_bytes_of(x, y).subrange(0, t.bytes.len() as int)
            &&& 0 <= row < t.shape[0] && t.row(row).meaning(w.sem.codecs) == Some(e.out)
        }),
{
    lemma_run_plans(x, w);
    let (q, f, t, row) = x.lemma_emission_says(w, i);
    let e = x.own.ghost_readouts().emitted[i];
    let k = e.invocation;
    let s = x.path.lists.2[k as int];
    lemma_output_node(x.startup.rule);
    assert(record_like(s.plan, s.steps, x.kinds[k as int], k));
    lemma_round_gives(s.plan, s.steps, x.kinds[k as int], k, row, e.value.step);
    assert(w.r.invocations[k as int].plan == 1);
    lemma_one_fact(f);
    assert(read_bytes_of(x, x.path.lists.1[q]).len() == 8);
    (q, t, row)
}

/// **Any output of such a state is one of a round, at the plan's one place**, and its two numbers
/// are what the read's eight bytes say.
proof fn lemma_entry<P: PageReusePolicy, B: Backend, W>(
    x: OneParts<P, B, W>,
    w: Served,
    i: int,
) -> (at: (int, WordKind))
    requires
        tells(x, w),
        0 <= i < x.own.ghost_readouts().emitted.len(),
    ensures
        ({
            let e = x.own.ghost_readouts().emitted[i];
            let y = x.path.lists.1[at.0];
            &&& (e.invocation == 2 || e.invocation == 3) && e.invocation
                < x.own.ghost_readouts().collected
            &&& e == (Emission { out: e.out, ..run_emission(e.invocation) })
            &&& 0 <= at.0 < x.path.lists.1.len() && listed_read(x.path.sides, y) && y.at == e.read
                && read_bytes_of(x, y).len() == 8
            &&& four_wide(at.1) && e.out.len() == 2
            &&& e.out[0] == decode_word(at.1, word_at(read_bytes_of(x, y), 0)) as real && e.out[1]
                == decode_word(at.1, word_at(read_bytes_of(x, y), 1)) as real
        }),
{
    let (q, t, row) = lemma_place(x, w, i);
    let e = x.own.ghost_readouts().emitted[i];
    lemma_one_row(t, row, w.sem.codecs, e.out);
    assert(t.bytes =~= read_bytes_of(x, x.path.lists.1[q]));
    (q, t.codec->Int_0.den())
}

/// **An output that means its round's block is the run's, and the read after it returned the
/// block's bytes.**
proof fn lemma_emission<P: PageReusePolicy, B: Backend, W>(
    x: OneParts<P, B, W>,
    w: Served,
    i: int,
) -> (q: int)
    requires
        tells(x, w),
        0 <= i < x.own.ghost_readouts().emitted.len(),
        x.own.ghost_readouts().emitted[i].out == block_of(
            x.own.ghost_readouts().emitted[i].invocation,
        ),
    ensures
        ({
            let k = x.own.ghost_readouts().emitted[i].invocation;
            &&& (k == 2 || k == 3) && x.own.ghost_readouts().emitted[i] == run_emission(k)
            &&& 0 <= q < x.path.lists.1.len() && listed_read(x.path.sides, x.path.lists.1[q])
                && x.path.lists.1[q].at == run_emission(k).read
            &&& read_bytes_of(x, x.path.lists.1[q]) == block_out(k)
        }),
{
    hide(tells);
    let (q, c) = lemma_entry(x, w, i);
    let k = x.own.ghost_readouts().emitted[i].invocation;
    lemma_block_bytes(c, read_bytes_of(x, x.path.lists.1[q]), k);
    q
}

// ---------------------------------------------------------------- The two outputs
/// An output that waits was written down before: the run has an entry of its record, whose numbers
/// are what the waiting bytes mean.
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
        x.own.ghost_readouts().ready[r].out.wf() && x.own.ghost_readouts().ready[r].out.meaning(
            block_codecs(),
        ) == Some(x.own.ghost_readouts().emitted[i].out),
{
    x.lemma_run_says(w);
    x.lemma_ready_emitted(w, r);
    lemma_formats(x.startup.pe);
    let y = x.own.ghost_readouts().ready[r];
    let v = ValueId {
        step: StepId(y.note.step as nat),
        node: <OneRule as DecodeSpec<OneOps>>::links(
            <OneRule as DecodeSpec<OneOps>>::words(&x.startup.rule),
        ).output,
    };
    reveal(emitted_at);
    choose|i: int|
        0 <= i < w.r.emitted.len() && (#[trigger] w.r.emitted[i]).invocation == y.record
            && w.r.emitted[i].value == v && y.out.meaning(w.sem.codecs) == Some(w.r.emitted[i].out)
}

/// Output `r` waits with the block of round `k`, as whole numbers: what running code compares
/// (`look_output`).
pub open spec fn waits_with<P: PageReusePolicy, B: Backend, W>(
    x: OneParts<P, B, W>,
    r: int,
    k: nat,
) -> bool {
    let y = x.own.ghost_readouts().ready[r];
    0 <= r < x.own.ghost_readouts().ready.len() && y.record == k && y.out.codec == TensorCodec::Int(
        WordKindData::U32,
    ) && y.out.bytes == block_out(k)
}

/// **An output that waits for its delivery with a round's block was written down as the run's**:
/// what running code saw of it is enough.
pub proof fn lemma_seen_output<P: PageReusePolicy, B: Backend, W>(
    x: OneParts<P, B, W>,
    w: Served,
    r: int,
    k: nat,
) -> (i: int)
    requires
        tells(x, w),
        k == 2 || k == 3,
        waits_with(x, r, k),
    ensures
        0 <= i < x.own.ghost_readouts().emitted.len(),
        x.own.ghost_readouts().emitted[i] == run_emission(k),
{
    let i = lemma_waits_name_earlier(x, w, r);
    lemma_bytes_mean_block(
        x.own.ghost_readouts().ready[r].out,
        k,
        x.own.ghost_readouts().emitted[i].out,
    );
    let _ = lemma_emission(x, w, i);
    i
}

/// The outputs `es` start with `a`, which is record 2's alone, and with `b`, whose output `j` is
/// record 3's.
#[verifier::opaque]
pub open spec fn both_first(es: Seq<Emission>, a: Seq<Emission>, b: Seq<Emission>, j: int) -> bool {
    &&& a == seq![run_emission(2)] && a.is_prefix_of(es)
    &&& 0 <= j < b.len() && b[j] == run_emission(3) && b.is_prefix_of(es)
}

/// **The first output**: a state that has collected three records and has the first round's block
/// waiting wrote down that one output.
pub proof fn lemma_first_output<P: PageReusePolicy, B: Backend, W>(
    x: OneParts<P, B, W>,
    w: Served,
    r: int,
)
    requires
        tells(x, w) && x.own.ghost_readouts().collected == 3,
        waits_with(x, r, 2),
    ensures
        x.own.ghost_readouts().emitted == seq![run_emission(2)],
{
    let i = lemma_seen_output(x, w, r, 2);
    let es = x.own.ghost_readouts().emitted;
    x.lemma_emitted_apart();
    if es.len() > 1 {
        let j = if i == 0 {
            1int
        } else {
            0
        };
        let _ = lemma_entry(x, w, j);
        assert(es[j].value == es[i].value);
        assert(false);
    }
    assert(es =~= seq![run_emission(2)]);
}

/// **The outputs of the end state are the run's two, in order.**
pub proof fn lemma_two_outputs<P: PageReusePolicy, B: Backend, W>(
    x: OneParts<P, B, W>,
    w: Served,
    a: Seq<Emission>,
    b: Seq<Emission>,
    j: int,
)
    requires
        tells(x, w),
        both_first(x.own.ghost_readouts().emitted, a, b, j),
    ensures
        x.own.ghost_readouts().emitted == seq![run_emission(2), run_emission(3)],
{
    reveal(both_first);
    let es = x.own.ghost_readouts().emitted;
    assert(es[0] == a[0] && es[j] == b[j]);
    x.lemma_emitted_apart();
    assert(j != 0) by {
        assert(run_emission(2).invocation != run_emission(3).invocation);
    }
    // A third output would have the value of one of the two.
    let i = if j == 1 {
        2int
    } else {
        1
    };
    if i < es.len() {
        let _ = lemma_entry(x, w, i);
        if es[i].invocation == 2 {
            assert(es[i].value == es[0].value);
        } else {
            assert(es[i].value == es[j].value);
        }
        assert(false);
    }
    assert(j == 1 && es.len() == 2);
    assert(es =~= seq![run_emission(2), run_emission(3)]);
}

// ---------------------------------------------------------------- The words
/// Read `q` of the list is of record `q + 2`, which reads its outbox.
pub open spec fn reads_listed<P: PageReusePolicy, B: Backend, W>(x: OneParts<P, B, W>) -> bool {
    &&& x.path.lists.1.len() == 2
    &&& forall|q: int|
        0 <= q < 2 ==> (#[trigger] x.path.lists.1[q]).at.step == q + 2 && x.path.lists.1[q].src
            == range_of(outbox_of((q + 2) as nat))
}

/// **The words that came back are the run's**, of a state with the run's two outputs.
pub proof fn lemma_words<P: PageReusePolicy, B: Backend, W>(x: OneParts<P, B, W>, w: Served)
    requires
        tells(x, w),
        reads_listed(x),
        x.own.ghost_readouts().emitted == seq![run_emission(2), run_emission(3)],
    ensures
        words_like(x.path),
{
    let l = x.path.lists.1;
    assert forall|q: int| 0 <= q < n_reads() implies read_back(
        x.path.sides,
        #[trigger] l[q],
        bytes_in(read_event(read_record(q)), outbox_of(read_record(q))),
    ) && l[q].src == range_of(outbox_of(read_record(q))) by {
        let k = read_record(q);
        assert(l[q].at.step == q + 2);
        let p = lemma_emission(x, w, q);
        assert(l[p].at.step == p + 2 && l[p].at.step == k);
        lemma_outbox_bytes(k);
        reveal(listed_read);
        let s = x.path.sides;
        assert(s.hosts()[l[q].j as int].ran()[l[q].n as int] == (HostWorkEntry::Read {
            src: l[q].src@,
            bytes: block_out(k),
        }));
        lemma_read_back_from(s, l[q], block_out(k));
    }
}

} // verus!
