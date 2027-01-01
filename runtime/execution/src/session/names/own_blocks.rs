//! **The members of a port that reads a value kept once a block, from what is known at one batch
//! token.** `pins::lemma_pin_blocks` takes the facts about the count of closed blocks for all batch
//! tokens. A unit that has the batch tokens of one GPU has them for its own alone, and one batch
//! token needs no other: the lengths and the starts are the record's.
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, dead_code))]
#[cfg(verus_keep_ghost)]
use super::pins::{
    blocks_over, lemma_batch_token_pin, lemma_entry_word, lemma_one_word, pin_form, starts_hold,
};
#[cfg(verus_keep_ghost)]
use super::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::page_words::table_word;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_states::starts_say;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_cells::{
    cells_at, cells_say, lens_say, words_say, lemma_cells_at, tokens_before, BatchPages, CellTables,
};
#[cfg(verus_keep_ghost)]
use coral_math::blocks::lemma_block_quotient;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::ranges::lemma_const_at;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::card_rows::holds_at;
#[cfg(verus_keep_ghost)]
use coral_plan_units::key_forms::{by_blocks, members_of};
#[cfg(verus_keep_ghost)]
use coral_plan_units::paged_read::{
    dims_lin, entry, lemma_dims_one, lemma_param_at, lemma_table_at, scaled_param, table,
};
#[cfg(verus_keep_ghost)]
use coral_plan_units::read_points::{lemma_port_parts, lemma_three_words, ClosedAt, ReadForm};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::{member_count, Port};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{lemma_mul_is_distributive_add, lemma_mul_unary_negation};
use vstd::prelude::*;

verus! {

/// The count has a value at batch token `t`, by the fact that it is not negative.
proof fn lemma_count_there(m: Mem, args: Args, f: ReadForm, w: ClosedAt, t: int)
    requires
        0 <= t && args.ints.contains_key(ParamId(f.token_count_param as nat)) && t
            < args.ints[ParamId(f.token_count_param as nat)],
        holds_at(m, args, f.closed_low(w), seq![t]),
    ensures
        entry(m, args, w.closed, t) is Some,
{
    let (pt, low): (Point, MemAssert) = (seq![t], f.closed_low(w));
    let e = low->AllHold_conclusion;
    lemma_param_at(args, pt, 1, f.token_count_param as nat);
    lemma_table_at(m, args, pt, w.closed, 0, 0);
    assert(eval_affine(m, args, pt, e) is Some) by {
        reveal(holds_at);
        assert(in_box(args, pt, 1, low->AllHold_bounds));
        assert(guards_hold(m, args, pt, low->AllHold_guards));
    }
    reveal_with_fuel(sum_words, 2);
    assert(e.words[0].1 == table(w.closed, 0, 0));
}

/// The batch token `t` and the request `s` are of the step.
// verus-lint: allow(no-new-open-spec): two bounds, read whole
pub(super) open spec fn of_step(args: Args, f: ReadForm, t: int, s: int) -> bool {
    &&& 0 <= t && args.ints.contains_key(ParamId(f.token_count_param as nat)) && t
        < args.ints[ParamId(f.token_count_param as nat)]
    &&& 0 <= s && args.ints.contains_key(ParamId(f.r.s as nat)) && s < args.ints[ParamId(
        f.r.s as nat,
    )]
}

/// The value of the first guard of `ReadForm::own_token`: `a` is where the request's batch tokens
/// start.
proof fn lemma_own_start(m: Mem, args: Args, f: ReadForm, t: int, s: int, a: int)
    requires
        entry(m, args, f.r.b, s) == Some(a),
    ensures
        eval_affine(m, args, seq![t, s], f.own_token()[0]) == Some(t - a),
{
    hide(word_value);
    let pt: Point = seq![t, s];
    lemma_table_at(m, args, pt, f.r.b, 0, 1);
    lemma_dims_one(args, pt, 0, 1, 0);
    lemma_one_word(m, args, pt, f.own_token()[0], t, a);
}

/// The value of the second: `b` is where the next request's start.
proof fn lemma_own_end(m: Mem, args: Args, f: ReadForm, t: int, s: int, b: int)
    requires
        entry(m, args, f.r.b, s + 1) == Some(b),
    ensures
        eval_affine(m, args, seq![t, s], f.own_token()[1]) == Some(b - 1 - t),
{
    hide(word_value);
    let pt: Point = seq![t, s];
    lemma_table_at(m, args, pt, f.r.b, 1, 1);
    lemma_dims_one(args, pt, -1, -1, 0);
    lemma_one_word(m, args, pt, f.own_token()[1], -1 - t, b);
}

/// Two guards that hold are guards that hold, with none behind them.
proof fn lemma_two_guards(m: Mem, args: Args, pt: Point, gs: Seq<Affine>, x: int, y: int)
    requires
        gs.len() == 2,
        eval_affine(m, args, pt, gs[0]) == Some(x) && x >= 0,
        eval_affine(m, args, pt, gs[1]) == Some(y) && y >= 0,
    ensures
        guards_hold(m, args, pt, gs + Seq::<Affine>::empty()),
{
    assert(gs + Seq::<Affine>::empty() =~= gs);
    assert forall|k: int| 0 <= k < gs.len() implies match #[trigger] eval_affine(
        m,
        args,
        pt,
        gs[k],
    ) {
        Some(g) => g >= 0,
        None => false,
    } by {
        assert(k == 0 || k == 1);
    }
}

/// A batch token and a request of the step are in the box of the facts about both.
proof fn lemma_in_two(args: Args, f: ReadForm, t: int, s: int)
    requires
        of_step(args, f, t, s),
    ensures
        in_box(
            args,
            seq![t, s],
            2,
            seq![scaled_param(1, f.token_count_param), scaled_param(1, f.r.s)],
        ),
{
    let pt: Point = seq![t, s];
    lemma_param_at(args, pt, 1, f.token_count_param as nat);
    lemma_param_at(args, pt, 1, f.r.s as nat);
}

/// What a fact about each batch token and its request says at batch token `t` of request `s`.
proof fn lemma_token_fact(m: Mem, args: Args, f: ReadForm, c: Affine, t: int, s: int)
    requires
        of_step(args, f, t, s),
        entry(m, args, f.r.b, s) matches Some(a) && a <= t,
        entry(m, args, f.r.b, s + 1) matches Some(b) && t < b,
        holds_at(m, args, f.for_tokens(Seq::empty(), c), seq![t, s]),
    ensures
        eval_affine(m, args, seq![t, s], c) matches Some(y) && y >= 0,
{
    hide(word_value);
    let (a, b) = (entry(m, args, f.r.b, s)->Some_0, entry(m, args, f.r.b, s + 1)->Some_0);
    lemma_own_start(m, args, f, t, s, a);
    lemma_own_end(m, args, f, t, s, b);
    lemma_two_guards(m, args, seq![t, s], f.own_token(), t - a, b - 1 - t);
    lemma_in_two(args, f, t, s);
    lemma_fact_there(m, args, f.for_tokens(Seq::empty(), c), seq![t, s]);
}

/// What a fact says at a point of its box where its guards hold.
proof fn lemma_fact_there(m: Mem, args: Args, f: MemAssert, pt: Point)
    requires
        holds_at(m, args, f, pt),
        f matches MemAssert::AllHold { rank, bounds, guards, .. } && in_box(args, pt, rank, bounds)
            && guards_hold(m, args, pt, guards),
    ensures
        eval_affine(m, args, pt, f->AllHold_conclusion) matches Some(y) && y >= 0,
{
    reveal(holds_at);
}

/// The three words of the two facts about the blocks, at batch token `t` of request `s`.
proof fn lemma_block_words(m: Mem, args: Args, f: ReadForm, w: ClosedAt, t: int, s: int)
    ensures
        word_value(m, args, seq![t, s], table(f.lens, 0, 1)) == entry(m, args, f.lens, s),
        word_value(m, args, seq![t, s], table(f.r.b, 1, 1)) == entry(m, args, f.r.b, s + 1),
        word_value(m, args, seq![t, s], table(w.closed, 0, 0)) == entry(m, args, w.closed, t),
{
    let pt: Point = seq![t, s];
    lemma_table_at(m, args, pt, f.lens, 0, 1);
    lemma_table_at(m, args, pt, f.r.b, 1, 1);
    lemma_table_at(m, args, pt, w.closed, 0, 0);
}

/// The end of the fact that no block is open, as a number: `n.0` is the request's length, `n.1`
/// where the next request's batch tokens start, `n.2` the count.
proof fn lemma_whole_end(
    m: Mem,
    args: Args,
    f: ReadForm,
    w: ClosedAt,
    (t, s): (int, int),
    n: (int, int, int),
)
    requires
        entry(m, args, f.lens, s) == Some(n.0) && entry(m, args, f.r.b, s + 1) == Some(n.1)
            && entry(m, args, w.closed, t) == Some(n.2),
    ensures
        eval_affine(m, args, seq![t, s], f.whole_blocks(w)) == Some(
            1 + t + n.0 - n.1 - w.block * n.2,
        ),
{
    hide(word_value);
    let (pt, k): (Point, int) = (seq![t, s], w.block as int);
    let ws = (table(f.lens, 0, 1), table(f.r.b, 1, 1), table(w.closed, 0, 0));
    lemma_block_words(m, args, f, w, t, s);
    lemma_dims_one(args, pt, 1, 1, 0);
    lemma_three_words(m, args, pt, dims_lin(1, seq![(1, 0)]), (1, -1, -k), ws);
    lemma_mul_unary_negation(k, n.2);
}

/// The end of the fact that no closed block is left out, of the same numbers.
proof fn lemma_more_end(
    m: Mem,
    args: Args,
    f: ReadForm,
    w: ClosedAt,
    (t, s): (int, int),
    n: (int, int, int),
)
    requires
        entry(m, args, f.lens, s) == Some(n.0) && entry(m, args, f.r.b, s + 1) == Some(n.1)
            && entry(m, args, w.closed, t) == Some(n.2),
    ensures
        eval_affine(m, args, seq![t, s], f.no_block_more(w)) == Some(
            w.block - 2 - t - n.0 + n.1 + w.block * n.2,
        ),
{
    hide(word_value);
    let (pt, k): (Point, int) = (seq![t, s], w.block as int);
    let ws = (table(f.lens, 0, 1), table(f.r.b, 1, 1), table(w.closed, 0, 0));
    lemma_block_words(m, args, f, w, t, s);
    lemma_dims_one(args, pt, k - 2, -1, 0);
    lemma_three_words(m, args, pt, dims_lin(k - 2, seq![(-1, 0)]), (-1, 1, k), ws);
}

/// The word of batch token `t` of request `s` counts the blocks that are closed up to its own
/// position, if the three facts about it hold at that batch token.
proof fn lemma_count_at(m: Mem, args: Args, f: ReadForm, w: ClosedAt, t: int, s: int)
    requires
        w.block >= 2 && of_step(args, f, t, s),
        entry(m, args, f.lens, s) is Some,
        entry(m, args, f.r.b, s) matches Some(a) && a <= t,
        entry(m, args, f.r.b, s + 1) matches Some(b) && t < b,
        holds_at(m, args, f.closed_low(w), seq![t]),
        holds_at(m, args, f.for_tokens(Seq::empty(), f.whole_blocks(w)), seq![t, s]),
        holds_at(m, args, f.for_tokens(Seq::empty(), f.no_block_more(w)), seq![t, s]),
    ensures
        entry(m, args, w.closed, t) == Some(f.own(m, args, t, s) / (w.block as int)),
{
    lemma_count_there(m, args, f, w, t);
    lemma_token_fact(m, args, f, f.whole_blocks(w), t, s);
    lemma_token_fact(m, args, f, f.no_block_more(w), t, s);
    let len = entry(m, args, f.lens, s)->Some_0;
    let b = entry(m, args, f.r.b, s + 1)->Some_0;
    let c = entry(m, args, w.closed, t)->Some_0;
    lemma_whole_end(m, args, f, w, (t, s), (len, b, c));
    lemma_more_end(m, args, f, w, (t, s), (len, b, c));
    lemma_mul_is_distributive_add(w.block as int, c, 1);
    lemma_block_quotient(w.block as int, f.own(m, args, t, s), c + 1);
}

/// **The word of a batch token counts the closed blocks up to its position in its request's
/// sequence**, over tables that hold the batch's lengths and starts.
proof fn lemma_batch_count(
    m: Mem,
    args: Args,
    by: (BatchPages, Batch),
    t: CellTables,
    (f, x): (ReadForm, Affine),
    at: (int, int),
)
    requires
        by.1.wf() && cells_say(cells_at(m, args, t), by.0, by.1, t),
        by.1.requests@.len() <= t.requests && blocks_over(f, x, t),
        0 <= at.0 < by.1.requests@.len(),
        0 <= at.1 < by.1.requests@[at.0].count,
        ({
            let (item, w) = (first_token_index(by.1.den(), at.0) + at.1, f.ends->Some_0);
            &&& of_step(args, f, item, at.0)
            &&& holds_at(m, args, f.closed_low(w), seq![item])
            &&& holds_at(m, args, f.for_tokens(Seq::empty(), f.whole_blocks(w)), seq![item, at.0])
            &&& holds_at(m, args, f.for_tokens(Seq::empty(), f.no_block_more(w)), seq![item, at.0])
        }),
    ensures
        entry(m, args, f.ends->Some_0.closed, first_token_index(by.1.den(), at.0) + at.1) == Some(
            (by.1.requests@[at.0].old + at.1 + 1) / (f.ends->Some_0.block as int),
        ),
{
    let (bt, (s, i)) = (by.1, at);
    let (item, w) = (first_token_index(bt.den(), s) + i, f.ends->Some_0);
    bt.lemma_batch();
    bt.lemma_start_bounds(s);
    assert(tokens_before(bt, s) == first_token_index(bt.den(), s) && tokens_before(bt, s + 1)
        == first_token_index(bt.den(), s) + bt.requests@[s].count);
    lemma_entry_word(m, args, f.lens, s);
    lemma_entry_word(m, args, f.r.b, s);
    lemma_entry_word(m, args, f.r.b, s + 1);
    assert(table_word(m, args, t.lens, t.kind, s) == Some(
        bt.requests@[s].old + bt.requests@[s].count,
    ) && table_word(m, args, t.starts, t.kind, s) == Some(tokens_before(bt, s)) && table_word(
        m,
        args,
        t.starts,
        t.kind,
        s + 1,
    ) == Some(tokens_before(bt, s + 1))) by {
        reveal(cells_say);
        reveal(words_say);
        reveal(lens_say);
        reveal(starts_say);
        lemma_cells_at(m, args, t);
    }
    lemma_count_at(m, args, f, w, item, s);
    assert(f.own(m, args, item, s) == bt.requests@[s].old + i + 1);
}

/// **`lemma_pin_blocks`, where the facts about the count hold at the batch token itself**: a unit
/// that has a part of the batch tokens, said as the step's, has them for its own alone.
pub(super) proof fn lemma_pin_blocks_at(
    m: Mem,
    args: Args,
    by: (BatchPages, Batch),
    t: CellTables,
    on: (Port, Affine, ReadForm),
    x: Affine,
    at: (int, int),
)
    requires
        by.1.wf(),
        cells_say(cells_at(m, args, t), by.0, by.1, t),
        on.0.pin.get() matches Some(p) && pin_form(p, t) && by.1.requests@.len() <= pin_count(
            args,
            p,
        ) <= t.requests,
        on.2.port(on.0, on.1) && blocks_over(on.2, x, t),
        0 <= at.0 < by.1.requests@.len(),
        0 <= at.1 < by.1.requests@[at.0].count,
        ({
            let (f, item) = (on.2, first_token_index(by.1.den(), at.0) + at.1);
            let w = f.ends->Some_0;
            &&& of_step(args, f, item, at.0)
            &&& holds_at(m, args, f.closed_low(w), seq![item])
            &&& holds_at(m, args, f.for_tokens(Seq::empty(), f.whole_blocks(w)), seq![item, at.0])
            &&& holds_at(m, args, f.for_tokens(Seq::empty(), f.no_block_more(w)), seq![item, at.0])
        }),
    ensures
        ({
            let item = first_token_index(by.1.den(), at.0) + at.1;
            &&& pinned_at(m, args, on.0.pin.get()->Some_0, item) == Some(at.0)
            &&& by_blocks(x) && member_count(m, args, on.0, item) == members_of(
                x,
                by.1.requests@[at.0].old + at.1 + 1,
            )
        }),
{
    let ((port, items, f), bt, (s, i)) = (on, by.1, at);
    let p = port.pin.get()->Some_0;
    let (item, w) = (first_token_index(bt.den(), s) + i, f.ends->Some_0);
    bt.lemma_batch();
    bt.lemma_start_bounds(s);
    assert(starts_hold(m, args, bt, t)) by {
        reveal(cells_say);
        reveal(words_say);
        reveal(lens_say);
        reveal(cells_at);
        reveal(starts_hold);
    }
    lemma_batch_token_pin(m, args, bt, t, p, at);
    lemma_port_parts(f, port, items);
    lemma_pinned(f.pin());
    lemma_batch_count(m, args, by, t, (f, x), at);
    let pt = pin_point(item, 0, s);
    lemma_const_at(args, pt, 0);
    lemma_table_at(m, args, pt, w.closed, 0, 0);
    lemma_one_word(m, args, pt, f.count(), 0, entry(m, args, w.closed, item)->Some_0);
    assert(affine_pinned(f.count(), 1));
    assert(x.linear.terms.len() == 1 && x.linear.terms[0] == (w.block as int, Var::Dim(DimId(1))));
}

} // verus!
