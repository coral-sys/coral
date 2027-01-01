//! The words of `words_held`, at one memory. If the row tables have the batch's words
//! (`cells_match`), a pinned port of a unit whose items are the batch tokens has the item's own
//! batched request as its pin, and as many members as the request's chain has steps up to that
//! batch token (`lemma_pin_of_batch_token`).
//!
//! Every plan writes the two guards of such a pin and its member count in one form (`pin_form`,
//! `ends_at_token`). With `t` the item and `s` the pinned request: `t - starts[s]`,
//! `starts[s + 1] - t - 1` and `lens[s] - starts[s + 1] + t + 1`. A port that reads only the last
//! steps has that count less a word of the batch token, the first position that it reads
//! (`steps_from`). Exactly one request passes both guards: the starts do not decrease, even past
//! the batch, where the ranges are empty.
//!
//! A port that reads a value kept once for each block has as many members as a word of the batch
//! token says, and the unit's own facts tie that word to the lengths and the starts
//! (`ReadForm::ends`). If those are the batch's tables, the word is the number of the request's
//! blocks that are closed up to the batch token (`lemma_pin_blocks`).
//!
//! A port with the positions from before the record ends them by the sum `lens[s] - starts[s + 1] +
//! starts[s]`, the same at every batch token of the request (`steps_before`,
//! `stored::lemma_stored_counts`).
//!
//! The pin needs only the starts (`starts_hold`). So a port that has the step before its request's
//! piece, and counts no positions, is pinned by the same guards (`lemma_piece_pin`). Its other two
//! terms are one word for each request (`word_at_pinned_request`).
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, dead_code))]
#[cfg(verus_keep_ghost)]
use super::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::batch::BatchEntry;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::page_words::{lemma_buffer_word, table_word};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_cells::{cells_match, tokens_before, CellTables};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_picks::lemma_starts_between;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_states::starts_there;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::rows_param::param_term;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_cells::BatchPages;
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::WordKindData;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::ids::BufferIx;
#[cfg(verus_keep_ghost)]
use coral_plan_units::key_forms::from_token_word;
#[cfg(verus_keep_ghost)]
use coral_plan_units::paged_read::{entry, TableAt};
#[cfg(verus_keep_ghost)]
use coral_plan_units::before_record::{before_record, up_to_token};
#[cfg(verus_keep_ghost)]
use coral_plan_units::key_forms::{before_own, block_end, by_blocks, members_of};
#[cfg(verus_keep_ghost)]
use coral_plan_units::read_points::{lemma_port_parts, lemma_read_count, ReadForm};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::facts::lin_c;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::ranges::lemma_const_at;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::{member_count, Port};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::memory::*;
use vstd::prelude::*;

pub mod stored;

verus! {

// ---------------------------------------------------------------- The forms
/// The term `k + c * item`, where the item is coordinate 0.
// verus-lint: allow(no-new-open-spec): one linear term, which the plan's check compares
pub open spec fn item_plus(k: int, c: int) -> Linear {
    Linear { constant: k, terms: seq![(c, Var::Dim(DimId(0)))], stride_terms: Seq::empty() }
}

/// The word of table `t` at `k` entries after the pinned request's.
// verus-lint: allow(no-new-open-spec): one word, which the plan's check compares
pub open spec fn word_at(t: TableAt, kind: WordKindData, k: int) -> Word {
    Word {
        buffer: BufferId(t.buf as nat),
        index: Linear {
            constant: t.at + k,
            terms: seq![(1int, Var::Dim(DimId(3)))],
            stride_terms: Seq::empty(),
        },
        kind: kind.den(),
    }
}

/// `item - starts[request]`.
// verus-lint: allow(no-new-open-spec): one term, which the plan's check compares
pub open spec fn from_start(t: CellTables) -> Affine {
    Affine { linear: item_plus(0, 1), words: seq![(-1int, word_at(t.starts, t.kind, 0))] }
}

/// `starts[request + 1] - item - 1`.
// verus-lint: allow(no-new-open-spec): one term, which the plan's check compares
pub open spec fn to_end(t: CellTables) -> Affine {
    Affine { linear: item_plus(-1, -1), words: seq![(1int, word_at(t.starts, t.kind, 1))] }
}

/// `lens[request] - starts[request + 1] + item + own`: with `own` 1 the request's positions up to
/// the batch token's, with 0 those before it.
// verus-lint: allow(no-new-open-spec): one term, which the plan's check compares
pub open spec fn steps_to_item(t: CellTables, own: int) -> Affine {
    Affine {
        linear: item_plus(own, 1),
        words: seq![(1int, word_at(t.lens, t.kind, 0)), (-1int, word_at(t.starts, t.kind, 1))],
    }
}

/// `steps_to_item`, the batch token's own position included, less the word `w`.
// verus-lint: allow(no-new-open-spec): one term, which the plan's check compares
pub open spec fn steps_from(t: CellTables, w: Word) -> Affine {
    let all = steps_to_item(t, 1);
    Affine { linear: all.linear, words: all.words.push((-1int, w)) }
}

/// `lens[request] - starts[request + 1] + starts[request]`: the request's positions from before the
/// record.
// verus-lint: allow(no-new-open-spec): one term, which the plan's check compares
pub open spec fn steps_before(t: CellTables) -> Affine {
    Affine {
        linear: lin_c(0),
        words: seq![
            (1int, word_at(t.lens, t.kind, 0)),
            (-1int, word_at(t.starts, t.kind, 1)),
            (1int, word_at(t.starts, t.kind, 0)),
        ],
    }
}

/// `steps_before` less the word `w`: the request's positions from before the record, from the one
/// on that the word of the batch token says.
// verus-lint: allow(no-new-open-spec): one term, which the plan's check compares
pub open spec fn steps_before_from(t: CellTables, w: Word) -> Affine {
    let all = steps_before(t);
    Affine { linear: all.linear, words: all.words.push((-1int, w)) }
}

/// The word of table `t` at the pinned request, by itself.
// verus-lint: allow(no-new-open-spec): one term, which the plan's check compares
pub open spec fn word_at_pinned_request(t: TableAt, kind: WordKindData) -> Affine {
    Affine {
        linear: Linear { constant: 0, terms: Seq::empty(), stride_terms: Seq::empty() },
        words: seq![(1int, word_at(t, kind, 0))],
    }
}

/// The guards of a pin over the starts of `t`.
// verus-lint: allow(no-new-open-spec): two terms, which the plan's check compares
pub open spec fn pin_form(p: Pin, t: CellTables) -> bool {
    p.guards.len() == 2 && p.guards[0] == from_start(t) && p.guards[1] == to_end(t)
}

/// The member count of a port whose name has the index `x`, over the tables `t`, if its members end
/// at the batch token: the request's steps up to it, less the first one read if the name counts
/// from a word of the batch token. A name that counts from the request's first position stands for
/// the steps up to the batch token or for those before it, and the count says which (`before_own`).
// verus-lint: allow(no-new-open-spec): a choice between three terms, which the plan's check compares
pub open spec fn ends_at_token(a: Affine, x: Affine, t: CellTables) -> bool {
    if from_token_word(x) {
        a == steps_from(t, x.words[0].1)
    } else {
        a == steps_to_item(t, 1) || a == steps_to_item(t, 0)
    }
}

/// The sum that ends the members of a port with its request's positions from before the record
/// (`before_record::port_cut`), whose name has the index `x`: all of them, or those from the
/// position on that the word of the batch token says.
// verus-lint: allow(no-new-open-spec): a choice between two terms, which the plan's check compares
pub open spec fn stored_form(x: Affine, t: CellTables) -> Affine {
    if from_token_word(x) {
        steps_before_from(t, x.words[0].1)
    } else {
        steps_before(t)
    }
}

// ---------------------------------------------------------------- Their values
/// The value of `item_plus` at item `i` and pinned request `q`.
proof fn lemma_item_plus(args: Args, i: int, q: int, k: int, c: int)
    ensures
        eval_linear(args, pin_point(i, 0, q), item_plus(k, c)) == Some(k + c * i),
{
    reveal_with_fuel(sum_terms, 2);
    reveal_with_fuel(sum_strides, 1);
}

/// The value of `k` plus the pinned request's index, at pinned request `q`.
proof fn lemma_row_plus(args: Args, i: int, q: int, k: int)
    ensures
        eval_linear(
            args,
            pin_point(i, 0, q),
            Linear {
                constant: k,
                terms: seq![(1int, Var::Dim(DimId(3)))],
                stride_terms: Seq::empty(),
            },
        ) == Some(k + q),
{
    reveal_with_fuel(sum_terms, 2);
    reveal_with_fuel(sum_strides, 1);
    let ts = seq![(1int, Var::Dim(DimId(3)))];
    let pt = pin_point(i, 0, q);
    assert(ts[0] == (1int, Var::Dim(DimId(3))) && pt.len() == 4 && pt[3] == q);
    assert(var_val(args, pt, ts[0].1) == Some(q));
    assert(1 * q == q);
}

/// The table's word at pinned request `q`, `k` entries further on.
proof fn lemma_word_at(m: Mem, args: Args, t: TableAt, kind: WordKindData, i: int, q: int, k: int)
    ensures
        word_value(m, args, pin_point(i, 0, q), word_at(t, kind, k)) == table_word(
            m,
            args,
            t,
            kind,
            q + k,
        ),
{
    let (pt, l) = (pin_point(i, 0, q), word_at(t, kind, k).index);
    lemma_row_plus(args, i, q, t.at + k);
    lemma_buffer_word(m, args, pt, l, BufferIx(t.buf), kind, t.at + (q + k));
}

/// The value of a term with one word.
pub(super) proof fn lemma_one_word(m: Mem, args: Args, pt: Point, a: Affine, x: int, y: int)
    requires
        a.words.len() == 1,
        eval_linear(args, pt, a.linear) == Some(x),
        word_value(m, args, pt, a.words[0].1) == Some(y),
    ensures
        eval_affine(m, args, pt, a) == Some(x + a.words[0].0 * y),
{
    reveal_with_fuel(sum_words, 2);
}

/// The value of a term with two words.
proof fn lemma_two_words(m: Mem, args: Args, pt: Point, a: Affine, x: int, y: (int, int))
    requires
        a.words.len() == 2,
        eval_linear(args, pt, a.linear) == Some(x),
        word_value(m, args, pt, a.words[0].1) == Some(y.0),
        word_value(m, args, pt, a.words[1].1) == Some(y.1),
    ensures
        eval_affine(m, args, pt, a) == Some(x + a.words[0].0 * y.0 + a.words[1].0 * y.1),
{
    reveal_with_fuel(sum_words, 3);
}

/// The first guard's value at item `i` and pinned request `q`, whose start is `a`.
proof fn lemma_start_guard(m: Mem, args: Args, t: CellTables, i: int, q: int, a: int)
    requires
        table_word(m, args, t.starts, t.kind, q) == Some(a),
    ensures
        eval_affine(m, args, pin_point(i, 0, q), from_start(t)) == Some(i - a),
{
    let f = from_start(t);
    lemma_word_at(m, args, t.starts, t.kind, i, q, 0);
    lemma_item_plus(args, i, q, 0, 1);
    assert(f.words.len() == 1 && f.words[0] == (-1int, word_at(t.starts, t.kind, 0)));
    lemma_one_word(m, args, pin_point(i, 0, q), f, 1 * i, a);
    assert(-1 * a == -a);
}

/// The second guard's value at item `i` and pinned request `q`, if the next request's start is `b`.
proof fn lemma_end_guard(m: Mem, args: Args, t: CellTables, i: int, q: int, b: int)
    requires
        table_word(m, args, t.starts, t.kind, q + 1) == Some(b),
    ensures
        eval_affine(m, args, pin_point(i, 0, q), to_end(t)) == Some(b - i - 1),
{
    // Hidden: 214,213 with it, 284,744 without (dearest of four seeds).
    hide(eval_affine);
    let f = to_end(t);
    lemma_word_at(m, args, t.starts, t.kind, i, q, 1);
    lemma_item_plus(args, i, q, -1, -1);
    assert(f.words.len() == 1 && f.words[0] == (1int, word_at(t.starts, t.kind, 1)));
    lemma_one_word(m, args, pin_point(i, 0, q), f, -1 + -1 * i, b);
    assert(1 * b == b);
}

/// The two words of the member count at pinned request `q`: its length `of.0` and the next
/// request's start `of.1`.
proof fn lemma_count_words(
    m: Mem,
    args: Args,
    t: CellTables,
    i: int,
    q: int,
    own: int,
    of: (int, int),
)
    requires
        table_word(m, args, t.lens, t.kind, q) == Some(of.0),
        table_word(m, args, t.starts, t.kind, q + 1) == Some(of.1),
    ensures
        ({
            let ws = steps_to_item(t, own).words;
            &&& ws.len() == 2 && ws[0].0 == 1 && ws[1].0 == -1
            &&& word_value(m, args, pin_point(i, 0, q), ws[0].1) == Some(of.0)
            &&& word_value(m, args, pin_point(i, 0, q), ws[1].1) == Some(of.1)
        }),
{
    hide(word_value);
    hide(word_at);
    lemma_word_at(m, args, t.lens, t.kind, i, q, 0);
    lemma_word_at(m, args, t.starts, t.kind, i, q, 1);
    assert(steps_to_item(t, own).words[0] == (1int, word_at(t.lens, t.kind, 0)));
    assert(steps_to_item(t, own).words[1] == (-1int, word_at(t.starts, t.kind, 1)));
}

/// The member count's value at item `i` and pinned request `q`, if its length is `of.0` and the
/// next request's start is `of.1`.
proof fn lemma_count_term(
    m: Mem,
    args: Args,
    t: CellTables,
    i: int,
    q: int,
    own: int,
    of: (int, int),
)
    requires
        table_word(m, args, t.lens, t.kind, q) == Some(of.0),
        table_word(m, args, t.starts, t.kind, q + 1) == Some(of.1),
    ensures
        eval_affine(m, args, pin_point(i, 0, q), steps_to_item(t, own)) == Some(
            of.0 - of.1 + i + own,
        ),
{
    hide(eval_affine);
    hide(eval_linear);
    hide(word_value);
    hide(table_word);
    lemma_count_words(m, args, t, i, q, own, of);
    lemma_item_plus(args, i, q, own, 1);
    lemma_two_words(m, args, pin_point(i, 0, q), steps_to_item(t, own), own + 1 * i, of);
    assert(1 * of.0 == of.0 && -1 * of.1 == -of.1);
}

/// The value of `steps_before` at pinned request `q`, whose length is `of.0`, if the next request's
/// start is `of.1` and its own `of.2`.
proof fn lemma_before_term(m: Mem, args: Args, t: CellTables, i: int, q: int, of: (int, int, int))
    requires
        table_word(m, args, t.lens, t.kind, q) == Some(of.0),
        table_word(m, args, t.starts, t.kind, q + 1) == Some(of.1),
        table_word(m, args, t.starts, t.kind, q) == Some(of.2),
    ensures
        eval_affine(m, args, pin_point(i, 0, q), steps_before(t)) == Some(of.0 - of.1 + of.2),
        affine_pinned(steps_before(t), 1),
{
    hide(word_value);
    hide(table_word);
    let (f, pt) = (steps_before(t), pin_point(i, 0, q));
    lemma_word_at(m, args, t.lens, t.kind, i, q, 0);
    lemma_word_at(m, args, t.starts, t.kind, i, q, 1);
    lemma_word_at(m, args, t.starts, t.kind, i, q, 0);
    assert(f.words.len() == 3 && f.words[0] == (1int, word_at(t.lens, t.kind, 0)) && f.words[1] == (
        -1int,
        word_at(t.starts, t.kind, 1),
    ) && f.words[2] == (1int, word_at(t.starts, t.kind, 0)));
    assert(eval_linear(args, pt, f.linear) == Some(0int)) by {
        reveal_with_fuel(sum_terms, 1);
        reveal_with_fuel(sum_strides, 1);
    }
    reveal_with_fuel(sum_words, 4);
    assert(1 * of.0 == of.0 && -1 * of.1 == -of.1 && 1 * of.2 == of.2);
}

/// A sum over these three words, or over them and one of the batch token, says that it is of the
/// positions from before the record.
pub(super) proof fn lemma_before_form(x: Affine, t: CellTables)
    ensures
        before_record(stored_form(x, t)),
        stored_form(x, t).words.len() == if from_token_word(x) {
            4int
        } else {
            3
        },
{
}

/// `lemma_up_to_item`, for positions from a word of the batch token on.
proof fn lemma_up_to_item_from(t: CellTables, w: Word)
    ensures
        up_to_token(steps_before_from(t, w)) == steps_from(t, w),
{
    let (a, b) = (up_to_token(steps_before_from(t, w)), steps_from(t, w));
    assert(a.linear.terms =~= b.linear.terms);
    assert(a.linear.stride_terms =~= b.linear.stride_terms);
    assert(a.words =~= b.words);
}

/// The count of an operand that goes on from the positions before the record is that of a read up
/// to the batch token's own position.
proof fn lemma_up_to_item(t: CellTables)
    ensures
        up_to_token(steps_before(t)) == steps_to_item(t, 1),
{
    let (a, b) = (up_to_token(steps_before(t)), steps_to_item(t, 1));
    assert(a.linear.terms =~= b.linear.terms);
    assert(a.linear.stride_terms =~= b.linear.stride_terms);
    assert(a.words =~= b.words);
}

/// A pin whose range is the parameter `x` ranges over as many requests as the record's argument
/// says.
pub proof fn lemma_param_range(args: Args, p: Pin, x: nat, n: int)
    requires
        p.count == param_term(x),
        args.ints.contains_key(ParamId(x)) && args.ints[ParamId(x)] == n && n >= 0,
    ensures
        pin_count(args, p) == n,
{
    reveal_with_fuel(sum_terms, 2);
    reveal_with_fuel(sum_strides, 1);
    let ts = p.count.terms;
    assert(ts.len() == 1 && ts[0] == (1int, Var::Param(ParamId(x))));
    assert(var_val(args, Seq::empty(), ts[0].1) == Some(n));
    assert(1 * n == n);
}

/// The starts are the batch's, for every row of the tables and one more.
#[verifier::opaque]
pub(super) open spec fn starts_hold(m: Mem, args: Args, bt: Batch, t: CellTables) -> bool {
    forall|s: int|
        0 <= s <= t.requests ==> #[trigger] table_word(m, args, t.starts, t.kind, s) == Some(
            tokens_before(bt, s),
        )
}

/// The two guards' values at item `i` and pinned request `q`, a row of the tables.
proof fn lemma_guards(m: Mem, args: Args, bt: Batch, t: CellTables, i: int, q: int)
    requires
        starts_hold(m, args, bt, t),
        0 <= q < t.requests,
    ensures
        eval_affine(m, args, pin_point(i, 0, q), from_start(t)) == Some(i - tokens_before(bt, q)),
        eval_affine(m, args, pin_point(i, 0, q), to_end(t)) == Some(
            tokens_before(bt, q + 1) - i - 1,
        ),
{
    let (a, b) = (tokens_before(bt, q), tokens_before(bt, q + 1));
    assert(table_word(m, args, t.starts, t.kind, q) == Some(a) && table_word(
        m,
        args,
        t.starts,
        t.kind,
        q + 1,
    ) == Some(b)) by {
        reveal(starts_hold);
    }
    lemma_start_guard(m, args, t, i, q, a);
    lemma_end_guard(m, args, t, i, q, b);
}

/// The member count's value at item `i` and batched request `q`.
proof fn lemma_steps_to_item(
    m: Mem,
    args: Args,
    by: (BatchPages, Batch),
    t: CellTables,
    i: int,
    q: int,
    own: int,
)
    requires
        cells_match(m, args, by.0, by.1, t),
        0 <= q < by.1.requests@.len(),
    ensures
        eval_affine(m, args, pin_point(i, 0, q), steps_to_item(t, own)) == Some(
            by.1.requests@[q].old + by.1.requests@[q].count - tokens_before(by.1, q + 1) + i + own,
        ),
{
    let (n, b) = (by.1.requests@[q].old + by.1.requests@[q].count, tokens_before(by.1, q + 1));
    assert(table_word(m, args, t.lens, t.kind, q) == Some(n) && table_word(
        m,
        args,
        t.starts,
        t.kind,
        q + 1,
    ) == Some(b)) by {
        reveal(cells_match);
    }
    lemma_count_term(m, args, t, i, q, own, (n, b));
}

/// The word of a batch token is the same at the pinned point, whatever the member `at.1` and the
/// request `at.2`.
pub(super) proof fn lemma_request_word_pinned(m: Mem, args: Args, x: Affine, at: (int, int, int))
    requires
        from_token_word(x),
    ensures
        word_value(m, args, pin_point(at.0, at.1, at.2), x.words[0].1) == word_value(
            m,
            args,
            seq![at.0],
            x.words[0].1,
        ),
        linear_pinned(x.words[0].1.index, 1) && linear_pinned(x.words[0].1.index, 2),
{
    let l = x.words[0].1.index;
    assert(l.terms.len() == 1 && l.terms[0] == (1int, Var::Dim(DimId(0))));
    reveal_with_fuel(sum_terms, 2);
    reveal_with_fuel(sum_strides, 1);
    assert(eval_linear(args, pin_point(at.0, at.1, at.2), l) == eval_linear(args, seq![at.0], l));
}

/// The value of a term with two words, less one more word.
proof fn lemma_less_word(m: Mem, args: Args, pt: Point, a: Affine, w: Word, n: int, y: int)
    requires
        a.words.len() == 2 && eval_affine(m, args, pt, a) == Some(n),
        word_value(m, args, pt, w) == Some(y),
    ensures
        eval_affine(m, args, pt, Affine { linear: a.linear, words: a.words.push((-1int, w)) })
            == Some(n - y),
{
    let ws = a.words.push((-1int, w));
    assert(ws.len() == 3 && ws[0] == a.words[0] && ws[1] == a.words[1] && ws[2] == (-1int, w));
    reveal_with_fuel(sum_words, 4);
    assert(-1 * y == -y);
}

/// The value of `steps_from`, if that of `steps_to_item` is `n` and the word's is `y`.
proof fn lemma_steps_from(m: Mem, args: Args, t: CellTables, w: Word, pt: Point, n: int, y: int)
    requires
        eval_affine(m, args, pt, steps_to_item(t, 1)) == Some(n),
        word_value(m, args, pt, w) == Some(y),
    ensures
        eval_affine(m, args, pt, steps_from(t, w)) == Some(n - y),
{
    hide(eval_affine);
    hide(word_value);
    lemma_less_word(m, args, pt, steps_to_item(t, 1), w, n, y);
}

/// The value of `steps_before_from`, if that of `steps_before` is `n` and the word's is `y`.
proof fn lemma_steps_before_from(
    m: Mem,
    args: Args,
    t: CellTables,
    w: Word,
    pt: Point,
    n: int,
    y: int,
)
    requires
        eval_affine(m, args, pt, steps_before(t)) == Some(n),
        word_value(m, args, pt, w) == Some(y),
    ensures
        eval_affine(m, args, pt, steps_before_from(t, w)) == Some(n - y),
{
    hide(word_value);
    let (all, a) = (steps_before(t), steps_before_from(t, w));
    assert(all.words.len() == 3 && a.words.len() == 4);
    assert(a.words[0] == all.words[0] && a.words[1] == all.words[1] && a.words[2] == all.words[2]
        && a.words[3] == (-1int, w));
    reveal_with_fuel(sum_words, 5);
    assert(-1 * y == -y);
}

/// The count from a word of the batch token on reads only the item and the pinned request.
proof fn lemma_pinned_before_from(t: CellTables, w: Word)
    requires
        linear_pinned(w.index, 1),
    ensures
        affine_pinned(steps_before_from(t, w), 1),
{
    let (a, b) = (steps_before(t), steps_before_from(t, w));
    assert(affine_pinned(a, 1));
    assert forall|k: int| 0 <= k < b.words.len() implies linear_pinned(
        (#[trigger] b.words[k]).1.index,
        1,
    ) by {
        if k < a.words.len() {
            assert(b.words[k] == a.words[k]);
        }
    }
}

/// Two guards hold exactly if neither value is negative.
proof fn lemma_both_hold(m: Mem, args: Args, pt: Point, gs: Seq<Affine>, x: int, y: int)
    requires
        gs.len() == 2,
        eval_affine(m, args, pt, gs[0]) == Some(x),
        eval_affine(m, args, pt, gs[1]) == Some(y),
    ensures
        guards_hold(m, args, pt, gs) <==> x >= 0 && y >= 0,
{
    hide(eval_affine);
}

/// Request `q` passes both guards at item `i` exactly if batch token `i` is one of batched request
/// `q`'s.
proof fn lemma_hit(m: Mem, args: Args, bt: Batch, t: CellTables, p: Pin, i: int, q: int)
    requires
        starts_hold(m, args, bt, t),
        pin_form(p, t),
        0 <= q < t.requests,
    ensures
        pin_hit(m, args, p, i, q) <==> tokens_before(bt, q) <= i < tokens_before(bt, q + 1),
{
    lemma_guards(m, args, bt, t, i, q);
    lemma_both_hold(
        m,
        args,
        pin_point(i, 0, q),
        p.guards,
        i - tokens_before(bt, q),
        tokens_before(bt, q + 1) - i - 1,
    );
}

/// The starts do not decrease, even past the batch.
proof fn lemma_tokens_grow(bt: Batch, a: int, b: int)
    requires
        bt.wf(),
        0 <= a <= b,
    ensures
        tokens_before(bt, a) <= tokens_before(bt, b),
{
    let n = bt.requests@.len() as int;
    lemma_starts_between(
        bt,
        if a < n {
            a
        } else {
            n
        },
        if b < n {
            b
        } else {
            n
        },
    );
}

/// The member count reads only the item and the pinned request.
proof fn lemma_pinned_terms(t: CellTables, own: int)
    ensures
        affine_pinned(steps_to_item(t, own), 1),
{
}

/// The count from a word of the batch token also reads only the item and the pinned request.
proof fn lemma_pinned_from(t: CellTables, w: Word)
    requires
        linear_pinned(w.index, 1),
    ensures
        affine_pinned(steps_from(t, w), 1),
{
    let (a, b) = (steps_to_item(t, 1), steps_from(t, w));
    lemma_pinned_terms(t, 1);
    assert forall|k: int| 0 <= k < b.words.len() implies linear_pinned(
        (#[trigger] b.words[k]).1.index,
        1,
    ) by {
        if k < a.words.len() {
            assert(b.words[k] == a.words[k]);
        }
    }
}

/// The pin of batch token `i` of batched request `s` is `s`: no other request's range contains that
/// batch token.
pub(super) proof fn lemma_batch_token_pin(
    m: Mem,
    args: Args,
    bt: Batch,
    t: CellTables,
    p: Pin,
    at: (int, int),
)
    requires
        bt.wf(),
        starts_hold(m, args, bt, t),
        pin_form(p, t) && bt.requests@.len() <= pin_count(args, p) <= t.requests,
        0 <= at.0 < bt.requests@.len(),
        0 <= at.1 < bt.requests@[at.0].count,
    ensures
        pinned_at(m, args, p, first_token_index(bt.den(), at.0) + at.1) == Some(at.0),
{
    let (s, i) = at;
    let item = first_token_index(bt.den(), s) + i;
    bt.lemma_batch();
    bt.lemma_start_bounds(s);
    assert(tokens_before(bt, s) == first_token_index(bt.den(), s) && tokens_before(bt, s + 1)
        == first_token_index(bt.den(), s) + bt.requests@[s].count);
    assert(tokens_before(bt, s) <= item < tokens_before(bt, s + 1));
    lemma_hit(m, args, bt, t, p, item, s);
    assert forall|x: int|
        0 <= x < pin_count(args, p) && #[trigger] pin_hit(m, args, p, item, x) implies x == s by {
        lemma_hit(m, args, bt, t, p, item, x);
        if x < s {
            lemma_tokens_grow(bt, x + 1, s);
        } else if x > s {
            lemma_tokens_grow(bt, s + 1, x);
        }
    }
    lemma_pinned_at(m, args, p, item, s);
}

/// **The pin of batch token `i` of batched request `s` is `s`**, over tables that have the batch's
/// words, whatever the port counts by.
pub(super) proof fn lemma_batch_pin(
    m: Mem,
    args: Args,
    by: (BatchPages, Batch),
    t: CellTables,
    p: Pin,
    at: (int, int),
)
    requires
        by.1.wf(),
        cells_match(m, args, by.0, by.1, t),
        pin_form(p, t) && by.1.requests@.len() <= pin_count(args, p) <= t.requests,
        0 <= at.0 < by.1.requests@.len(),
        0 <= at.1 < by.1.requests@[at.0].count,
    ensures
        pinned_at(m, args, p, first_token_index(by.1.den(), at.0) + at.1) == Some(at.0),
{
    assert(starts_hold(m, args, by.1, t)) by {
        reveal(cells_match);
        reveal(starts_hold);
    }
    lemma_batch_token_pin(m, args, by.1, t, p, at);
}

/// **The pin of batch token `i` of batched request `s` is `s`**, if the starts that its guards read
/// are the batch's. Nothing is asked of the lengths and the slots.
pub proof fn lemma_piece_pin(m: Mem, args: Args, bt: Batch, t: CellTables, p: Pin, at: (int, int))
    requires
        bt.wf(),
        starts_there(m, args, Some((t.starts, t.kind)), t.requests, bt.den()),
        pin_form(p, t) && bt.requests@.len() <= pin_count(args, p) <= t.requests,
        0 <= at.0 < bt.den().len(),
        0 <= at.1 < bt.den()[at.0].count,
    ensures
        pinned_at(m, args, p, first_token_index(bt.den(), at.0) + at.1) == Some(at.0),
        table_word(m, args, t.starts, t.kind, at.0) == Some(first_token_index(bt.den(), at.0)),
{
    bt.lemma_batch();
    reveal(starts_there);
    assert(starts_hold(m, args, bt, t)) by {
        reveal(starts_hold);
    }
    lemma_batch_token_pin(m, args, bt, t, p, at);
}

/// The value of a table's word at the pinned request `q`, for use in a member's term and as a
/// count.
pub proof fn lemma_word_at_pinned_request(
    m: Mem,
    args: Args,
    t: TableAt,
    kind: WordKindData,
    i: int,
    q: int,
    x: int,
)
    requires
        table_word(m, args, t, kind, q) == Some(x),
    ensures
        eval_affine(m, args, pin_point(i, 0, q), word_at_pinned_request(t, kind)) == Some(x),
        affine_pinned(word_at_pinned_request(t, kind), 1) && affine_pinned(
            word_at_pinned_request(t, kind),
            2,
        ),
{
    let a = word_at_pinned_request(t, kind);
    assert(eval_linear(args, pin_point(i, 0, q), a.linear) == Some(0int)) by {
        reveal_with_fuel(sum_terms, 1);
        reveal_with_fuel(sum_strides, 1);
    }
    lemma_word_at(m, args, t, kind, i, q, 0);
    assert(a.words.len() == 1 && a.words[0] == (1int, word_at(t, kind, 0)));
    lemma_one_word(m, args, pin_point(i, 0, q), a, 0, x);
    assert(1 * x == x);
}

/// **The pin and the member count of batch token `i` of batched request `s`**, if the tables `t`
/// have the batch's words. The pin is `s`. The port has a member for each step of the request up to
/// that batch token, or for each before it, as its count says (`stored::lemma_stored_counts` has
/// the ports with the positions from before the record); if its name `x` counts from a word of the
/// batch token, the members begin at the position that the word says. The pin ranges over at least
/// the batch's requests and at most the rows of the tables.
pub proof fn lemma_pin_of_batch_token(
    m: Mem,
    args: Args,
    by: (BatchPages, Batch),
    t: CellTables,
    port: Port,
    x: Affine,
    at: (int, int),
)
    requires
        by.1.wf(),
        cells_match(m, args, by.0, by.1, t),
        port.pin.get() matches Some(p) && pin_form(p, t) && by.1.requests@.len() <= pin_count(
            args,
            p,
        ) <= t.requests,
        ends_at_token(port.members, x, t),
        0 <= at.0 < by.1.requests@.len(),
        0 <= at.1 < by.1.requests@[at.0].count,
    ensures
        ({
            let item = first_token_index(by.1.den(), at.0) + at.1;
            &&& pinned_at(m, args, port.pin.get()->Some_0, item) == Some(at.0)
            &&& !from_token_word(x) ==> member_count(m, args, port, item)
                == by.1.requests@[at.0].old + at.1 + if before_own(port.members) {
                0int
            } else {
                1
            }
            &&& from_token_word(x) ==> (word_value(m, args, seq![item], x.words[0].1) matches Some(
                y,
            ) ==> member_count(m, args, port, item) == by.1.requests@[at.0].old + at.1 + 1 - y)
        }),
{
    // Hidden: 704,383 with it, 866,266 without (dearest of four seeds).
    hide(eval_affine);
    hide(pin_hit);
    let (bt, (s, i)) = (by.1, at);
    let p = port.pin.get()->Some_0;
    let n = bt.requests@.len() as int;
    let item = first_token_index(bt.den(), s) + i;
    bt.lemma_batch();
    bt.lemma_start_bounds(s);
    assert(tokens_before(bt, s + 1) == first_token_index(bt.den(), s) + bt.requests@[s].count);
    assert(starts_hold(m, args, bt, t)) by {
        reveal(cells_match);
        reveal(starts_hold);
    }
    lemma_batch_token_pin(m, args, bt, t, p, at);
    let own = if from_token_word(x) {
        1
    } else {
        port.members.linear.constant
    };
    lemma_steps_to_item(m, args, by, t, item, s, own);
    lemma_pinned_terms(t, own);
    if from_token_word(x) {
        lemma_request_word_pinned(m, args, x, (item, 0, s));
        if let Some(y) = word_value(m, args, seq![item], x.words[0].1) {
            lemma_steps_from(
                m,
                args,
                t,
                x.words[0].1,
                pin_point(item, 0, s),
                bt.requests@[s].old + i + 1,
                y,
            );
            lemma_pinned_from(t, x.words[0].1);
        }
    }
}

/// The read `f` counts its members by the closed blocks of its requests, over the lengths and the
/// starts of `t`, and the name's index `x` has the same block length.
// verus-lint: allow(no-new-open-spec): five equations between a read's form and the tables, which the plan's check compares
pub open spec fn blocks_over(f: ReadForm, x: Affine, t: CellTables) -> bool {
    f.lens == t.lens && f.r.b == t.starts && t.kind is I32 && (f.ends matches Some(w) && w.block
        >= 2 && block_end(x, w.block as int))
}

/// An entry of an i32 table is the table's word.
pub proof fn lemma_entry_word(m: Mem, args: Args, b: TableAt, x: int)
    ensures
        entry(m, args, b, x) == table_word(m, args, b, WordKindData::I32, x),
{
    reveal(entry);
    lemma_const_at(args, Seq::empty(), b.at + x);
    lemma_buffer_word(
        m,
        args,
        Seq::empty(),
        lin_c(b.at + x),
        BufferIx(b.buf),
        WordKindData::I32,
        b.at + x,
    );
}

/// **The pin and the member count of batch token `i` of batched request `s` at a port that reads a
/// value kept once for each block**: the pin is `s`, and the port has a member for each block of
/// the request that is closed up to that batch token.
pub proof fn lemma_pin_blocks(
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
        cells_match(m, args, by.0, by.1, t),
        on.0.pin.get() matches Some(p) && pin_form(p, t) && by.1.requests@.len() <= pin_count(
            args,
            p,
        ) <= t.requests,
        on.2.port(on.0, on.1) && on.2.held(m, args) && blocks_over(on.2, x, t),
        0 <= at.0 < by.1.requests@.len(),
        0 <= at.1 < by.1.requests@[at.0].count,
        first_token_index(by.1.den(), at.0) + at.1 < on.2.live(args),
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
    let item = first_token_index(bt.den(), s) + i;
    bt.lemma_batch();
    bt.lemma_start_bounds(s);
    assert(starts_hold(m, args, bt, t)) by {
        reveal(cells_match);
        reveal(starts_hold);
    }
    lemma_batch_token_pin(m, args, bt, t, p, at);
    lemma_port_parts(f, port, items);
    lemma_pinned(f.pin());
    assert(0 <= item) by {
        assert(tokens_before(bt, s) == first_token_index(bt.den(), s));
    }
    let q = lemma_read_count(m, args, f, item);
    assert(q == s);
    lemma_entry_word(m, args, f.lens, s);
    lemma_entry_word(m, args, f.r.b, s + 1);
    assert(table_word(m, args, t.lens, t.kind, s) == Some(
        bt.requests@[s].old + bt.requests@[s].count,
    ) && table_word(m, args, t.starts, t.kind, s + 1) == Some(tokens_before(bt, s + 1))) by {
        reveal(cells_match);
    }
    assert(tokens_before(bt, s + 1) == first_token_index(bt.den(), s) + bt.requests@[s].count);
    assert(f.own(m, args, item, s) == bt.requests@[s].old + i + 1);
    let w = f.ends->Some_0;
    assert(x.linear.terms.len() == 1 && x.linear.terms[0] == (w.block as int, Var::Dim(DimId(1))));
}

} // verus!
