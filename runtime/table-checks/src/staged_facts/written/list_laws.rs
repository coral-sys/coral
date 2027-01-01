//! **What a written list of blocks says, as laws**: the five kinds of facts that a plan states of
//! it (`record_run_facts`), each proved for every batch. A run is the steps of one batched request,
//! and the list cuts each run into blocks.
//!
//! - The first begin is 0, and the last block has a place.
//! - Run `r` has `begins[r + 1] - begins[r]` blocks: its steps divided by the block's size, rounded
//!   up.
//! - Place `k`, where `begins[r] <= k < begins[r + 1]`, holds `r`, or it holds `k - begins[r]`.
//! - After the last block a place holds what the plan says.
//!
//! [`list_laws`] makes them from the plan's own tables, once for a plan. Verified startup then
//! looks for each fact among them.
#![allow(
    non_shorthand_field_patterns,
    reason = "the verus! macro writes a field pattern `x` out as `x: x`"
)]
#[cfg(verus_keep_ghost)]
use super::super::{
    record_cells::{lemma_next_tokens, tokens_before},
    record_states::starts_say,
};
#[cfg(verus_keep_ghost)]
use coral_plan_input_tables::column::{column_at, lemma_words_of, step_of, word_of, words_of};
use coral_plan_input_tables::column::width_of;
use super::super::record_write_runs::{ListWord, RunList, RunTable, RunsWritePlan};
use super::guarded::{Flat, GuardedLaw, WordSum, Spot};
use super::laws::{IndexedLaw, IndexedWordSum, WordPlace, IndexSum};
#[cfg(verus_keep_ghost)]
use super::{block_lists::*, guarded::*, laws::*};
#[cfg(verus_keep_ghost)]
use crate::batch::Batch;
use coral_plan_ir::data::kind_width;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::word_width;
use coral_spec::model::value::WordKindData;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{
    lemma_mul_basics, lemma_mul_inequality, lemma_mul_is_commutative, lemma_mul_nonnegative,
    lemma_mul_unary_negation, lemma_mul_upper_bound,
};
#[cfg(verus_keep_ghost)]
pub use coral_plan_dataflow::guarded_words::{lemma_points, place_point};
use vstd::prelude::*;

verus! {

/// Where a store's starts lie in the block: `rows + 1` words of kind `kind` from byte `at` on.
#[derive(Clone, Copy)]
pub struct StartsAt {
    /// The first byte.
    pub at: usize,
    /// The kind of the words.
    pub kind: WordKindData,
    /// How many batched requests the table has room for.
    pub requests: u32,
}

/// The words of the starts `w` in block `b`; written, they say what `starts_say` asks.
// verus-lint: allow(bytes, no-new-open-spec): the words at one column, which every law unfolds
pub open spec fn starts_words(b: Seq<u8>, w: StartsAt) -> Seq<int> {
    words_of(b, column_at(w.at, w.kind, w.requests + 1))
}

/// `starts_say` of the starts in block `b`, read word by word: start `s` is `tokens_before(s)`.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
pub proof fn lemma_starts_word(b: Seq<u8>, w: StartsAt, batch: Batch)
    requires
        starts_say(starts_words(b, w), batch.den(), w.requests as int),
    ensures
        forall|s: int|
            0 <= s <= w.requests ==> #[trigger] word_of(
                b,
                column_at(w.at, w.kind, w.requests + 1),
                s,
            ) == tokens_before(batch, s),
{
    reveal(starts_say);
    batch.lemma_batch();
    lemma_words_of(b, column_at(w.at, w.kind, w.requests + 1));
    assert forall|s: int| 0 <= s <= w.requests implies #[trigger] word_of(
        b,
        column_at(w.at, w.kind, w.requests + 1),
        s,
    ) == tokens_before(batch, s) by {
        assert(starts_words(b, w).len() == w.requests + 1);
        assert(starts_words(b, w)[s] == word_of(b, column_at(w.at, w.kind, w.requests + 1), s));
    }
}

/// A list as its laws read it: the plan's lists, the list's table of begins, and the starts of the
/// batched requests whose steps it cuts.
pub ghost struct BlockListTables {
    /// The plan's lists.
    pub p: RunsWritePlan,
    /// The table of begins, by position.
    pub begins: int,
    /// The starts.
    pub starts: StartsAt,
}

/// The begins stand word after word, and there is a start for each run of the list.
// verus-lint: allow(no-new-open-spec): what verified startup looks at of a table of begins
pub open spec fn begins_ok(o: BlockListTables) -> bool {
    &&& 0 <= o.begins < o.p.tables@.len() && o.p.tables@[o.begins].word is Begins
        && o.p.tables@[o.begins].step == step_of(o.p.tables@[o.begins].kind)
    &&& o.p.tables@[o.begins].list < o.p.lists@.len() && o.starts.requests == list_of(o).runs
}

/// The list that `o` is about.
// verus-lint: allow(no-new-open-spec): one lookup
pub open spec fn list_of(o: BlockListTables) -> RunList {
    o.p.lists@[o.p.tables@[o.begins].list as int]
}

/// The plan's lists, and the starts of the batched requests whose steps they cut.
pub type ListsAndStarts = (RunsWritePlan, StartsAt);

/// The lists and the starts of `o`.
// verus-lint: allow(no-new-open-spec): a pair
pub open spec fn by(o: BlockListTables) -> ListsAndStarts {
    (o.p, o.starts)
}

/// The lists and the starts are written in block `b`, for `batch`.
// verus-lint: allow(bytes, no-new-open-spec): the block's bytes, which a writer fills
pub open spec fn left(b: Seq<u8>, w: ListsAndStarts, batch: Batch) -> bool {
    lists_written(b, w.0, batch) && starts_say(
        starts_words(b, w.1),
        batch.den(),
        w.1.requests as int,
    )
}

/// **`l` is true of every block in which the lists are written**, whatever the batch is.
#[verifier::opaque]
pub open spec fn gives(w: ListsAndStarts, l: IndexedLaw) -> bool {
    forall|b: Seq<u8>, params: Seq<i64>, batch: Batch| #[trigger]
        left(b, w, batch) ==> #[trigger] law_holds(b, params, l)
}

/// The guarded law `l` is true of every block in which the lists are written, whatever the batch
/// is.
#[verifier::opaque]
pub open spec fn gives_guarded(w: ListsAndStarts, l: GuardedLaw) -> bool {
    forall|b: Seq<u8>, params: Seq<i64>, batch: Batch| #[trigger]
        left(b, w, batch) ==> #[trigger] guarded_holds(b, params, l)
}

/// Begin `r` of the list, by the block's bytes.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_begin_word(b: Seq<u8>, o: BlockListTables, batch: Batch, r: int)
    requires
        left(b, by(o), batch) && begins_ok(o),
        0 <= r <= list_of(o).runs,
    ensures
        list_of(o).runs < o.p.tables@[o.begins].n && 0 < list_of(o).block,
        word_of(
            b,
            column_at(
                o.p.tables@[o.begins].at,
                o.p.tables@[o.begins].kind,
                o.p.tables@[o.begins].n as int,
            ),
            r,
        ) == begin(batch, list_of(o).block as int, r),
        begin(batch, list_of(o).block as int, list_of(o).runs as int) <= list_of(o).places,
{
    let v = lemma_table_of(b, o.p, batch, o.begins);
    let t = o.p.tables@[o.begins];
    reveal(table_there);
    reveal(run_table_words_right);
    reveal(step_of);
    vstd::arithmetic::div_mod::lemma_div_by_self(t.step as int);
    assert(v[r] == begin(batch, list_of(o).block as int, r));
    reveal(word_of);
}

/// The steps of run `r` are those between two starts.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_start_words(b: Seq<u8>, o: BlockListTables, batch: Batch, r: int)
    requires
        left(b, by(o), batch),
        0 <= r < o.starts.requests,
    ensures
        word_of(b, column_at(o.starts.at, o.starts.kind, o.starts.requests + 1), r + 1) - word_of(
            b,
            column_at(o.starts.at, o.starts.kind, o.starts.requests + 1),
            r,
        ) == tokens_of_run(batch, r),
{
    lemma_starts_word(b, o.starts, batch);
    if r < batch.requests@.len() {
        lemma_next_tokens(batch, r);
    }
}

/// A list of one.
#[allow(clippy::vec_init_then_push, reason = "the proof follows each push")]
pub(super) fn one<T>(a: T) -> (r: Vec<T>)
    ensures
        r@ == seq![a],
{
    let mut r = Vec::with_capacity(1);
    r.push(a);
    assert(r@ =~= seq![a]);
    r
}

/// A list of two.
#[allow(clippy::vec_init_then_push, reason = "the proof follows each push")]
pub(super) fn two<T>(a: T, b: T) -> (r: Vec<T>)
    ensures
        r@ == seq![a, b],
{
    let mut r = Vec::with_capacity(2);
    r.push(a);
    r.push(b);
    assert(r@ =~= seq![a, b]);
    r
}

/// A list of three.
#[allow(clippy::vec_init_then_push, reason = "the proof follows each push")]
pub(super) fn three<T>(a: T, b: T, c: T) -> (r: Vec<T>)
    ensures
        r@ == seq![a, b, c],
{
    let mut r = Vec::with_capacity(3);
    r.push(a);
    r.push(b);
    r.push(c);
    assert(r@ =~= seq![a, b, c]);
    r
}

/// A list of four.
#[allow(clippy::vec_init_then_push, reason = "the proof follows each push")]
pub(super) fn four<T>(a: T, b: T, c: T, d: T) -> (r: Vec<T>)
    ensures
        r@ == seq![a, b, c, d],
{
    let mut r = Vec::with_capacity(4);
    r.push(a);
    r.push(b);
    r.push(c);
    r.push(d);
    assert(r@ =~= seq![a, b, c, d]);
    r
}

// ---------------------------------------------------------------- Laws without a guard
/// Word `c + d * (the row)` of a table of begins.
fn begin_at(t: &RunTable, c: i64, d: i64) -> (r: WordPlace)
    ensures
        r == (WordPlace { from: t.at, kind: t.kind, room: t.n, at: IndexSum { c, d, by: None } }),
{
    WordPlace { from: t.at, kind: t.kind, room: t.n, at: IndexSum { c, d, by: None } }
}

/// The first begin is 0: at most 0 (`up`), or at least 0.
fn first_law(t: &RunTable, up: bool, Ghost(o): Ghost<BlockListTables>) -> (l: IndexedLaw)
    requires
        begins_ok(o) && o.p.tables@[o.begins] == *t,
    ensures
        gives(by(o), l),
{
    let c = if up {
        -1i64
    } else {
        1
    };
    let l = IndexedLaw {
        count: IndexSum { c: 1, d: 0, by: None },
        line: IndexedWordSum {
            sum: IndexSum { c: 0, d: 0, by: None },
            words: one((c, begin_at(t, 0, 0))),
        },
    };
    proof {
        reveal(gives);
        assert forall|b: Seq<u8>, params: Seq<i64>, batch: Batch| #[trigger]
            left(b, by(o), batch) implies #[trigger] law_holds(b, params, l) by {
            lemma_begin_word(b, o, batch, 0);
            lemma_begin_next(batch, list_of(o).block as int, 0);
            lemma_mul_basics(0);
            lemma_mul_unary_negation(1, 0);
            reveal(law_holds);
            reveal(line_fits);
            reveal_with_fuel(words_value, 2);
        }
    }
    l
}

/// The last block has a place, said of the last begin, word `runs`.
fn last_law(t: &RunTable, l: &RunList, Ghost(o): Ghost<BlockListTables>) -> (r: IndexedLaw)
    requires
        begins_ok(o) && o.p.tables@[o.begins] == *t && list_of(o) == *l,
    ensures
        gives(by(o), r),
{
    let r = IndexedLaw {
        count: IndexSum { c: 1, d: 0, by: None },
        line: IndexedWordSum {
            sum: IndexSum { c: l.places as i64, d: 0, by: None },
            words: one((-1, begin_at(t, l.runs as i64, 0))),
        },
    };
    proof {
        reveal(gives);
        assert forall|b: Seq<u8>, params: Seq<i64>, batch: Batch| #[trigger]
            left(b, by(o), batch) implies #[trigger] law_holds(b, params, r) by {
            lemma_begin_word(b, o, batch, l.runs as int);
            lemma_mul_basics(0);
            lemma_mul_unary_negation(1, 0);
            lemma_mul_basics(begin(batch, l.block as int, l.runs as int));
            lemma_mul_unary_negation(1, begin(batch, l.block as int, l.runs as int));
            reveal(law_holds);
            reveal(line_fits);
            reveal_with_fuel(words_value, 2);
        }
    }
    r
}

/// Start `c + (the row)` of the batched requests whose steps the list cuts.
fn start_at(s: &StartsAt, c: i64) -> (p: WordPlace)
    requires
        s.requests < u32::MAX,
    ensures
        p.from == s.at && p.kind == s.kind && p.room == s.requests + 1,
        p.at == (IndexSum { c, d: 1, by: None }),
{
    WordPlace { from: s.at, kind: s.kind, room: s.requests + 1, at: IndexSum { c, d: 1, by: None } }
}

/// Run `r` has as many blocks as its steps fill, the last one perhaps in part: at least so many
/// (`up`), or at most.
fn size_law(
    t: &RunTable,
    l: &RunList,
    s: &StartsAt,
    up: bool,
    Ghost(o): Ghost<BlockListTables>,
) -> (r: IndexedLaw)
    requires
        begins_ok(o) && o.p.tables@[o.begins] == *t && list_of(o) == *l && o.starts == *s,
        l.block <= 0x4000_0000 && s.requests < u32::MAX,
    ensures
        gives(by(o), r),
{
    let block = l.block as i64;
    // The kernels' contracts state each half as `a <= b`, which is `b - a >= 0`: the larger side
    // comes first.
    let words = if up {
        four(
            (block, begin_at(t, 1, 1)),
            (-block, begin_at(t, 0, 1)),
            (-1i64, start_at(s, 1)),
            (1, start_at(s, 0)),
        )
    } else {
        four(
            (1i64, start_at(s, 1)),
            (-1, start_at(s, 0)),
            (-block, begin_at(t, 1, 1)),
            (block, begin_at(t, 0, 1)),
        )
    };
    let sum = IndexSum {
        c: if up {
            0
        } else {
            block - 1
        },
        d: 0,
        by: None,
    };
    let r = IndexedLaw {
        count: IndexSum { c: l.runs as i64, d: 0, by: None },
        line: IndexedWordSum { sum, words },
    };
    proof {
        reveal(gives);
        assert forall|b: Seq<u8>, params: Seq<i64>, batch: Batch| #[trigger]
            left(b, by(o), batch) implies #[trigger] law_holds(b, params, r) by {
            if l.runs == 0 {
                lemma_begin_word(b, o, batch, 0);
            }
            assert forall|d: int| 0 <= d < l.runs implies #[trigger] line_true(
                b,
                params,
                r.line,
                d,
            ) by {
                lemma_begin_word(b, o, batch, d);
                lemma_begin_word(b, o, batch, d + 1);
                lemma_start_words(b, o, batch, d);
                lemma_mul_basics(d);
                lemma_mul_unary_negation(1, d);
                lemma_mul_basics(word_of(b, column_at(s.at, s.kind, s.requests + 1), d));
                lemma_mul_unary_negation(1, word_of(b, column_at(s.at, s.kind, s.requests + 1), d));
                lemma_mul_basics(word_of(b, column_at(s.at, s.kind, s.requests + 1), d + 1));
                lemma_mul_unary_negation(
                    1,
                    word_of(b, column_at(s.at, s.kind, s.requests + 1), d + 1),
                );
                lemma_begin_next(batch, l.block as int, d);
                reveal(line_fits);
                reveal_with_fuel(words_value, 5);
                let (x, y) = (begin(batch, l.block as int, d + 1), begin(batch, l.block as int, d));
                lemma_mul_unary_negation(l.block as int, x);
                lemma_mul_unary_negation(l.block as int, y);
            }
            reveal(law_holds);
        }
    }
    r
}

/// The last block has a place, said of each run by its first block and its steps.
fn last_by_run_law(t: &RunTable, l: &RunList, s: &StartsAt, Ghost(o): Ghost<BlockListTables>) -> (r:
    IndexedLaw)
    requires
        begins_ok(o) && o.p.tables@[o.begins] == *t && list_of(o) == *l && o.starts == *s,
        l.block <= 0x4000_0000 && s.requests < u32::MAX,
    ensures
        gives(by(o), r),
{
    let block = l.block as i64;
    proof {
        lemma_mul_nonnegative(l.block as int, l.places as int);
        lemma_mul_upper_bound(l.block as int, 0x4000_0000, l.places as int, 0xffff_ffff);
    }
    let line = IndexedWordSum {
        sum: IndexSum { c: block * l.places as i64, d: 0, by: None },
        words: three((-block, begin_at(t, 0, 1)), (-1, start_at(s, 1)), (1, start_at(s, 0))),
    };
    let r = IndexedLaw { count: IndexSum { c: l.runs as i64, d: 0, by: None }, line };
    proof {
        reveal(gives);
        assert forall|b: Seq<u8>, params: Seq<i64>, batch: Batch| #[trigger]
            left(b, by(o), batch) implies #[trigger] law_holds(b, params, r) by {
            assert forall|d: int| 0 <= d < l.runs implies #[trigger] line_true(
                b,
                params,
                r.line,
                d,
            ) by {
                lemma_begin_word(b, o, batch, d);
                lemma_start_words(b, o, batch, d);
                lemma_last_has_place(batch, l.block as int, d, l.runs as int, l.places as int);
                lemma_mul_basics(d);
                lemma_mul_unary_negation(1, d);
                lemma_mul_basics(word_of(b, column_at(s.at, s.kind, s.requests + 1), d));
                lemma_mul_unary_negation(1, word_of(b, column_at(s.at, s.kind, s.requests + 1), d));
                lemma_mul_basics(word_of(b, column_at(s.at, s.kind, s.requests + 1), d + 1));
                lemma_mul_unary_negation(
                    1,
                    word_of(b, column_at(s.at, s.kind, s.requests + 1), d + 1),
                );
                reveal(line_fits);
                reveal_with_fuel(words_value, 4);
                let y = begin(batch, l.block as int, d);
                lemma_mul_unary_negation(l.block as int, y);
            }
            reveal(law_holds);
        }
    }
    r
}

/// A place holds at least the word that the plan gives an empty place, or at least 0 if that word
/// is above 0: the number of a run or of a block is never below 0.
fn floor_law(
    c: &RunTable,
    x: (i64, u32),
    Ghost(o): Ghost<BlockListTables>,
    Ghost(j): Ghost<int>,
) -> (r: Option<IndexedLaw>)
    requires
        begins_ok(o),
        column_ok(o, j, x.0 as int, x.1 as int) && o.p.tables@[j] == *c,
        c.plus matches Some(run) ==> run <= list_of(o).runs,
    ensures
        r matches Some(r) ==> gives(by(o), r),
{
    if c.past == i64::MIN {
        return None;
    }
    let least = if c.past < 0 {
        -c.past
    } else {
        0
    };
    let own = WordPlace {
        from: c.at,
        kind: c.kind,
        room: x.1,
        at: IndexSum { c: 0, d: x.0, by: None },
    };
    let r = IndexedLaw {
        count: IndexSum { c: c.n as i64, d: 0, by: None },
        line: IndexedWordSum { sum: IndexSum { c: least, d: 0, by: None }, words: one((1, own)) },
    };
    proof {
        reveal(gives);
        assert forall|b: Seq<u8>, params: Seq<i64>, batch: Batch| #[trigger]
            left(b, by(o), batch) implies #[trigger] law_holds(b, params, r) by {
            let (l, block) = (list_of(o), list_of(o).block as int);
            lemma_begin_word(b, o, batch, 0);
            assert forall|d: int| 0 <= d < c.n implies #[trigger] line_true(
                b,
                params,
                r.line,
                d,
            ) by {
                let p = lemma_some_run(batch, block, l.runs as int, d);
                lemma_column_word(b, o, batch, (j, x.0 as int, x.1 as int), p, d);
                if let Some(run) = c.plus {
                    lemma_begin_rises(batch, block, 0, run as int);
                }
                lemma_mul_is_commutative(x.0 as int, d);
                lemma_mul_basics(d);
                lemma_mul_unary_negation(1, d);
                lemma_mul_basics(word_of(b, column_at(c.at, c.kind, x.1 as int), d * x.0));
                lemma_mul_unary_negation(
                    1,
                    word_of(b, column_at(c.at, c.kind, x.1 as int), d * x.0),
                );
                reveal(line_fits);
                reveal_with_fuel(words_value, 2);
            }
            reveal(law_holds);
        }
    }
    Some(r)
}

// ---------------------------------------------------------------- Laws with guards
/// The index `c + x * (first coordinate) + y * (second coordinate)`.
pub(super) fn flat(c: i64, x: i64, y: i64) -> (r: Flat)
    ensures
        r == (Flat { c, x, y, by: None }),
{
    Flat { c, x, y, by: None }
}

/// A word of a table of begins, by the point's coordinates.
fn begin_spot(t: &RunTable, at: Flat) -> (r: Spot)
    ensures
        r == (Spot { from: t.at, kind: t.kind, room: t.n, at }),
{
    Spot { from: t.at, kind: t.kind, room: t.n, at }
}

/// Table `j` has one place for each block of this list, `gap` words from place to place, and its
/// words end within `room`.
// verus-lint: allow(no-new-open-spec): what verified startup looks at of such a table
pub open spec fn column_ok(o: BlockListTables, j: int, gap: int, room: int) -> bool {
    &&& 0 <= j < o.p.tables@.len() && !(o.p.tables@[j].word is Begins) && o.p.tables@[j].list
        == o.p.tables@[o.begins].list
    &&& gap > 0 && o.p.tables@[j].step == gap * word_width(o.p.tables@[j].kind.den()) && (
    o.p.tables@[j].n - 1) * gap < room
}

/// Place `k` of such a table, by the block's bytes: what it says of a block of run `r`, or the word
/// of an empty place.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_column_word(
    b: Seq<u8>,
    o: BlockListTables,
    batch: Batch,
    x: (int, int, int),
    r: int,
    k: int,
)
    requires
        left(b, by(o), batch) && begins_ok(o) && column_ok(o, x.0, x.1, x.2),
        0 <= k < o.p.tables@[x.0].n,
    ensures
        0 <= k * x.1 < x.2,
        ({
            let (t, l) = (o.p.tables@[x.0], list_of(o));
            let (w, block) = (word_of(b, column_at(t.at, t.kind, x.2), k * x.1), l.block as int);
            &&& 0 <= r < l.runs && position_in_run(batch, block, r, k) ==> w == if t.word is Run {
                r
            } else {
                k - begin(batch, block, r)
            }
            &&& begin(batch, block, l.runs as int) <= k ==> w == past_word(t, block, batch)
        }),
{
    let v = lemma_table_of(b, o.p, batch, x.0);
    let (t, gap) = (o.p.tables@[x.0], x.1);
    let w = word_width(t.kind.den()) as int;
    reveal(table_there);
    reveal(run_table_words_right);
    vstd::arithmetic::div_mod::lemma_div_multiples_vanish(gap, w);
    lemma_mul_is_commutative(w, gap);
    lemma_mul_nonnegative(k, gap);
    lemma_mul_inequality(k, t.n - 1, gap);
    vstd::arithmetic::mul::lemma_mul_is_associative(k, gap, w);
    reveal(word_of);
    reveal(step_of);
    assert(word_of(b, column_at(t.at, t.kind, x.2), k * gap) == v[k]);
}

/// How a table with a place for each block is read: `gap` words from place to place, `room` words
/// in all.
#[allow(clippy::manual_is_multiple_of, reason = "Verus has no specification for is_multiple_of")]
fn column_of(t: &RunTable) -> (r: Option<(i64, u32)>)
    ensures
        r matches Some(x) ==> 0 < x.0 && t.step == x.0 * word_width(t.kind.den()) && (t.n - 1) * x.0
            < x.1,
{
    let width = kind_width(&t.kind) as usize;
    if width == 0 || t.step % width != 0 || t.step == 0 || t.n == 0 {
        return None;
    }
    let gap = (t.step / width) as u64;
    if gap > 0x1000_0000 {
        return None;
    }
    let room = (t.n as u64 - 1).checked_mul(gap)?;
    if room >= u32::MAX as u64 {
        return None;
    }
    proof {
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(t.step as int, width as int);
        lemma_mul_is_commutative(gap as int, width as int);
        if gap == 0 {
            lemma_mul_basics(width as int);
        }
    }
    Some((gap as i64, room as u32 + 1))
}

/// Place `k` of run `r` holds `r`, or `k - begins[r]`: at most (`up`), or at least.
fn place_law(
    t: &RunTable,
    l: &RunList,
    c: &RunTable,
    x: (i64, u32),
    up: bool,
    Ghost(o): Ghost<BlockListTables>,
    Ghost(j): Ghost<int>,
) -> (r: GuardedLaw)
    requires
        begins_ok(o) && o.p.tables@[o.begins] == *t && list_of(o) == *l,
        column_ok(o, j, x.0 as int, x.1 as int) && o.p.tables@[j] == *c,
    ensures
        gives_guarded(by(o), r),
{
    let sign = if up {
        1i64
    } else {
        -1
    };
    let after = WordSum { sum: flat(0, 0, 1), words: one((-1, begin_spot(t, flat(0, 1, 0)))) };
    let before = WordSum { sum: flat(-1, 0, -1), words: one((1, begin_spot(t, flat(1, 1, 0)))) };
    let own = Spot { from: c.at, kind: c.kind, room: x.1, at: flat(0, 0, x.0) };
    let line = match c.word {
        ListWord::Run => WordSum { sum: flat(0, sign, 0), words: one((-sign, own)) },
        _ => WordSum {
            sum: flat(0, 0, sign),
            words: two((-sign, own), (-sign, begin_spot(t, flat(0, 1, 0)))),
        },
    };
    let r = GuardedLaw {
        n: flat(l.runs as i64, 0, 0),
        m: Some(flat(c.n as i64, 0, 0)),
        guards: two(after, before),
        line,
    };
    proof {
        reveal(gives_guarded);
        assert forall|b: Seq<u8>, params: Seq<i64>, batch: Batch| #[trigger]
            left(b, by(o), batch) implies #[trigger] guarded_holds(b, params, r) by {
            assert forall|p: int, k: int| #[trigger] in_law(params, r, p, k) implies place_point(
                b,
                params,
                r,
                p,
                k,
            ) by {
                reveal(place_point);
                lemma_mul_basics(0);
                lemma_mul_unary_negation(1, 0);
                lemma_place_guards(b, params, o, batch, r, p, k);
                lemma_place_line((b, params), o, batch, r, (j, x.0, x.1), sign, (p, k));
            }
            lemma_points(b, params, r);
        }
    }
    r
}

/// The value of a sum of one word, if the word lies in its table.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_reach_one(b: Seq<u8>, params: Seq<i64>, l: WordSum, x: int, y: int)
    requires
        l.words@.len() == 1 && l.sum.by is None,
        spot_fits(params, l.words@[0].1, x, y),
    ensures
        reach_fits(params, l, x, y),
        reach_value(b, params, l, x, y) == l.sum.c + l.sum.x * x + l.sum.y * y + l.words@[0].0
            * spot_word(b, params, l.words@[0].1, x, y),
{
    reveal(reach_fits);
    reveal_with_fuel(spots_value, 2);
}

/// The value of a sum of two words, if both lie in their tables.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_reach_two(b: Seq<u8>, params: Seq<i64>, l: WordSum, x: int, y: int)
    requires
        l.words@.len() == 2 && l.sum.by is None,
        spot_fits(params, l.words@[0].1, x, y) && spot_fits(params, l.words@[1].1, x, y),
    ensures
        reach_fits(params, l, x, y),
        reach_value(b, params, l, x, y) == l.sum.c + l.sum.x * x + l.sum.y * y + l.words@[0].0
            * spot_word(b, params, l.words@[0].1, x, y) + l.words@[1].0 * spot_word(
            b,
            params,
            l.words@[1].1,
            x,
            y,
        ),
{
    reveal(reach_fits);
    reveal_with_fuel(spots_value, 3);
}

/// The word of a table of begins that a point names: begin `r`.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_begin_spot(
    b: Seq<u8>,
    params: Seq<i64>,
    o: BlockListTables,
    batch: Batch,
    at: Flat,
    x: int,
    y: int,
)
    requires
        left(b, by(o), batch) && begins_ok(o),
        at.by is None && at.y == 0 && (at.x == 0 || at.x == 1),
        0 <= at.c + (if at.x == 0 {
            0
        } else {
            x
        }) <= list_of(o).runs,
    ensures
        ({
            let t = o.p.tables@[o.begins];
            let (p, r) = (
                Spot { from: t.at, kind: t.kind, room: t.n, at },
                at.c + (if at.x == 0 {
                    0
                } else {
                    x
                }),
            );
            spot_fits(params, p, x, y) && spot_word(b, params, p, x, y) == begin(
                batch,
                list_of(o).block as int,
                r,
            )
        }),
{
    lemma_mul_basics(x);
    lemma_mul_unary_negation(1, x);
    lemma_mul_basics(y);
    lemma_mul_unary_negation(1, y);
    lemma_begin_word(
        b,
        o,
        batch,
        at.c + (if at.x == 0 {
            0
        } else {
            x
        }),
    );
}

/// The word that a point names in a table with a place for each block: place `k`.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_column_spot(
    bp: (Seq<u8>, Seq<i64>),
    o: BlockListTables,
    batch: Batch,
    x: (int, i64, u32),
    at: Flat,
    q: (int, int),
    k: int,
)
    requires
        left(bp.0, by(o), batch) && begins_ok(o) && column_ok(o, x.0, x.1 as int, x.2 as int),
        at == (Flat { c: 0, x: 0, y: x.1, by: None }) && k == q.1 || at == (Flat {
            c: 0,
            x: x.1,
            y: 0,
            by: None,
        }) && k == q.0,
        0 <= k < o.p.tables@[x.0].n,
    ensures
        ({
            let t = o.p.tables@[x.0];
            let p = Spot { from: t.at, kind: t.kind, room: x.2, at };
            spot_fits(bp.1, p, q.0, q.1) && spot_word(bp.0, bp.1, p, q.0, q.1) == word_of(
                bp.0,
                column_at(t.at, t.kind, x.2 as int),
                k * x.1,
            )
        }),
{
    let (b, params) = bp;
    lemma_mul_basics(q.0);
    lemma_mul_unary_negation(1, q.0);
    lemma_mul_basics(q.1);
    lemma_mul_unary_negation(1, q.1);
    lemma_column_word(b, o, batch, (x.0, x.1 as int, x.2 as int), 0, k);
    lemma_mul_is_commutative(x.1 as int, k);
}

/// The two guards of a place: where they hold, place `k` is a block of run `r`.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_place_guards(
    b: Seq<u8>,
    params: Seq<i64>,
    o: BlockListTables,
    batch: Batch,
    l: GuardedLaw,
    r: int,
    k: int,
)
    requires
        left(b, by(o), batch) && begins_ok(o) && 0 <= r < list_of(o).runs,
        ({
            let t = o.p.tables@[o.begins];
            &&& l.guards@.len() == 2
            &&& l.guards@[0].sum == (Flat { c: 0, x: 0, y: 1, by: None }) && l.guards@[0].words@
                == seq![
                (
                    -1i64,
                    Spot {
                        from: t.at,
                        kind: t.kind,
                        room: t.n,
                        at: Flat { c: 0, x: 1, y: 0, by: None },
                    },
                ),
            ]
            &&& l.guards@[1].sum == (Flat { c: -1i64, x: 0, y: -1i64, by: None })
                && l.guards@[1].words@ == seq![
                (
                    1i64,
                    Spot {
                        from: t.at,
                        kind: t.kind,
                        room: t.n,
                        at: Flat { c: 1, x: 1, y: 0, by: None },
                    },
                ),
            ]
        }),
    ensures
        forall|i: int|
            0 <= i < l.guards@.len() ==> reach_fits(params, #[trigger] l.guards@[i], r, k),
        guards_true(b, params, l, r, k) ==> position_in_run(batch, list_of(o).block as int, r, k),
{
    let block = list_of(o).block as int;
    lemma_begin_spot(b, params, o, batch, Flat { c: 0, x: 1, y: 0, by: None }, r, k);
    lemma_begin_spot(b, params, o, batch, Flat { c: 1, x: 1, y: 0, by: None }, r, k);
    lemma_reach_one(b, params, l.guards@[0], r, k);
    lemma_reach_one(b, params, l.guards@[1], r, k);
    lemma_mul_basics(r);
    lemma_mul_unary_negation(1, r);
    lemma_mul_basics(k);
    lemma_mul_unary_negation(1, k);
    lemma_mul_basics(begin(batch, block, r));
    lemma_mul_unary_negation(1, begin(batch, block, r));
    lemma_mul_basics(begin(batch, block, r + 1));
    lemma_mul_unary_negation(1, begin(batch, block, r + 1));
    if guards_true(b, params, l, r, k) {
        reveal(guards_true);
        assert(reach_value(b, params, l.guards@[0], r, k) >= 0 && reach_value(
            b,
            params,
            l.guards@[1],
            r,
            k,
        ) >= 0);
    }
}

/// What a place holds that is a block of run `r`: the run, or the block's number in the run. `sign`
/// is 1 for "at most", -1 for "at least".
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_place_line(
    bp: (Seq<u8>, Seq<i64>),
    o: BlockListTables,
    batch: Batch,
    l: GuardedLaw,
    x: (int, i64, u32),
    sign: i64,
    q: (int, int),
)
    requires
        left(bp.0, by(o), batch) && begins_ok(o) && column_ok(o, x.0, x.1 as int, x.2 as int),
        0 <= q.0 < list_of(o).runs && 0 <= q.1 < o.p.tables@[x.0].n && (sign == 1 || sign == -1),
        ({
            let (t, c) = (o.p.tables@[o.begins], o.p.tables@[x.0]);
            let own = (
                -sign,
                Spot {
                    from: c.at,
                    kind: c.kind,
                    room: x.2,
                    at: Flat { c: 0, x: 0, y: x.1, by: None },
                },
            );
            let run = (
                -sign,
                Spot {
                    from: t.at,
                    kind: t.kind,
                    room: t.n,
                    at: Flat { c: 0, x: 1, y: 0, by: None },
                },
            );
            if c.word is Run {
                l.line.sum.by is None && l.line.sum.c == 0 && l.line.sum.x == sign && l.line.sum.y
                    == 0 && l.line.words@.len() == 1 && l.line.words@[0].0 == own.0
                    && l.line.words@[0].1 == own.1
            } else {
                l.line.sum.by is None && l.line.sum.c == 0 && l.line.sum.x == 0 && l.line.sum.y
                    == sign && l.line.words@.len() == 2 && l.line.words@[0].0 == own.0
                    && l.line.words@[0].1 == own.1 && l.line.words@[1].0 == run.0
                    && l.line.words@[1].1 == run.1
            }
        }),
    ensures
        reach_fits(bp.1, l.line, q.0, q.1),
        position_in_run(batch, list_of(o).block as int, q.0, q.1) ==> reach_value(
            bp.0,
            bp.1,
            l.line,
            q.0,
            q.1,
        ) == 0,
{
    let (b, params) = bp;
    let (r, k, c) = (q.0, q.1, o.p.tables@[x.0]);
    lemma_column_spot((b, params), o, batch, x, Flat { c: 0, x: 0, y: x.1, by: None }, q, k);
    lemma_column_word(b, o, batch, (x.0, x.1 as int, x.2 as int), r, k);
    lemma_begin_spot(b, params, o, batch, Flat { c: 0, x: 1, y: 0, by: None }, r, k);
    if c.word is Run {
        lemma_reach_one(b, params, l.line, r, k);
    } else {
        lemma_reach_two(b, params, l.line, r, k);
    }
    lemma_mul_basics(r);
    lemma_mul_unary_negation(1, r);
    lemma_mul_basics(k);
    lemma_mul_unary_negation(1, k);
    lemma_mul_basics(word_of(b, column_at(c.at, c.kind, x.2 as int), k * x.1));
    lemma_mul_unary_negation(1, word_of(b, column_at(c.at, c.kind, x.2 as int), k * x.1));
    lemma_mul_basics(begin(batch, list_of(o).block as int, r));
    lemma_mul_unary_negation(1, begin(batch, list_of(o).block as int, r));
}

/// After the last block a place holds at most what the plan says of an empty place.
fn past_law(
    t: &RunTable,
    l: &RunList,
    c: &RunTable,
    x: (i64, u32),
    Ghost(o): Ghost<BlockListTables>,
    Ghost(j): Ghost<int>,
) -> (r: Option<GuardedLaw>)
    requires
        begins_ok(o) && o.p.tables@[o.begins] == *t && list_of(o) == *l,
        column_ok(o, j, x.0 as int, x.1 as int) && o.p.tables@[j] == *c,
    ensures
        r matches Some(r) ==> gives_guarded(by(o), r),
{
    let after = WordSum {
        sum: flat(0, 1, 0),
        words: one((-1, begin_spot(t, flat(l.runs as i64, 0, 0)))),
    };
    let own = Spot { from: c.at, kind: c.kind, room: x.1, at: flat(0, x.0, 0) };
    let words = match c.plus {
        Some(run) => {
            if run > l.runs {
                return None;
            }
            two((-1, own), (1, begin_spot(t, flat(run as i64, 0, 0))))
        },
        None => one((-1, own)),
    };
    let r = GuardedLaw {
        n: flat(c.n as i64, 0, 0),
        m: None,
        guards: one(after),
        line: WordSum { sum: flat(c.past, 0, 0), words },
    };
    proof {
        reveal(gives_guarded);
        assert forall|b: Seq<u8>, params: Seq<i64>, batch: Batch| #[trigger]
            left(b, by(o), batch) implies #[trigger] guarded_holds(b, params, r) by {
            assert forall|k: int, y: int| #[trigger] in_law(params, r, k, y) implies place_point(
                b,
                params,
                r,
                k,
                y,
            ) by {
                reveal(place_point);
                lemma_mul_basics(0);
                lemma_mul_unary_negation(1, 0);
                lemma_begin_spot(
                    b,
                    params,
                    o,
                    batch,
                    Flat { c: l.runs as i64, x: 0, y: 0, by: None },
                    k,
                    y,
                );
                lemma_reach_one(b, params, r.guards@[0], k, y);
                lemma_column_spot((b, params), o, batch, (j, x.0, x.1), own.at, (k, y), k);
                lemma_column_word(b, o, batch, (j, x.0 as int, x.1 as int), 0, k);
                if let Some(run) = c.plus {
                    lemma_begin_spot(
                        b,
                        params,
                        o,
                        batch,
                        Flat { c: run as i64, x: 0, y: 0, by: None },
                        k,
                        y,
                    );
                    lemma_reach_two(b, params, r.line, k, y);
                    lemma_mul_basics(begin(batch, l.block as int, run as int));
                    lemma_mul_unary_negation(1, begin(batch, l.block as int, run as int));
                } else {
                    lemma_reach_one(b, params, r.line, k, y);
                }
                lemma_mul_basics(k);
                lemma_mul_unary_negation(1, k);
                lemma_mul_basics(y);
                lemma_mul_unary_negation(1, y);
                lemma_mul_basics(word_of(b, column_at(c.at, c.kind, x.1 as int), k * x.0));
                lemma_mul_unary_negation(
                    1,
                    word_of(b, column_at(c.at, c.kind, x.1 as int), k * x.0),
                );
                lemma_mul_basics(begin(batch, l.block as int, l.runs as int));
                lemma_mul_unary_negation(1, begin(batch, l.block as int, l.runs as int));
                reveal(guards_true);
            }
            lemma_points(b, params, r);
        }
    }
    Some(r)
}

// ---------------------------------------------------------------- All laws of a plan
/// The laws of a plan's lists.
pub struct ListLaws {
    /// The laws without a guard.
    pub plain: Vec<IndexedLaw>,
    /// The laws with one or two guards.
    pub guarded: Vec<GuardedLaw>,
}

/// **Each law of `r` is true of every block in which the lists `w` are written.**
#[verifier::opaque]
pub open spec fn laws_of(w: ListsAndStarts, r: ListLaws) -> bool {
    &&& forall|i: int| 0 <= i < r.plain@.len() ==> gives(w, #[trigger] r.plain@[i])
    &&& forall|i: int| 0 <= i < r.guarded@.len() ==> gives_guarded(w, #[trigger] r.guarded@[i])
}

/// Adds the laws of table `j` of the plan, which has a place for each block. A table has none if it
/// is empty or too large, or if its places are no whole number of words apart.
fn add_column(
    r: &mut ListLaws,
    p: &RunsWritePlan,
    t: &RunTable,
    l: &RunList,
    j: usize,
    Ghost(o): Ghost<BlockListTables>,
)
    requires
        o.p == *p && begins_ok(o) && o.p.tables@[o.begins] == *t && list_of(o) == *l,
        j < p.tables@.len() && !(p.tables@[j as int].word is Begins) && p.tables@[j as int].list
            == t.list,
        laws_of(by(o), *old(r)),
    ensures
        laws_of(by(o), *final(r)),
{
    let c = &p.tables[j];
    let Some(x) = column_of(c) else { return };
    let (up, down) = (
        place_law(t, l, c, x, true, Ghost(o), Ghost(j as int)),
        place_law(t, l, c, x, false, Ghost(o), Ghost(j as int)),
    );
    let past = past_law(t, l, c, x, Ghost(o), Ghost(j as int));
    let fits = match c.plus {
        Some(run) => run <= l.runs,
        None => true,
    };
    let floor = if fits {
        floor_law(c, x, Ghost(o), Ghost(j as int))
    } else {
        None
    };
    proof {
        reveal(laws_of);
    }
    r.guarded.push(up);
    r.guarded.push(down);
    if let Some(past) = past {
        r.guarded.push(past);
    }
    if let Some(floor) = floor {
        r.plain.push(floor);
    }
}

/// Adds the laws of table `i` of the plan, if it is a table of begins, and those of the other
/// tables of its list.
fn add_list(r: &mut ListLaws, p: &RunsWritePlan, s: &StartsAt, i: usize)
    requires
        i < p.tables@.len(),
        laws_of((*p, *s), *old(r)),
    ensures
        laws_of((*p, *s), *final(r)),
{
    let t = &p.tables[i];
    if !matches!(t.word, ListWord::Begins) || t.list >= p.lists.len() || t.step != width_of(
        t.kind,
    ) {
        return;
    }
    let l = &p.lists[t.list];
    if l.runs != s.requests || s.requests == u32::MAX || l.block > 0x4000_0000 {
        return;
    }
    let ghost o = BlockListTables { p: *p, begins: i as int, starts: *s };
    let (zero, none) = (first_law(t, true, Ghost(o)), first_law(t, false, Ghost(o)));
    let last = last_law(t, l, Ghost(o));
    let by_run = last_by_run_law(t, l, s, Ghost(o));
    let (enough, few) = (size_law(t, l, s, true, Ghost(o)), size_law(t, l, s, false, Ghost(o)));
    proof {
        reveal(laws_of);
    }
    r.plain.push(zero);
    r.plain.push(none);
    r.plain.push(last);
    r.plain.push(by_run);
    r.plain.push(enough);
    r.plain.push(few);
    let mut j: usize = 0;
    while j < p.tables.len()
        invariant
            o == (BlockListTables { p: *p, begins: i as int, starts: *s }),
            begins_ok(o) && o.p.tables@[o.begins] == *t && list_of(o) == *l,
            laws_of((*p, *s), *r),
        decreases p.tables@.len() - j,
    {
        if p.tables[j].list == t.list && !matches!(p.tables[j].word, ListWord::Begins) {
            add_column(r, p, t, l, j, Ghost(o));
        }
        j += 1;
    }
}

/// **The laws of every list of `p`** that cuts the batched requests with the starts `s`, once for a
/// plan. A list without the form that the kernels' lists have gets no laws, so its facts are not
/// found among them and the plan is refused.
pub fn list_laws(p: &RunsWritePlan, s: &StartsAt) -> (r: ListLaws)
    ensures
        laws_of((*p, *s), r),
{
    let mut r = ListLaws { plain: Vec::new(), guarded: Vec::new() };
    proof {
        reveal(laws_of);
    }
    let mut i: usize = 0;
    while i < p.tables.len()
        invariant
            laws_of((*p, *s), r),
        decreases p.tables@.len() - i,
    {
        add_list(&mut r, p, s, i);
        i += 1;
    }
    r
}

} // verus!
#[cfg(test)]
mod tests;
