//! **A port with an index word is about real views** ([`crate::proofs::picked`]): the view of rows
//! that words name, with its two conditions on the word, reads the run that the words choose. The
//! array and the table begin anywhere in their buffers, the table at a whole number of words.
#[cfg(verus_keep_ghost)]
use super::*;
#[cfg(verus_keep_ghost)]
use crate::meaning::num::width;
#[cfg(verus_keep_ghost)]
use crate::proofs::{picked::*, ports::*, words::word_in};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View; // explicit: vstd's prelude also exports a `View` trait
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::lemma_fundamental_div_mod,
    mul::{
        lemma_mul_is_associative, lemma_mul_is_commutative, lemma_mul_is_distributive_add_other_way,
    },
};
use vstd::prelude::*;

verus! {

/// The table begins at a word of its buffer.
pub(super) open spec fn begins_at_a_word(at: PickedRun) -> bool {
    at.table.start % word_width(at.kind) as int == 0
}

/// The word of an item: number `column` of its row of the table, counted from the buffer's first.
pub(super) open spec fn item_word(at: PickedRun) -> Word {
    Word {
        buffer: at.table.buffer,
        index: Linear {
            constant: at.table.start / word_width(at.kind) as int + at.column,
            terms: seq![(at.words, Var::Dim(DimId(0)))],
            stride_terms: Seq::empty(),
        },
        kind: at.kind,
    }
}

/// `n` and `k` times the word.
pub(super) open spec fn with_word(n: Linear, k: int, at: PickedRun) -> Affine {
    Affine { linear: n, words: seq![(k, item_word(at))] }
}

/// The offset of such a view, for numbers of `w` bytes.
pub(super) open spec fn picked_offset(at: PickedRun, w: int) -> Affine {
    with_word(
        Linear {
            constant: at.array.start + at.first * w,
            terms: seq![(w, Var::Dim(DimId(2)))],
            stride_terms: Seq::empty(),
        },
        at.width * w,
        at,
    )
}

/// The view, for `items` items and an array of `entries` rows: its conditions are that the word is
/// not negative, and below the rows.
pub(super) open spec fn picked_view(
    at: PickedRun,
    rd: ByteReading,
    items: int,
    entries: int,
) -> View {
    let cell = Cell {
        buffer: at.array.buffer,
        offset: picked_offset(at, width(at.array.element) as int),
        dtype: DType { width: width(at.array.element) },
    };
    View {
        rank: 3,
        bounds: seq![just(items), just(1), just(at.count as int)],
        guards: seq![with_word(just(0), 1, at), with_word(just(entries - 1), -1, at)],
        cells: seq![cell],
        write_units: seq![cell],
        codec: (rd.codec)(at.array.element),
        lane: just(0),
    }
}

/// The word that the view reads for item `i` is the table's.
proof fn lemma_item_word(m: Mem, args: Args, at: PickedRun, i: int, e: int)
    requires
        word_in(at.table.element) == Some(at.kind) && begins_at_a_word(at),
    ensures
        word_value(m, args, point_of(i, e), item_word(at)) is Some ==> word_value(
            m,
            args,
            point_of(i, e),
            item_word(at),
        ) == word_of(at, m, args, i),
{
    let (pt, w) = (point_of(i, e), item_word(at));
    reveal(word_of);
    reveal_with_fuel(sum_terms, 2);
    reveal_with_fuel(sum_strides, 1);
    let (b, skip) = (word_width(at.kind) as int, at.table.start / word_width(at.kind) as int);
    assert(eval_linear(args, pt, w.index) == Some(skip + at.column + at.words * i));
    lemma_mul_is_commutative(at.words, i);
    lemma_fundamental_div_mod(at.table.start, b);
    let own = i * at.words + at.column;
    lemma_mul_is_distributive_add_other_way(b, skip, own);
    lemma_mul_is_commutative(b, own);
    assert(addr_plus(args.base[at.table.buffer], b * (skip + own)) == addr_plus(
        at.table.begins(args),
        own * b,
    ));
}

/// A term with the word has a value where the word has one.
pub(super) proof fn lemma_with_word(m: Mem, args: Args, pt: Point, n: Linear, k: int, at: PickedRun)
    ensures
        eval_affine(m, args, pt, with_word(n, k, at)) == match (
            eval_linear(args, pt, n),
            word_value(m, args, pt, item_word(at)),
        ) {
            (Some(x), Some(y)) => Some(x + k * y),
            _ => None,
        },
{
    reveal_with_fuel(sum_words, 2);
}

/// Where the conditions hold, the word is a row of the array.
pub(super) proof fn lemma_word_inside(
    m: Mem,
    args: Args,
    at: PickedRun,
    entries: int,
    i: int,
    e: int,
)
    requires
        word_in(at.table.element) == Some(at.kind) && begins_at_a_word(at),
        eval_affine(m, args, point_of(i, e), with_word(just(0), 1, at)) matches Some(x) && x >= 0,
        eval_affine(m, args, point_of(i, e), with_word(just(entries - 1), -1, at)) matches Some(y)
            && y >= 0,
    ensures
        word_of(at, m, args, i) matches Some(n) && 0 <= n < entries && word_value(
            m,
            args,
            point_of(i, e),
            item_word(at),
        ) == Some(n),
{
    let pt = point_of(i, e);
    lemma_just(m, args, pt, 0);
    lemma_just(m, args, pt, entries - 1);
    lemma_with_word(m, args, pt, just(0), 1, at);
    lemma_with_word(m, args, pt, just(entries - 1), -1, at);
    lemma_item_word(m, args, at, i, e);
}

/// The byte of number `e` of row `n`, as the offset adds it up.
proof fn lemma_picked_sum(at: PickedRun, w: int, n: int, i: int, e: int)
    ensures
        at.first * w + w * e + (at.width * w) * n == number_at(run_at(at, n), i, e) * w,
{
    lemma_mul_is_distributive_add_other_way(w, n * at.width + at.first, e);
    lemma_mul_is_distributive_add_other_way(w, n * at.width, at.first);
    lemma_mul_is_commutative(w, e);
    lemma_mul_is_commutative(at.width * w, n);
    lemma_mul_is_associative(n, at.width, w);
}

/// Where the word is `n`, the offset is that of the number in row `n`.
pub(super) proof fn lemma_picked_offset(
    m: Mem,
    args: Args,
    at: PickedRun,
    w: int,
    n: int,
    i: int,
    e: int,
)
    requires
        word_value(m, args, point_of(i, e), item_word(at)) == Some(n),
    ensures
        eval_affine(m, args, point_of(i, e), picked_offset(at, w)) == Some(
            at.array.start + number_at(run_at(at, n), i, e) * w,
        ),
{
    let pt = point_of(i, e);
    let own = picked_offset(at, w).linear;
    lemma_with_word(m, args, pt, own, at.width * w, at);
    assert(eval_linear(args, pt, own) == Some(at.array.start + at.first * w + w * e)) by {
        reveal_with_fuel(sum_terms, 2);
        reveal_with_fuel(sum_strides, 1);
    }
    lemma_picked_sum(at, w, n, i, e);
}

/// **The view of rows that words name reads the run that they choose.**
proof fn a_view_with_an_index_word_reads_its_row(
    at: PickedRun,
    rd: ByteReading,
    items: int,
    entries: int,
)
    requires
        word_in(at.table.element) == Some(at.kind) && begins_at_a_word(at),
    ensures
        stands_picked(
            port(picked_view(at, rd, items, entries), just_term(1)),
            rd,
            at,
            just(entries),
        ),
{
    let p = port(picked_view(at, rd, items, entries), just_term(1));
    let v = p.view;
    assert forall|m: Mem, args: Args, i: int| #[trigger] member_count(m, args, p, i) == 1 by {
        lemma_no_pin();
        lemma_just(m, args, seq![i], 1);
    }
    let nothing = Mem { bytes: IMap::empty() };
    assert forall|args: Args, pt: Point| #[trigger]
        eval_linear(args, pt, v.bounds[2]) == Some(at.count as int) by {
        lemma_just(nothing, args, pt, at.count as int);
    }
    assert forall|args: Args, pt: Point| #[trigger] eval_linear(args, pt, v.lane) == Some(0int) by {
        lemma_just(nothing, args, pt, 0);
    }
    assert forall|m: Mem, args: Args, i: int, e: int|
        0 <= e < at.count && in_items(v, args, point_of(i, e)) && #[trigger] guards_hold(
            m,
            args,
            point_of(i, e),
            v.guards,
        ) implies (word_of(at, m, args, i) matches Some(n) && 0 <= n && (eval_linear(
        args,
        point_of(i, e),
        just(entries),
    ) matches Some(b) && n < b) && eval_affine(m, args, point_of(i, e), v.cells[0].offset) == Some(
        at.array.start + number_at(run_at(at, n), i, e) * width(at.array.element),
    )) by {
        let pt = point_of(i, e);
        assert(v.guards[0] == with_word(just(0), 1, at) && v.guards[1] == with_word(
            just(entries - 1),
            -1,
            at,
        ));
        assert(eval_affine(m, args, pt, v.guards[0]) is Some && eval_affine(
            m,
            args,
            pt,
            v.guards[1],
        ) is Some);
        lemma_word_inside(m, args, at, entries, i, e);
        lemma_just(m, args, pt, entries);
        let n = word_of(at, m, args, i)->0;
        lemma_picked_offset(m, args, at, width(at.array.element) as int, n, i, e);
    }
    reveal(stands_picked);
}

} // verus!
