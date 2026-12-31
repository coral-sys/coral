//! What one look at the block changes of the numbers that stand for its rows and of the words that
//! the device has: a lemma for each place that is written.
#[cfg(verus_keep_ghost)]
use coral_collections::lent::LentLists;
#[cfg(verus_keep_ghost)]
use coral_collections::row_major::{lemma_cell_unique, lemma_row_inside};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{decode_word, le_u32};
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::WordKindData;
#[cfg(verus_keep_ghost)]
use super::{
    BlockTable, changes_had, changes_in, changes_ok, has_row, list_numbers_set_below, list_stands,
    mark_after, other_table_rows_unchanged, page_at, pages_in_table_below, pages_lone, pages_there,
    patched, place_had, place_in, renumbered, rows_within, run_sends_rows, slots_fit, stood_after,
    words_below,
};
#[cfg(verus_keep_ghost)]
use super::super::device_table::{TableRun, TableUpdate, holds_words, in_run, in_runs, update_of};
#[cfg(verus_keep_ghost)]
use super::super::record_cells::{
    BatchPages, ListAt, ListVoucher, MovedList, joined, lemma_list_recorded_joined, list_recorded,
    lists_vouched, one_issuer, same_voucher,
};
#[cfg(verus_keep_ghost)]
use super::super::table_runs::{RUNS_MOST, all_sent, row_sent, rows_in_order, runs_apart, slot_rows};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{
    lemma_mul_basics, lemma_mul_inequality, lemma_mul_is_commutative,
    lemma_mul_is_distributive_add, lemma_mul_nonnegative,
};
#[cfg(verus_keep_ghost)]
use vstd::resource::Loc;
use vstd::prelude::*;

verus! {

/// Setting one number more.
pub(super) proof fn lemma_one_number(marks: Seq<ListAt>, moved: Seq<MovedList>, x: MovedList)
    ensures
        renumbered(marks, moved.push(x)) == renumbered(marks, moved).update(x.0 as int, x.1),
        renumbered(marks, moved).len() == marks.len(),
    decreases moved.len(),
{
    reveal_with_fuel(renumbered, 2);
    assert(moved.push(x).drop_last() =~= moved);
    if moved.len() > 0 {
        lemma_one_number(marks, moved.drop_last(), moved.last());
    }
}

/// One row more: the number and length of row `s` are noted if the step has it and another list
/// stands there afterwards, or one that is longer or shorter.
pub(super) proof fn lemma_renumbered(
    marks: Seq<ListAt>,
    was: Seq<MovedList>,
    now: Seq<MovedList>,
    pages: BatchPages,
    s: int,
)
    requires
        rows_within(was, marks.len() as int) && renumbered(marks, was) == list_numbers_set_below(
            marks,
            pages,
            s,
        ) && 0 <= s < marks.len() && s <= usize::MAX,
        now == if marks[s] != mark_after(marks, pages, s) {
            was.push((s as usize, mark_after(marks, pages, s)))
        } else {
            was
        },
    ensures
        rows_within(now, marks.len() as int) && renumbered(marks, now) == list_numbers_set_below(
            marks,
            pages,
            s + 1,
        ),
{
    reveal(rows_within);
    lemma_one_number(marks, was, (s as usize, mark_after(marks, pages, s)));
    assert(renumbered(marks, now) =~= list_numbers_set_below(marks, pages, s + 1));
}

/// A row has at most as many pages as the table has entries for it.
pub(super) proof fn lemma_row_len(words: Seq<u32>, width: int, pages: LentLists<u32>, s: int)
    requires
        pages_there(words, width, pages) && 0 <= s < pages@.len() && 0 < width <= usize::MAX,
    ensures
        pages@[s].len() <= width,
{
    reveal(pages_in_table_below);
    if pages@[s].len() > 0 {
        assert(page_at(words, width, pages, s, pages@[s].len() - 1));
    }
}

/// After the step each of these lists stands in its row.
pub(super) proof fn lemma_stands_after(
    o: BlockTable,
    now: BlockTable,
    c: Seq<(usize, u32)>,
    pages: BatchPages,
)
    requires
        o.wf() && o.stands() && now.held && now.rows == o.rows && now.width == o.width && now.words@
            == patched(o.words(), c),
        now.marks@.len() == o.marks@.len() && now.standing_lists@ == stood_after(o, pages),
        forall|s: int|
            0 <= s < o.marks@.len() ==> #[trigger] now.marks@[s] == mark_after(o.marks@, pages, s),
        other_table_rows_unchanged(o.words(), patched(o.words(), c), o.width(), pages.units)
            && pages_there(patched(o.words(), c), o.width(), pages.units),
        pages_lone(now.words@, now.width as int, now.used@, now.own@),
    ensures
        now.stands(),
{
    assert forall|s: int| 0 <= s < now.rows implies list_stands(
        now.words@,
        now.width as int,
        s,
        #[trigger] now.standing_lists@.get(s),
    ) && now.marks@[s].1 == now.standing_lists@.get(s).len() by {
        lemma_row_after(o, now, c, pages, s);
        assert(now.marks@[s] == mark_after(o.marks@, pages, s));
        if has_row(pages.units, s) {
            assert(now.standing_lists@.get(s).len() <= now.width) by {
                reveal(list_stands);
            }
        } else if o.held {
            assert(o.marks@[s].1 == o.standing_lists@.get(s).len());
        } else {
            assert(o.marks@[s] == (0u64, 0usize));
        }
    }
}

/// The same for row `s`: the step brought its list, or the step did not have the row.
pub(super) proof fn lemma_row_after(
    o: BlockTable,
    now: BlockTable,
    c: Seq<(usize, u32)>,
    pages: BatchPages,
    s: int,
)
    requires
        o.wf() && o.stands() && 0 <= s < o.rows && now.rows == o.rows && now.width == o.width
            && now.words@ == patched(o.words(), c),
        now.standing_lists@ == stood_after(o, pages),
        other_table_rows_unchanged(o.words(), patched(o.words(), c), o.width(), pages.units)
            && pages_there(patched(o.words(), c), o.width(), pages.units),
    ensures
        list_stands(now.words@, now.width as int, s, now.standing_lists@.get(s)),
{
    let (w, a, b, list) = (o.width(), o.words(), now.words@, now.standing_lists@.get(s));
    assert(0 < w <= usize::MAX) by {
        reveal(BlockTable::wf);
    }
    reveal(list_stands);
    if has_row(pages.units, s) {
        assert(list == pages.units@[s]);
        lemma_row_len(b, w, pages.units, s);
        reveal(pages_in_table_below);
        assert forall|j: int| 0 <= j < list.len() implies b[w * s + j] == #[trigger] list[j] by {
            assert(page_at(b, w, pages.units, s, j));
        }
        assert(list_stands(b, w, s, list));
    } else if o.held {
        assert(list == o.standing_lists@.get(s) && list_stands(a, w, s, o.standing_lists@.get(s)));
        o.lemma_words();
        lemma_row_inside(s, o.rows(), w);
        lemma_mul_is_commutative(w, s);
        lemma_mul_is_commutative(w, o.rows());
        reveal(other_table_rows_unchanged);
        assert forall|j: int| 0 <= j < list.len() implies b[w * s + j] == #[trigger] list[j] by {
            assert(o.standing_lists@.get(s)[j] == list[j]);
            assert(b[w * s + j] == a[w * s + j]);
        }
        assert(list_stands(b, w, s, list));
    } else {
        assert(list.len() == 0);
        assert(list_stands(b, w, s, list));
    }
}

/// If one issuer gave the numbers in the table and those of the step, it gave all numbers that are
/// there afterwards.
pub(super) proof fn lemma_vouched_after(
    o: BlockTable,
    now: BlockTable,
    a: Option<ListVoucher>,
    b: Option<ListVoucher>,
    pages: BatchPages,
    id: Loc,
)
    requires
        o.stands() && o.vouched(id) && pages.vouched(id) && same_voucher(a, o.voucher@)
            && same_voucher(b, pages.voucher@),
        now.held && now.standing_lists@ == stood_after(o, pages) && now.marks@.len()
            == o.marks@.len() && pages.units@.len() <= o.marks@.len(),
        forall|s: int|
            0 <= s < o.marks@.len() ==> #[trigger] now.marks@[s] == mark_after(o.marks@, pages, s),
        joined(
            a,
            b,
            exists|s: int| 0 <= s < pages.units@.len() && #[trigger] pages.marked(s) is Some,
            now.voucher@,
        ),
    ensures
        now.vouched(id),
{
    reveal(lists_vouched);
    reveal(BatchPages::vouched);
    let new = exists|s: int| 0 <= s < pages.units@.len() && #[trigger] pages.marked(s) is Some;
    if new {
        let x = choose|s: int| 0 <= s < pages.units@.len() && #[trigger] pages.marked(s) is Some;
        assert(b matches Some(y) && y.id() == id);
    }
    assert forall|s: int| 0 <= s < now.marks@.len() && (#[trigger] now.marks@[s]).0 != 0 implies (
    now.voucher@ matches Some(v) && v.id() == id && list_recorded(
        v@,
        now.marks@[s].0,
        now.standing_lists@.get(s),
    )) by {
        let (k, l) = (now.marks@[s].0, now.standing_lists@.get(s));
        assert(now.marks@[s] == mark_after(o.marks@, pages, s));
        if has_row(pages.units, s) {
            assert(pages.marked(s) == Some(k));
            assert(b matches Some(y) && y.id() == id && list_recorded(y@, k, l));
            if one_issuer(a, b) || new {
                lemma_list_recorded_joined(b->0@, now.voucher@->0@, k, l);
            }
        } else {
            assert(o.held && o.marks@[s].0 != 0);
            assert(a matches Some(x) && x.id() == id && list_recorded(x@, k, l));
            if one_issuer(a, b) || !new {
                lemma_list_recorded_joined(a->0@, now.voucher@->0@, k, l);
            }
        }
    }
}

/// Whether the two lists are the same words. It does not stop at the first difference, so that the
/// compiler compares several words in one instruction.
pub(super) fn same_words(a: &[u32], b: &[u32]) -> (r: bool)
    ensures
        r ==> a@ == b@,
{
    if a.len() != b.len() {
        return false;
    }
    let mut diff: u32 = 0;
    let mut i: usize = 0;
    while i < a.len()
        invariant
            i <= a@.len() == b@.len(),
            diff == 0 ==> forall|k: int| 0 <= k < i ==> #[trigger] a@[k] == b@[k],
        decreases a@.len() - i,
    {
        let (x, y, was) = (a[i], b[i], diff);
        diff = was | (x ^ y);
        assert(was | (x ^ y) == 0 ==> was == 0 && x == y) by (bit_vector);
        i += 1;
    }
    assert(diff == 0 ==> a@ =~= b@);
    diff == 0
}

/// Zero bytes are zero words.
pub(super) proof fn lemma_zeros(bytes: Seq<u8>, words: Seq<u32>)
    requires
        bytes.len() == 4 * words.len(),
        forall|i: int| 0 <= i < bytes.len() ==> #[trigger] bytes[i] == 0,
        forall|i: int| 0 <= i < words.len() ==> #[trigger] words[i] == 0,
    ensures
        holds_words(bytes, 0, words.len() as int, words),
{
    reveal(holds_words);
    assert forall|k: int| 0 <= k < words.len() implies decode_word(
        WordKindData::I32.den(),
        #[trigger] bytes.subrange(4 * k, 4 * k + 4),
    ) == words[0 + k] by {
        let w = bytes.subrange(4 * k, 4 * k + 4);
        assert(w[0] == 0 && w[1] == 0 && w[2] == 0 && w[3] == 0);
    }
}

/// Sets word `k` of the bytes to `u`. `of`: the bytes are the words `of.0 .. of.0 + of.1` of
/// `of.2`.
pub(super) fn put_word(bytes: &mut Vec<u8>, k: usize, u: u32, of: Ghost<(int, int, Seq<u32>)>)
    requires
        holds_words(old(bytes)@, of@.0, of@.1, of@.2),
        k < of@.1,
        u < 0x8000_0000,
    ensures
        holds_words(final(bytes)@, of@.0, of@.1, of@.2.update(of@.0 + k, u)),
{
    proof {
        reveal(holds_words);
    }
    let ghost before = bytes@;
    let _ = bytes.len();
    let (a, q) = ((u % 256) as u8, u / 256);
    let (b, r) = ((q % 256) as u8, q / 256);
    let (c, d) = ((r % 256) as u8, (r / 256) as u8);
    bytes.set(4 * k, a);
    bytes.set(4 * k + 1, b);
    bytes.set(4 * k + 2, c);
    bytes.set(4 * k + 3, d);
    proof {
        assert(u == a + 256 * q && q == b + 256 * r && r == c + 256 * d);
        lemma_word_put((before, bytes@), of@, k as int, u, seq![a, b, c, d]);
    }
}

/// The bytes `at.1` after word `k` was put in `at.0` are the new words'.
pub(super) proof fn lemma_word_put(
    at: (Seq<u8>, Seq<u8>),
    of: (int, int, Seq<u32>),
    k: int,
    u: u32,
    w: Seq<u8>,
)
    requires
        holds_words(at.0, of.0, of.1, of.2),
        0 <= k < of.1,
        u < 0x8000_0000,
        w.len() == 4 && le_u32(w) == u,
        at.1 == at.0.update(4 * k, w[0]).update(4 * k + 1, w[1]).update(4 * k + 2, w[2]).update(
            4 * k + 3,
            w[3],
        ),
    ensures
        holds_words(at.1, of.0, of.1, of.2.update(of.0 + k, u)),
{
    reveal(holds_words);
    let new = of.2.update(of.0 + k, u);
    assert forall|x: int| 0 <= x < of.1 implies decode_word(
        WordKindData::I32.den(),
        #[trigger] at.1.subrange(4 * x, 4 * x + 4),
    ) == new[of.0 + x] by {
        if x == k {
            assert(at.1.subrange(4 * x, 4 * x + 4) =~= w);
        } else {
            assert(at.1.subrange(4 * x, 4 * x + 4) =~= at.0.subrange(4 * x, 4 * x + 4));
        }
    }
}

/// A run's bytes are its words'.
pub(super) proof fn lemma_run_right(
    bytes: Seq<u8>,
    words: Seq<u32>,
    first: int,
    count: int,
    part: Seq<u8>,
)
    requires
        holds_words(bytes, 0, words.len() as int, words),
        0 <= first && 0 <= count && first + count <= words.len(),
        part == bytes.subrange(4 * first, 4 * (first + count)),
    ensures
        holds_words(part, first, count, words),
{
    reveal(holds_words);
    assert forall|k: int| 0 <= k < count implies decode_word(
        WordKindData::I32.den(),
        #[trigger] part.subrange(4 * k, 4 * k + 4),
    ) == words[first + k] by {
        let x = first + k;
        assert(part.subrange(4 * k, 4 * k + 4) =~= bytes.subrange(4 * x, 4 * x + 4));
        assert(decode_word(WordKindData::I32.den(), bytes.subrange(4 * x, 4 * x + 4)) == words[0
            + x]);
    }
}

/// Without a change the words stay, and one more change changes one more word.
pub(super) proof fn lemma_one_more(words: Seq<u32>, c: Seq<(usize, u32)>, i: usize, u: u32)
    ensures
        patched(words, Seq::empty()) == words,
        patched(words, c.push((i, u))) == patched(words, c).update(i as int, u),
{
    reveal_with_fuel(patched, 2);
    assert(c.push((i, u)).drop_last() =~= c);
}

/// The changes keep the table's length, and keep word `i` if none of them is for it.
pub(super) proof fn lemma_patched(words: Seq<u32>, c: Seq<(usize, u32)>, i: int)
    ensures
        patched(words, c).len() == words.len(),
        (forall|k: int| 0 <= k < c.len() ==> (#[trigger] c[k]).0 != i) && 0 <= i < words.len()
            ==> patched(words, c)[i] == words[i],
    decreases c.len(),
{
    reveal_with_fuel(patched, 2);
    if c.len() > 0 {
        lemma_patched(words, c.drop_last(), i);
        assert(c.last() == c[c.len() - 1]);
        assert forall|k: int| 0 <= k < c.len() - 1 implies c.drop_last()[k] == #[trigger] c[k] by {}
    }
}

/// If a word is replaced by a page of the pool, all words are still pages of the pool.
pub(super) proof fn lemma_below_put(words: Seq<u32>, pool: int, i: int, u: u32)
    requires
        words_below(words, pool),
        0 <= i < words.len() && u < pool,
    ensures
        words_below(words.update(i, u), pool),
{
    reveal(words_below);
}

/// If the changes put pages of the pool, all words are still pages of the pool.
pub(super) proof fn lemma_patched_below(words: Seq<u32>, c: Seq<(usize, u32)>, pool: int)
    requires
        words_below(words, pool),
        changes_ok(c, words.len() as int, pool),
    ensures
        words_below(patched(words, c), pool),
    decreases c.len(),
{
    reveal_with_fuel(patched, 2);
    if c.len() > 0 {
        let d = c.drop_last();
        assert(c.last() == c[c.len() - 1]);
        assert(changes_ok(d, words.len() as int, pool) && c.last().0 < words.len() && c.last().1
            < pool) by {
            reveal(changes_ok);
            assert forall|k: int| 0 <= k < d.len() implies #[trigger] d[k] == c[k] by {}
        }
        lemma_patched_below(words, d, pool);
        lemma_patched(words, d, 0);
        lemma_below_put(patched(words, d), pool, c.last().0 as int, c.last().1);
    }
}

/// The words still fill the table's rows after the changes, and each is a page of its pool.
pub(in crate::staged_facts) proof fn lemma_patched_fills(t: BlockTable, c: Seq<(usize, u32)>)
    requires
        t.wf(),
        changes_ok(c, t.words().len() as int, t.pool()),
    ensures
        patched(t.words(), c).len() == t.width() * t.rows(),
        0 < t.rows() && 0 < t.width(),
        words_below(patched(t.words(), c), t.pool()),
{
    reveal(BlockTable::wf);
    lemma_patched(t.words(), c, 0);
    lemma_patched_below(t.words(), c, t.pool());
}

/// One more change.
pub(super) proof fn lemma_next_patch(t: &BlockTable, c: Seq<(usize, u32)>, k: int)
    requires
        t.wf(),
        0 <= k < c.len(),
        changes_ok(c, t.words().len() as int, t.pool()),
    ensures
        patched(t.words(), c.take(k)).len() == t.words().len(),
        patched(t.words(), c.take(k + 1)) == patched(t.words(), c.take(k)).update(
            c[k].0 as int,
            c[k].1,
        ),
        c[k].0 < t.words().len() && c[k].1 < 0x8000_0000,
        c[k].1 < t.pool(),
{
    reveal(changes_ok);
    reveal(BlockTable::wf);
    lemma_patched(t.words(), c.take(k), 0);
    lemma_one_more(t.words(), c.take(k), c[k].0, c[k].1);
    assert(c.take(k + 1) =~= c.take(k).push(c[k]));
}

/// The changes of one more row lie in it, and it has none if the step has no page there.
pub(super) proof fn lemma_had_next(
    a: Seq<(usize, u32)>,
    b: Seq<(usize, u32)>,
    width: int,
    pages: LentLists<u32>,
    s: int,
)
    requires
        changes_had(a, width, pages) && a.is_prefix_of(b) && 0 <= s < pages@.len(),
        forall|k: int|
            a.len() <= k < b.len() ==> width * s <= (#[trigger] b[k]).0 < width * s + width,
        pages@[s].len() == 0 ==> b == a,
    ensures
        changes_had(b, width, pages),
{
    reveal(changes_had);
    assert forall|k: int| 0 <= k < b.len() implies place_had(
        width,
        pages,
        (#[trigger] b[k]).0 as int,
    ) by {
        if k < a.len() {
            assert(a[k] == b[k]);
        } else {
            assert(has_row(pages, s));
        }
    }
}

/// If every change lies in a row that the step has, the other rows are as they were.
pub(super) proof fn lemma_others_rest(
    words: Seq<u32>,
    c: Seq<(usize, u32)>,
    width: int,
    pages: LentLists<u32>,
)
    requires
        changes_had(c, width, pages),
    ensures
        other_table_rows_unchanged(words, patched(words, c), width, pages),
{
    reveal(other_table_rows_unchanged);
    reveal(changes_had);
    let b = patched(words, c);
    lemma_patched(words, c, 0);
    assert forall|s: int, j: int|
        0 <= s && 0 <= j < width && width * s + j < words.len() && !has_row(
            pages,
            s,
        ) implies #[trigger] b[width * s + j] == words[width * s + j] by {
        let i = width * s + j;
        lemma_mul_nonnegative(width, s);
        assert forall|k: int| 0 <= k < c.len() implies (#[trigger] c[k]).0 != i by {
            if c[k].0 == i {
                let x = choose|x: int| #[trigger]
                    has_row(pages, x) && width * x <= i < width * x + width;
                lemma_mul_is_commutative(width, x);
                lemma_mul_is_commutative(width, s);
                lemma_cell_unique(x, i - width * x, s, j, width);
            }
        }
        lemma_patched(words, c, i);
    }
}

/// A row whose words lie in the table is one of its rows.
pub(super) proof fn lemma_row_below(t: &BlockTable, s: int)
    requires
        t.wf() && 0 <= s,
        t.width() * s + t.width() <= t.words().len(),
    ensures
        s < t.rows(),
{
    reveal(BlockTable::wf);
    if s >= t.rows() {
        lemma_mul_is_commutative(t.width(), s);
        lemma_mul_is_commutative(t.width(), t.rows());
        lemma_mul_inequality(t.rows(), s, t.width());
    }
}

/// A run of the table's rows lies in its words.
pub(super) proof fn lemma_run_inside(t: &BlockTable, on: (usize, usize))
    requires
        t.wf() && on.0 + on.1 <= t.rows(),
    ensures
        0 <= t.width() * on.0 && 0 <= t.width() * on.1 && t.width() * on.0 + t.width() * on.1
            <= t.words().len(),
{
    reveal(BlockTable::wf);
    let (w, a, n) = (t.width(), on.0 as int, on.1 as int);
    lemma_mul_nonnegative(w, a);
    lemma_mul_nonnegative(w, n);
    lemma_mul_is_distributive_add(w, a, n);
    lemma_mul_is_commutative(w, a + n);
    lemma_mul_is_commutative(w, t.rows());
    lemma_mul_inequality(a + n, t.rows(), w);
}

/// Row `s` has the changes that came after the others, and is added to the changed rows.
pub(super) proof fn lemma_row_noted(
    o: (Seq<(usize, u32)>, Seq<usize>),
    n: (Seq<(usize, u32)>, Seq<usize>),
    s: usize,
    of: (int, int),
)
    requires
        changes_in(o.0, o.1, of.0) && rows_in_order(o.1, of.1),
        o.0.is_prefix_of(n.0) && n.1 == o.1.push(s),
        s < of.1 && forall|k: int| 0 <= k < o.1.len() ==> #[trigger] o.1[k] < s,
        forall|k: int|
            o.0.len() <= k < n.0.len() ==> of.0 * s <= (#[trigger] n.0[k]).0 < of.0 * s + of.0,
    ensures
        changes_in(n.0, n.1, of.0) && rows_in_order(n.1, of.1),
{
    reveal(rows_in_order);
    reveal(changes_in);
    assert forall|k: int| 0 <= k < n.0.len() implies place_in(
        n.1,
        of.0,
        (#[trigger] n.0[k]).0 as int,
    ) by {
        if k < o.0.len() {
            assert(n.0[k] == o.0[k]);
            let x = choose|x: int|
                0 <= x < o.1.len() && of.0 * (#[trigger] o.1[x]) <= o.0[k].0 < of.0 * o.1[x] + of.0;
            assert(n.1[x] == o.1[x]);
        } else {
            assert(n.1[o.1.len() as int] == s);
        }
    }
}

/// A change outside the run leaves the run's bytes right.
pub(super) proof fn lemma_put_outside(bytes: Seq<u8>, of: (int, int, Seq<u32>), i: int, u: u32)
    requires
        holds_words(bytes, of.0, of.1, of.2),
        0 <= i < of.2.len() && !(of.0 <= i < of.0 + of.1),
    ensures
        holds_words(bytes, of.0, of.1, of.2.update(i, u)),
{
    reveal(holds_words);
}

/// Word `i` of row `r` lies in the run that has the row.
pub(in crate::staged_facts) proof fn lemma_word_sent(
    sent: Seq<TableRun>,
    runs: Seq<(usize, usize)>,
    w: int,
    r: int,
    i: int,
)
    requires
        sent.len() == runs.len() && forall|x: int|
            0 <= x < runs.len() ==> (#[trigger] sent[x]).spec_first_row() == runs[x].0
                && sent[x].spec_row_count() == runs[x].1,
        row_sent(runs, r),
        0 <= w && w * r <= i < w * r + w,
    ensures
        in_runs(sent, w, sent.len() as int, i),
{
    reveal(row_sent);
    reveal(in_runs);
    let x = choose|x: int|
        0 <= x < runs.len() && (#[trigger] runs[x]).0 <= r < runs[x].0 + runs[x].1;
    let (a, n) = (sent[x].spec_first_row(), sent[x].spec_row_count());
    lemma_mul_is_commutative(w, a);
    lemma_mul_is_commutative(w, r);
    lemma_mul_inequality(a, r, w);
    lemma_mul_is_distributive_add(w, r, 1);
    lemma_mul_is_distributive_add(w, a, n);
    lemma_mul_is_commutative(w, r + 1);
    lemma_mul_is_commutative(w, a + n);
    lemma_mul_inequality(r + 1, a + n, w);
    assert(in_run(sent[x], w, i));
}

/// The runs that have every changed row, or the whole table, are an update.
pub(super) proof fn lemma_runs_sent(
    t: BlockTable,
    c: Seq<(usize, u32)>,
    rows: Seq<usize>,
    runs: Seq<(usize, usize)>,
    sent: Seq<TableRun>,
)
    requires
        t.wf(),
        changes_ok(c, t.words().len() as int, t.pool()) && changes_in(c, rows, t.width()),
        runs_apart(runs, t.rows()),
        t.held() ==> all_sent(runs, rows) && rows_in_order(rows, t.rows()) && runs.len()
            <= RUNS_MOST && forall|x: int|
            0 <= x < runs.len() ==> slot_rows((#[trigger] runs[x]).1 as int, t.rows()),
        !t.held() ==> runs.len() == 1 && runs[0].0 == 0 && runs[0].1 == t.rows(),
        sent.len() == runs.len(),
        forall|x: int|
            0 <= x < sent.len() ==> run_sends_rows(
                #[trigger] sent[x],
                runs[x],
                t.width(),
                patched(t.words(), c),
            ),
    ensures
        update_of(
            TableUpdate {
                before: t.words(),
                after: patched(t.words(), c),
                width: t.width(),
                held: t.held(),
                sent,
            },
        ),
        slots_fit(sent, t.rows()),
{
    reveal(update_of);
    reveal(slots_fit);
    reveal(BlockTable::wf);
    let (w, after) = (t.width(), patched(t.words(), c));
    lemma_patched(t.words(), c, 0);
    assert forall|x: int, y: int| 0 <= x < y < sent.len() implies (
    #[trigger] sent[x]).spec_first_row() + sent[x].spec_row_count() <= (
    #[trigger] sent[y]).spec_first_row() by {
        reveal(runs_apart);
        assert(runs[x].0 + runs[x].1 <= runs[y].0);
    }
    assert forall|i: int|
        0 <= i < after.len() && !#[trigger] in_runs(sent, w, sent.len() as int, i) implies t.held()
        && after[i] == t.words()[i] by {
        if !t.held() {
            reveal(in_runs);
            lemma_mul_basics(w);
            assert(in_run(sent[0], w, i));
        }
        assert forall|k: int| 0 <= k < c.len() implies (#[trigger] c[k]).0 != i by {
            if c[k].0 == i {
                reveal(changes_in);
                reveal(all_sent);
                let x = choose|x: int|
                    0 <= x < rows.len() && w * (#[trigger] rows[x]) <= i < w * rows[x] + w;
                assert(row_sent(runs, rows[x] as int));
                lemma_word_sent(sent, runs, w, rows[x] as int, i);
            }
        }
        lemma_patched(t.words(), c, i);
    }
}

/// A word put in row `s` changes no row before it, nor the entries of the row before it.
pub(super) proof fn lemma_rows_kept(
    a: Seq<u32>,
    b: Seq<u32>,
    w: int,
    pages: LentLists<u32>,
    s: int,
    j: int,
)
    requires
        pages_in_table_below(a, w, pages, s),
        0 <= s < pages@.len(),
        0 <= j < w,
        a.len() == b.len(),
        b == a || (w * s + j < a.len() && b == a.update(w * s + j, pages@[s][j])),
    ensures
        pages_in_table_below(b, w, pages, s),
        forall|k: int|
            0 <= k < j && w * s + k < a.len() ==> #[trigger] b[w * s + k] == a[w * s + k],
{
    reveal(pages_in_table_below);
    assert forall|r: int, k: int| 0 <= r < s && 0 <= k < pages@[r].len() implies #[trigger] page_at(
        b,
        w,
        pages,
        r,
        k,
    ) by {
        assert(page_at(a, w, pages, r, k));
        lemma_mul_is_distributive_add(w, r, 1);
        lemma_mul_is_commutative(w, r + 1);
        lemma_mul_is_commutative(w, s);
        lemma_mul_inequality(r + 1, s, w);
    }
}

/// With the pages of the rows before `s` and those of row `s`, the first `s + 1` rows are done.
pub(super) proof fn lemma_row_put(b: Seq<u32>, w: int, pages: LentLists<u32>, s: int)
    requires
        pages_in_table_below(b, w, pages, s),
        0 <= s < pages@.len(),
        pages@[s].len() <= w && 0 <= w * s && w * s + w <= b.len(),
        forall|k: int| 0 <= k < pages@[s].len() ==> b[w * s + k] == #[trigger] pages@[s][k],
    ensures
        pages_in_table_below(b, w, pages, s + 1),
{
    reveal(pages_in_table_below);
    assert forall|r: int, k: int|
        0 <= r < s + 1 && 0 <= k < pages@[r].len() implies #[trigger] page_at(
        b,
        w,
        pages,
        r,
        k,
    ) by {
        if r == s {
            assert(b[w * s + k] == pages@[s][k]);
        } else {
            assert(page_at(b, w, pages, r, k));
        }
    }
}

} // verus!
