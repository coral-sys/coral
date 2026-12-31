//! **What a store of units says of the batched requests**, column by column: which unit each reads,
//! the cell in it, whether there is anything to read, and the units that they write. The words
//! after the last batched request are 0.
use super::super::record_states::RequestStateRead;
#[cfg(verus_keep_ghost)]
use super::super::record_states::{unit_at, state_read_at};
use super::rows::check_word_fits;
use coral_plan_input_tables::column::{put, Column};
use coral_plan_input_tables::table::clear;
#[cfg(verus_keep_ghost)]
use coral_plan_input_tables::{
    column::{lemma_only_next, lemma_only_same, only, word_of},
    table::empty_from,
    word::fits,
};
#[cfg(verus_keep_ghost)]
use coral_math::index::lemma_table_entry;
use coral_spec::model::value::WordKindData;
use vstd::prelude::*;

#[allow(
    missing_docs,
    reason = "verus! makes methods for the fields of the cases, without docs"
)]
mod said {
    use vstd::prelude::*;
    verus! {

/// Which of the three words that a batched request reads a column holds.
#[derive(Clone, Copy)]
pub enum ReadWord {
    /// The unit.
    From,
    /// The cell in it.
    Cell,
    /// Whether there is anything to read.
    Has,
}

/// How a plan asks for the units that the batched requests write.
#[derive(Clone, Copy)]
pub struct UnitAsks {
    /// How many units each batched request writes.
    pub keeps: u32,
    /// The plan has no table of starts: every batched request runs one token.
    pub one_step: bool,
    /// The plan has no table of cells: every batched request reads cell 0.
    pub one_cell: bool,
}

} // verus!
}
pub use said::{ReadWord, UnitAsks};

verus! {

/// Word `w` of the three in `x`.
// verus-lint: allow(no-new-open-spec): a few words that every use unfolds
pub open spec fn word_of_read(x: (int, int, int), w: ReadWord) -> int {
    match w {
        ReadWord::From => x.0,
        ReadWord::Cell => x.1,
        ReadWord::Has => x.2,
    }
}

/// `v` fits a word of kind `k` and a signed 64-bit number.
// verus-lint: allow(no-new-open-spec): a few words that every use unfolds
pub open spec fn holds(k: WordKindData, v: int) -> bool {
    v <= i64::MAX && fits(k, v)
}

/// Word `w` of what each batched request reads fits kind `k`.
#[verifier::opaque]
pub open spec fn reads_fit(reads: Seq<RequestStateRead>, w: ReadWord, k: WordKindData) -> bool {
    forall|r: int|
        0 <= r < reads.len() ==> holds(k, word_of_read(#[trigger] state_read_at(reads, r), w))
}

/// The units fit words of kind `k`.
#[verifier::opaque]
pub open spec fn units_fit(units: Seq<usize>, k: WordKindData) -> bool {
    forall|i: int| 0 <= i < units.len() ==> holds(k, #[trigger] unit_at(units, i))
}

/// Word `w` of what each batched request reads, and 0 after the last one.
// verus-lint: allow(bytes): the block's bytes, which the writer fills
pub(super) open(super) spec fn reads_are(
    b: Seq<u8>,
    c: Column,
    reads: Seq<RequestStateRead>,
    w: ReadWord,
) -> bool {
    forall|r: int|
        0 <= r < c.n ==> #[trigger] word_of(b, c, r) == word_of_read(state_read_at(reads, r), w)
}

/// The units that are written, and 0 after the last one.
// verus-lint: allow(bytes): the block's bytes, which the writer fills
pub(super) open(super) spec fn units_are(b: Seq<u8>, c: Column, units: Seq<usize>) -> bool {
    forall|i: int| 0 <= i < c.n ==> #[trigger] word_of(b, c, i) == unit_at(units, i)
}

/// Word `w` of what batched request `r` reads. `None`: it does not fit 63 bits.
fn read_number(reads: &[RequestStateRead], r: usize, w: ReadWord) -> (v: Option<i64>)
    requires
        r < reads@.len(),
    ensures
        v matches Some(v) ==> v == word_of_read(state_read_at(reads@, r as int), w),
        v is None ==> word_of_read(state_read_at(reads@, r as int), w) > i64::MAX,
{
    let x = &reads[r];
    let v = match w {
        ReadWord::From => x.from,
        ReadWord::Cell => x.cell,
        ReadWord::Has => {
            if x.has {
                1
            } else {
                0
            }
        },
    };
    if v as u64 > i64::MAX as u64 {
        None
    } else {
        Some(v as i64)
    }
}

/// Whether word `w` of what each batched request reads fits kind `k`.
pub(super) fn reads_have_room(reads: &[RequestStateRead], w: ReadWord, k: WordKindData) -> (r: bool)
    ensures
        r ==> reads_fit(reads@, w, k),
{
    let mut r: usize = 0;
    while r < reads.len()
        invariant
            r <= reads@.len() && forall|i: int|
                0 <= i < r ==> holds(k, word_of_read(#[trigger] state_read_at(reads@, i), w)),
        decreases reads@.len() - r,
    {
        match read_number(reads, r, w) {
            Some(v) if check_word_fits(k, v) => {},
            _ => return false,
        }
        r += 1;
    }
    proof {
        reveal(reads_fit);
    }
    true
}

/// Whether the units fit words of kind `k`.
pub(super) fn units_have_room(units: &[usize], k: WordKindData) -> (r: bool)
    ensures
        r ==> units_fit(units@, k),
{
    let mut i: usize = 0;
    while i < units.len()
        invariant
            i <= units@.len() && forall|j: int|
                0 <= j < i ==> holds(k, #[trigger] unit_at(units@, j)),
        decreases units@.len() - i,
    {
        if units[i] as u64 > i64::MAX as u64 || !check_word_fits(k, units[i] as i64) {
            return false;
        }
        i += 1;
    }
    proof {
        reveal(units_fit);
    }
    true
}

/// Whether every batched request reads cell 0.
pub(super) fn one_cell(reads: &[RequestStateRead]) -> (r: bool)
    ensures
        r ==> forall|i: int| (#[trigger] state_read_at(reads@, i)).1 == 0,
{
    let mut r: usize = 0;
    while r < reads.len()
        invariant
            r <= reads@.len() && forall|i: int|
                0 <= i < r ==> (#[trigger] state_read_at(reads@, i)).1 == 0,
        decreases reads@.len() - r,
    {
        if reads[r].cell != 0 {
            return false;
        }
        r += 1;
    }
    true
}

/// **Writes one of the words that the batched requests read.** The last record had `was` batched
/// requests.
pub(super) fn write_reads(
    b: &mut [u8],
    c: &Column,
    reads: &[RequestStateRead],
    w: ReadWord,
    was: usize,
)
    requires
        c.wf(old(b)@.len() as int) && reads@.len() <= c.n && was <= c.n && reads_fit(
            reads@,
            w,
            c.kind,
        ),
        empty_from(old(b)@, *c, was as int, 0),
    ensures
        reads_are(final(b)@, *c, reads@, w),
        only(old(b)@, final(b)@, *c) && final(b)@.len() == old(b)@.len(),
{
    let n = reads.len();
    let mut r: usize = 0;
    proof {
        reveal(reads_fit);
        lemma_only_same(b@, *c);
    }
    while r < n
        invariant
            n == reads@.len() && r <= n <= c.n && c.wf(b@.len() as int) && b@.len() == old(b)@.len()
                && only(old(b)@, b@, *c),
            forall|i: int|
                0 <= i < n ==> holds(c.kind, word_of_read(#[trigger] state_read_at(reads@, i), w)),
            forall|k: int|
                0 <= k < r ==> #[trigger] word_of(b@, *c, k) == word_of_read(
                    state_read_at(reads@, k),
                    w,
                ),
            forall|k: int|
                r <= k < c.n ==> #[trigger] word_of(b@, *c, k) == word_of(old(b)@, *c, k),
        decreases n - r,
    {
        let ghost mid = b@;
        assert(holds(c.kind, word_of_read(state_read_at(reads@, r as int), w)));
        let Some(v) = read_number(reads, r, w) else {
            assert(false);
            return;
        };
        put(b, c, r, v);
        proof {
            lemma_only_next(old(b)@, mid, b@, *c);
        }
        r += 1;
    }
    clear_old_tail(b, c, n, was, Ghost(old(b)@));
}

/// **Writes the units that the batched requests write.** The last record used `was` places.
pub(super) fn write_units(b: &mut [u8], c: &Column, units: &[usize], was: usize)
    requires
        c.wf(old(b)@.len() as int) && units@.len() <= c.n && was <= c.n && units_fit(
            units@,
            c.kind,
        ),
        empty_from(old(b)@, *c, was as int, 0),
    ensures
        units_are(final(b)@, *c, units@),
        only(old(b)@, final(b)@, *c) && final(b)@.len() == old(b)@.len(),
{
    let n = units.len();
    let mut i: usize = 0;
    proof {
        reveal(units_fit);
        lemma_only_same(b@, *c);
    }
    while i < n
        invariant
            n == units@.len() && i <= n <= c.n && c.wf(b@.len() as int) && b@.len() == old(b)@.len()
                && only(old(b)@, b@, *c),
            forall|j: int| 0 <= j < n ==> holds(c.kind, #[trigger] unit_at(units@, j)),
            forall|k: int| 0 <= k < i ==> #[trigger] word_of(b@, *c, k) == unit_at(units@, k),
            forall|k: int|
                i <= k < c.n ==> #[trigger] word_of(b@, *c, k) == word_of(old(b)@, *c, k),
        decreases n - i,
    {
        let ghost mid = b@;
        assert(holds(c.kind, unit_at(units@, i as int)));
        put(b, c, i, units[i] as i64);
        proof {
            lemma_only_next(old(b)@, mid, b@, *c);
        }
        i += 1;
    }
    clear_old_tail(b, c, n, was, Ghost(old(b)@));
}

/// Unit `j` of the `keeps` units of each batched request, and 0 after the last one.
// verus-lint: allow(bytes): the block's bytes, which the writer fills
pub(super) open(super) spec fn kept_units_column_matches(
    b: Seq<u8>,
    c: Column,
    units: Seq<usize>,
    keeps: int,
    j: int,
) -> bool {
    forall|r: int| 0 <= r < c.n ==> #[trigger] word_of(b, c, r) == unit_at(units, r * keeps + j)
}

/// Unit `j` of the `keeps` units of batched request `r` is in the list if `r` is one of the `n`
/// requests, and otherwise there is none.
pub(super) proof fn lemma_part_unit(units: Seq<usize>, n: int, keeps: int, r: int, j: int)
    requires
        0 <= r && 0 <= j < keeps && 0 <= n && units.len() == n * keeps,
    ensures
        r < n ==> 0 <= r * keeps + j < units.len(),
        r >= n ==> unit_at(units, r * keeps + j) == 0,
{
    if r < n {
        lemma_table_entry(keeps, r, j, n);
        vstd::arithmetic::mul::lemma_mul_is_commutative(keeps, r);
        vstd::arithmetic::mul::lemma_mul_is_commutative(keeps, n);
    } else {
        vstd::arithmetic::mul::lemma_mul_inequality(n, r, keeps);
    }
}

/// **Writes one part of the units that the batched requests write**: unit `j` of the `keeps` units
/// of each of `n` requests, where `a` is `(keeps, j)`. The last record had `was` batched requests.
pub(super) fn write_part(
    b: &mut [u8],
    c: &Column,
    units: &[usize],
    n: usize,
    a: (usize, usize),
    was: usize,
)
    requires
        c.wf(old(b)@.len() as int) && a.1 < a.0 && units@.len() == n * a.0 && n <= c.n && was <= c.n
            && units_fit(units@, c.kind),
        empty_from(old(b)@, *c, was as int, 0),
    ensures
        kept_units_column_matches(final(b)@, *c, units@, a.0 as int, a.1 as int),
        only(old(b)@, final(b)@, *c) && final(b)@.len() == old(b)@.len(),
{
    let (keeps, j) = a;
    let mut r: usize = 0;
    let mut at: usize = j;
    proof {
        reveal(units_fit);
        lemma_only_same(b@, *c);
        vstd::arithmetic::mul::lemma_mul_basics(keeps as int);
    }
    while r < n
        invariant
            j < keeps && units@.len() == n * keeps && r <= n <= c.n && c.wf(b@.len() as int)
                && b@.len() == old(b)@.len() && only(old(b)@, b@, *c),
            r < n ==> at == r * keeps + j,
            forall|i: int| 0 <= i < units@.len() ==> holds(c.kind, #[trigger] unit_at(units@, i)),
            forall|k: int|
                0 <= k < r ==> #[trigger] word_of(b@, *c, k) == unit_at(units@, k * keeps + j),
            forall|k: int|
                r <= k < c.n ==> #[trigger] word_of(b@, *c, k) == word_of(old(b)@, *c, k),
        decreases n - r,
    {
        let ghost mid = b@;
        proof {
            lemma_part_unit(units@, n as int, keeps as int, r as int, j as int);
            assert(holds(c.kind, unit_at(units@, at as int)));
        }
        put(b, c, r, units[at] as i64);
        proof {
            lemma_only_next(old(b)@, mid, b@, *c);
            if r + 1 < n {
                lemma_part_unit(units@, n as int, keeps as int, r + 1, j as int);
                vstd::arithmetic::mul::lemma_mul_is_distributive_add_other_way(
                    keeps as int,
                    r as int,
                    1,
                );
            }
        }
        r += 1;
        if r < n {
            at += keeps;
        }
    }
    clear_old_tail(b, c, n, was, Ghost(old(b)@));
    proof {
        assert forall|k: int| 0 <= k < c.n implies #[trigger] word_of(b@, *c, k) == unit_at(
            units@,
            k * keeps + j,
        ) by {
            lemma_part_unit(units@, n as int, keeps as int, k, j as int);
        }
    }
}

/// Sets the words between the new end `n` and the old end `was` to 0. `first`: the block before the
/// column was written; the column's words from `n` on are still those.
fn clear_old_tail(b: &mut [u8], c: &Column, n: usize, was: usize, Ghost(first): Ghost<Seq<u8>>)
    requires
        c.wf(old(b)@.len() as int) && n <= c.n && was <= c.n && only(first, old(b)@, *c),
        empty_from(first, *c, was as int, 0),
        forall|k: int| n <= k < c.n ==> #[trigger] word_of(old(b)@, *c, k) == word_of(first, *c, k),
    ensures
        only(first, final(b)@, *c) && final(b)@.len() == old(b)@.len(),
        forall|k: int|
            0 <= k < n ==> #[trigger] word_of(final(b)@, *c, k) == word_of(old(b)@, *c, k),
        forall|k: int| n <= k < c.n ==> #[trigger] word_of(final(b)@, *c, k) == 0,
{
    let end = if was < n {
        n
    } else {
        was
    };
    proof {
        assert(empty_from(b@, *c, end as int, 0)) by {
            reveal(empty_from);
        }
    }
    let ghost mid = b@;
    clear(b, c, n, end, 0);
    proof {
        lemma_only_next(first, mid, b@, *c);
        reveal(empty_from);
    }
}

} // verus!
