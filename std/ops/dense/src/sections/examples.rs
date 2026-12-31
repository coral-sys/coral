//! The two operators worked by hand on a row `[q | k | v]` of 2, 2 and 4 numbers, split into two
//! parts.
#[cfg(verus_keep_ghost)]
use super::*;
#[cfg(verus_keep_ghost)]
use super::entries::*;
#[cfg(verus_keep_ghost)]
use crate::examples::lemma_one_row;
#[cfg(verus_keep_ghost)]
use coral_math::index::lemma_row;
use vstd::prelude::*;

verus! {

/// The words of the slice that takes the first half of each section.
// verus-lint: allow(no-new-open-spec): the words of an example
pub open spec fn first_half() -> Seq<nat> {
    seq![1, 8, 2, 0, 1, 2, 0, 1, 4, 0, 2]
}

/// The words of the join of the two halves.
// verus-lint: allow(no-new-open-spec): the words of an example
pub open spec fn both_halves() -> Seq<nat> {
    seq![1, 8, 2, 2, 1, 1, 2, 1, 1, 4, 2, 2]
}

/// A tensor of one row is that row.
proof fn lemma_whole_row(t: Tensor)
    ensures
        row(t, t.len(), 0) == t,
{
    lemma_row(t, 1, t.len(), 0);
    assert(row(t, t.len(), 0) =~= t);
}

/// What those words name: the first half of each section, of 2, 2 and 4 numbers.
proof fn lemma_first_half()
    ensures
        section_runs(first_half()) == seq![
            SectionRun { width: 2, first: 0, count: 1 },
            SectionRun { width: 2, first: 0, count: 1 },
            SectionRun { width: 4, first: 0, count: 2 },
        ],
{
    let w = first_half();
    assert(w.len() == 11);
    assert(section_runs(w) =~= seq![
        SectionRun { width: 2, first: 0, count: 1 },
        SectionRun { width: 2, first: 0, count: 1 },
        SectionRun { width: 4, first: 0, count: 2 },
    ]);
}

/// These runs fit a row of 8, and take its numbers 0, 2, 4 and 5.
proof fn lemma_first_half_entries(z: Seq<SectionRun>)
    requires
        z == section_runs(first_half()),
    ensures
        z.len() == 3 && runs_inside(z) && runs_fit(z, 8) && section_taken(z, 3) == 4,
        entry_of(z, 0, 3) == 0 && entry_of(z, 1, 3) == 2 && entry_of(z, 2, 3) == 4 && entry_of(
            z,
            3,
            3,
        ) == 5,
{
    lemma_first_half();
    reveal(runs_inside);
    reveal(runs_fit);
    reveal_with_fuel(section_start, 4);
    reveal_with_fuel(section_taken, 4);
    reveal_with_fuel(entry_of, 4);
}

/// The first half of q, of k and of v: `[1, 2 | 3, 4 | 5, 6, 7, 8]` gives `[1 | 3 | 5, 6]`. A
/// `slice` would give `[1, 2, 3, 4]`, all of q and k.
pub proof fn example_section_slice()
    ensures
        SectionSlice::exact(
            first_half(),
            seq![seq![seq![1real, 2real, 3real, 4real, 5real, 6real, 7real, 8real]]],
        ) == Some(seq![1real, 3real, 5real, 6real]),
{
    let (z, t) = (
        section_runs(first_half()),
        seq![1real, 2real, 3real, 4real, 5real, 6real, 7real, 8real],
    );
    let y = runs_of_rows(z, 1, 8, t);
    lemma_first_half_entries(z);
    lemma_by_row_lens();
    lemma_runs_of_rows(z, 1, 8, t, 0, 0);
    lemma_runs_of_rows(z, 1, 8, t, 0, 1);
    lemma_runs_of_rows(z, 1, 8, t, 0, 2);
    lemma_runs_of_rows(z, 1, 8, t, 0, 3);
    assert(y =~= seq![1real, 3real, 5real, 6real]);
    reveal(single);
    reveal(section_slice_exact);
    assert(seq![seq![t]][0][0] == t);
}

/// What the words of the join name: three sections, with half of each from either input.
proof fn lemma_both_shares()
    ensures
        section_shares(both_halves()) == seq![
            SectionShares { width: 2, counts: seq![1nat, 1nat] },
            SectionShares { width: 2, counts: seq![1nat, 1nat] },
            SectionShares { width: 4, counts: seq![2nat, 2nat] },
        ],
{
    let w = both_halves();
    let z = section_shares(w);
    assert(w.len() == 12 && w[2] == 2);
    assert((12int - 3) / 3 == 3);
    assert(z[0].counts =~= seq![1nat, 1nat]);
    assert(z[1].counts =~= seq![1nat, 1nat]);
    assert(z[2].counts =~= seq![2nat, 2nat]);
    assert(z =~= seq![
        SectionShares { width: 2, counts: seq![1nat, 1nat] },
        SectionShares { width: 2, counts: seq![1nat, 1nat] },
        SectionShares { width: 4, counts: seq![2nat, 2nat] },
    ]);
}

/// These sections fit a row of 8, of which each input holds 4.
proof fn lemma_both_shares_fit(z: Seq<SectionShares>)
    requires
        z == section_shares(both_halves()),
    ensures
        z.len() == 3 && shares_fit(z, 2, 8),
        shares_of(z, 0, 1) == 1 && shares_of(z, 0, 2) == 2 && shares_of(z, 0, 3) == 4,
        shares_of(z, 1, 1) == 1 && shares_of(z, 1, 2) == 2 && shares_of(z, 1, 3) == 4,
        z[0].counts == seq![1nat, 1nat] && z[1].counts == seq![1nat, 1nat] && z[2].counts == seq![
            2nat,
            2nat,
        ],
{
    lemma_both_shares();
    reveal(shares_fit);
    reveal(shares_fill);
    reveal_with_fuel(shares_start, 4);
    reveal_with_fuel(shares_of, 4);
    reveal_with_fuel(shares_before, 3);
}

/// A section of which each of two inputs holds `n` numbers, starting at its number `from`.
proof fn lemma_two_runs(z: Seq<SectionShares>, a: Tensor, b: Tensor, s: nat, from: nat, n: nat)
    requires
        s < z.len(),
        z[s as int].counts == seq![n, n],
        shares_of(z, 0, s) == from && shares_of(z, 1, s) == from,
    ensures
        joined_section(z, seq![a, b], s, 2) == columns_of(a, from, n) + columns_of(b, from, n),
{
    let (parts, none) = (seq![a, b], Seq::<real>::empty());
    assert(joined_section(z, parts, s, 0) == none);
    assert(joined_section(z, parts, s, 1) == none + columns_of(a, from, n));
    assert(none + columns_of(a, from, n) =~= columns_of(a, from, n));
}

/// Three sections, one after another.
proof fn lemma_three_sections(
    z: Seq<SectionShares>,
    parts: Seq<Tensor>,
    p: Tensor,
    q: Tensor,
    r: Tensor,
)
    requires
        joined_section(z, parts, 0, parts.len()) == p,
        joined_section(z, parts, 1, parts.len()) == q,
        joined_section(z, parts, 2, parts.len()) == r,
    ensures
        joined_sections(z, parts, 3) == p + q + r,
{
    let none = Seq::<real>::empty();
    assert(joined_sections(z, parts, 0) == none);
    assert(joined_sections(z, parts, 1) == none + p);
    assert(none + p =~= p);
    assert(joined_sections(z, parts, 2) == p + q);
}

/// One row of the join.
proof fn lemma_both_joined(z: Seq<SectionShares>, a: Tensor, b: Tensor)
    requires
        z == section_shares(both_halves()),
        a.len() == 4 && b.len() == 4,
    ensures
        joined_sections(z, seq![a, b], 3) == seq![a[0], b[0], a[1], b[1], a[2], a[3], b[2], b[3]],
{
    lemma_both_shares_fit(z);
    lemma_two_runs(z, a, b, 0, 0, 1);
    lemma_two_runs(z, a, b, 1, 1, 1);
    lemma_two_runs(z, a, b, 2, 2, 2);
    let (p, q, r) = (seq![a[0], b[0]], seq![a[1], b[1]], seq![a[2], a[3], b[2], b[3]]);
    assert(columns_of(a, 0, 1) + columns_of(b, 0, 1) =~= p);
    assert(columns_of(a, 1, 1) + columns_of(b, 1, 1) =~= q);
    assert(columns_of(a, 2, 2) + columns_of(b, 2, 2) =~= r);
    lemma_three_sections(z, seq![a, b], p, q, r);
    assert(p + q + r =~= seq![a[0], b[0], a[1], b[1], a[2], a[3], b[2], b[3]]);
}

/// What the join makes of two inputs of four numbers: each section from both.
proof fn lemma_both_halves(a: Tensor, b: Tensor)
    requires
        a.len() == 4 && b.len() == 4,
    ensures
        SectionConcat::exact(both_halves(), seq![seq![a], seq![b]]) == Some(
            seq![a[0], b[0], a[1], b[1], a[2], a[3], b[2], b[3]],
        ),
{
    let (w, ins) = (both_halves(), seq![seq![a], seq![b]]);
    let z = section_shares(w);
    let f = |r: nat| joined_sections(z, rows_at(z, w[2], ins, r), z.len());
    lemma_both_shares_fit(z);
    lemma_whole_row(a);
    lemma_whole_row(b);
    assert(rows_at(z, 2, ins, 0) =~= seq![a, b]);
    lemma_both_joined(z, a, b);
    lemma_one_row(8, f);
    assert forall|k: int| 0 <= k < 2 implies (#[trigger] ins[k])[0].len() == 1 * shares_of(
        z,
        k,
        3,
    ) by {
        assert(k == 0 || k == 1);
    }
    reveal(single);
    reveal(section_concat_exact);
}

/// The two halves of every section, put back, are the row.
pub proof fn example_section_concat()
    ensures
        SectionConcat::exact(
            both_halves(),
            seq![seq![seq![1real, 3real, 5real, 6real]], seq![seq![2real, 4real, 7real, 8real]]],
        ) == Some(seq![1real, 2real, 3real, 4real, 5real, 6real, 7real, 8real]),
{
    let (a, b) = (seq![1real, 3real, 5real, 6real], seq![2real, 4real, 7real, 8real]);
    lemma_both_halves(a, b);
    assert(seq![a[0], b[0], a[1], b[1], a[2], a[3], b[2], b[3]] =~= seq![
        1real,
        2real,
        3real,
        4real,
        5real,
        6real,
        7real,
        8real,
    ]);
}

/// **Plain halves are not what this join puts back**: with all of q and k in one part and v in the
/// other it gives another row.
pub proof fn example_plain_halves()
    ensures
        SectionConcat::exact(
            both_halves(),
            seq![seq![seq![1real, 2real, 3real, 4real]], seq![seq![5real, 6real, 7real, 8real]]],
        ) == Some(seq![1real, 5real, 2real, 6real, 3real, 4real, 7real, 8real]),
{
    let (a, b) = (seq![1real, 2real, 3real, 4real], seq![5real, 6real, 7real, 8real]);
    lemma_both_halves(a, b);
    assert(seq![a[0], b[0], a[1], b[1], a[2], a[3], b[2], b[3]] =~= seq![
        1real,
        5real,
        2real,
        6real,
        3real,
        4real,
        7real,
        8real,
    ]);
}

} // verus!
