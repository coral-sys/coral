//! Where each number of the runs that are taken from a row's sections stands in that row. A run
//! keeps its order, so an operator that works on a part's row number by number reads the whole row
//! at `entry_of`.
#[cfg(verus_keep_ghost)]
use super::*;
#[cfg(verus_keep_ghost)]
use coral_math::index::{lemma_nat_distrib, lemma_row};
use vstd::prelude::*;

verus! {

/// The index in the row of number `i` of the first `s` sections' runs.
// verus-lint: allow(no-new-open-spec): a recursive search, five lines
pub open spec fn entry_of(z: Seq<SectionRun>, i: nat, s: nat) -> nat
    decreases s,
{
    if s == 0 {
        0
    } else if i < section_taken(z, (s - 1) as nat) {
        entry_of(z, i, (s - 1) as nat)
    } else {
        (section_start(z, (s - 1) as nat) + z[s - 1].first + i - section_taken(
            z,
            (s - 1) as nat,
        )) as nat
    }
}

/// Every run lies in its section.
#[verifier::opaque]
pub open spec fn runs_inside(z: Seq<SectionRun>) -> bool {
    forall|s: int| 0 <= s < z.len() ==> (#[trigger] z[s]).first + z[s].count <= z[s].width
}

/// For a row that holds the first `s` sections: how many numbers their runs take, and which.
pub proof fn lemma_taken_runs(z: Seq<SectionRun>, t: Tensor, s: nat)
    requires
        runs_inside(z),
        s <= z.len(),
        section_start(z, s) <= t.len(),
    ensures
        taken_runs(z, t, s).len() == section_taken(z, s),
        forall|i: int|
            0 <= i < section_taken(z, s) ==> #[trigger] taken_runs(z, t, s)[i] == t[entry_of(
                z,
                i as nat,
                s,
            ) as int],
    decreases s,
{
    reveal(runs_inside);
    if s > 0 {
        let p = (s - 1) as nat;
        lemma_taken_runs(z, t, p);
        let run = z[s - 1];
        let at = section_start(z, p) + run.first;
        assert(run.first + run.count <= run.width);
        let (a, b) = (taken_runs(z, t, p), columns_of(t, at, run.count));
        assert(taken_runs(z, t, s) == a + b);
        assert forall|i: int| 0 <= i < section_taken(z, s) implies #[trigger] taken_runs(z, t, s)[i]
            == t[entry_of(z, i as nat, s) as int] by {
            if i < section_taken(z, p) {
                assert((a + b)[i] == a[i]);
            } else {
                assert((a + b)[i] == b[i - a.len()]);
            }
        }
    }
}

/// Each number of the first `s` sections' runs comes from within those sections.
pub proof fn lemma_entry_inside(z: Seq<SectionRun>, i: nat, s: nat)
    requires
        runs_inside(z),
        s <= z.len(),
        i < section_taken(z, s),
    ensures
        entry_of(z, i, s) < section_start(z, s),
    decreases s,
{
    reveal(runs_inside);
    if s > 0 {
        assert(z[s - 1].first + z[s - 1].count <= z[s - 1].width);
        if i < section_taken(z, (s - 1) as nat) {
            lemma_entry_inside(z, i, (s - 1) as nat);
        }
    }
}

/// **The run of section `s` comes after the runs of the sections before it**: what is read there is
/// that run of the row.
pub proof fn lemma_run_taken(z: Seq<SectionRun>, t: Tensor, s: nat, m: nat)
    requires
        runs_inside(z),
        s < m <= z.len(),
        section_start(z, m) <= t.len(),
    ensures
        section_taken(z, s) + z[s as int].count <= section_taken(z, m),
        columns_of(taken_runs(z, t, m), section_taken(z, s), z[s as int].count) == columns_of(
            t,
            section_start(z, s) + z[s as int].first,
            z[s as int].count,
        ),
    decreases m,
{
    reveal(runs_inside);
    let p = (m - 1) as nat;
    let (before, own) = (
        taken_runs(z, t, p),
        columns_of(t, section_start(z, p) + z[m - 1].first, z[m - 1].count),
    );
    assert(z[m - 1].first + z[m - 1].count <= z[m - 1].width);
    lemma_taken_runs(z, t, p);
    assert(taken_runs(z, t, m) == before + own);
    if s < p {
        lemma_run_taken(z, t, s, p);
        assert(columns_of(before + own, section_taken(z, s), z[s as int].count) =~= columns_of(
            before,
            section_taken(z, s),
            z[s as int].count,
        ));
    } else {
        assert(columns_of(before + own, section_taken(z, s), z[s as int].count) =~= own);
    }
}

/// The sections `y` are the sections `z` with every width, first and count times `q`: `y` has `q`
/// elements where `z` has one.
#[verifier::opaque]
pub open spec fn runs_times(y: Seq<SectionRun>, z: Seq<SectionRun>, q: nat) -> bool {
    y.len() == z.len() && forall|s: int|
        0 <= s < z.len() ==> (#[trigger] y[s]).width == z[s].width * q && y[s].first == z[s].first
            * q && y[s].count == z[s].count * q
}

/// The start of section `s` and the count of numbers taken before it are `q` times as large in `y`.
pub proof fn lemma_times_sums(y: Seq<SectionRun>, z: Seq<SectionRun>, q: nat, s: nat)
    requires
        runs_times(y, z, q),
        s <= z.len(),
    ensures
        section_start(y, s) == section_start(z, s) * q,
        section_taken(y, s) == section_taken(z, s) * q,
    decreases s,
{
    reveal(runs_times);
    if s > 0 {
        let p = (s - 1) as nat;
        lemma_times_sums(y, z, q, p);
        assert(y[s - 1].width == z[s - 1].width * q);
        lemma_nat_distrib(section_start(z, s), section_start(z, p), z[s - 1].width, q);
        lemma_nat_distrib(section_taken(z, s), section_taken(z, p), z[s - 1].count, q);
    } else {
        vstd::arithmetic::mul::lemma_mul_basics(q as int);
    }
}

/// **Row `i` of a part of a weight is the whole weight's row `entry_of(z, i, s)`**: number `j` of
/// the one is number `j` of the other, for rows of `q` numbers.
pub proof fn lemma_entry_times(
    y: Seq<SectionRun>,
    z: Seq<SectionRun>,
    q: nat,
    i: nat,
    j: nat,
    s: nat,
)
    requires
        runs_times(y, z, q),
        s <= z.len(),
        i < section_taken(z, s),
        j < q,
    ensures
        entry_of(y, i * q + j, s) == entry_of(z, i, s) * q + j,
    decreases s,
{
    reveal(runs_times);
    if s > 0 {
        let p = (s - 1) as nat;
        let (taken, run) = (section_taken(z, p), z[s - 1]);
        lemma_times_sums(y, z, q, p);
        assert(y[s - 1].first == run.first * q);
        if i < taken {
            coral_math::index::lemma_digits(i, taken, j, q);
            lemma_entry_times(y, z, q, i, j, p);
        } else {
            let d = (i - taken) as nat;
            lemma_nat_distrib(i, taken, d, q);
            let start = section_start(z, p);
            lemma_nat_distrib(start + run.first, start, run.first, q);
            lemma_nat_distrib(start + run.first + d, start + run.first, d, q);
        }
    }
}

/// Row `r` of the value of `section-slice` is the runs of the input's row `r`.
pub proof fn lemma_runs_row(z: Seq<SectionRun>, rows: nat, cols: nat, t: Tensor, r: nat)
    requires
        runs_inside(z),
        section_start(z, z.len()) == cols,
        t.len() == rows * cols,
        r < rows,
    ensures
        taken_runs(z, row(t, cols, r), z.len()).len() == section_taken(z, z.len()),
        row(runs_of_rows(z, rows, cols, t), section_taken(z, z.len()), r) == taken_runs(
            z,
            row(t, cols, r),
            z.len(),
        ),
{
    let f = |r: nat| taken_runs(z, row(t, cols, r), z.len());
    lemma_row(t, rows, cols, r);
    lemma_taken_runs(z, row(t, cols, r), z.len());
    assert(f(r) == taken_runs(z, row(t, cols, r), z.len()));
    lemma_by_row(rows, section_taken(z, z.len()), f, r);
}

/// The value of `section-slice`, number by number: number `i` of row `r` is number `entry_of(i)` of
/// the input's row `r`.
pub proof fn lemma_runs_of_rows(z: Seq<SectionRun>, rows: nat, cols: nat, t: Tensor, r: nat, i: nat)
    requires
        runs_inside(z),
        section_start(z, z.len()) == cols,
        t.len() == rows * cols,
        r < rows,
        i < section_taken(z, z.len()),
    ensures
        entry_of(z, i, z.len()) < cols,
        r * cols + entry_of(z, i, z.len()) < t.len(),
        r * section_taken(z, z.len()) + i < runs_of_rows(z, rows, cols, t).len(),
        runs_of_rows(z, rows, cols, t)[(r * section_taken(z, z.len()) + i) as int] == t[(r * cols
            + entry_of(z, i, z.len())) as int],
{
    let (y, n) = (runs_of_rows(z, rows, cols, t), section_taken(z, z.len()));
    lemma_by_row_lens();
    lemma_row(t, rows, cols, r);
    lemma_row(y, rows, n, r);
    lemma_runs_row(z, rows, cols, t, r);
    lemma_taken_runs(z, row(t, cols, r), z.len());
    lemma_entry_inside(z, i, z.len());
    assert(row(y, n, r)[i as int] == y[(r * n + i) as int]);
    assert(taken_runs(z, row(t, cols, r), z.len())[i as int] == row(t, cols, r)[entry_of(
        z,
        i,
        z.len(),
    ) as int]);
}

} // verus!
