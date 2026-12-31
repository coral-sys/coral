//! The cut of a row by its sections. A part of a row `[q | k | v]` has a run of each section: the
//! units `b[k] .. b[k + 1]` of every section, where a unit has `ws[s]` elements in section `s`. A
//! unit is a key head, for example, or the whole share of one part. It is not a channel of the row,
//! since a part's channels are not a single run of the row.
//!
//! A unit has the same size in each part. So all lengths are those of
//! [`Cuts`](crate::partition::cuts::Cuts) whose unit has the elements of all sections together
//! (`Sections::at`). Only which elements a part holds is different, and `Sections::cut` says that.
#[cfg(verus_keep_ghost)]
use crate::partition::cuts::*;
#[cfg(verus_keep_ghost)]
use coral_op_dense::places::single;
#[cfg(verus_keep_ghost)]
use coral_op_dense::sections::*;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::OpSpec;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
#[cfg(verus_keep_ghost)]
use crate::partition::division::*;
#[cfg(verus_keep_ghost)]
use coral_math::index::{lemma_index_digits, lemma_nat_distrib, lemma_row, row};
#[cfg(verus_keep_ghost)]
use coral_math::partition::{lemma_runs_mono, lemma_runs_wf};
#[cfg(verus_keep_ghost)]
use coral_math::runs::lemma_scale_mono;
#[cfg(verus_keep_ghost)]
use coral_op_dense::copy::columns_of;
#[cfg(verus_keep_ghost)]
use coral_op_dense::places::{lemma_by_row_ext, lemma_by_row_lens};
#[cfg(verus_keep_ghost)]
use coral_op_dense::sections::entries::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::zero_tensor;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{
    lemma_mul_basics, lemma_mul_is_distributive_add, lemma_mul_nonnegative,
    lemma_mul_strictly_positive,
};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The cut
/// How a value of `rows` rows is cut by sections: a unit has `ws[s]` elements in section `s`, and
/// part `k` has units `b[k] .. b[k + 1]` of every section of every row.
pub ghost struct Sections {
    /// The rows.
    pub rows: nat,
    /// Elements of one unit, for each section.
    pub ws: Seq<nat>,
    /// The bounds, in units.
    pub b: Seq<nat>,
}

impl Sections {
    /// The `Cuts` with the same lengths: its unit has the elements of all sections together.
    // verus-lint: allow(no-new-open-spec): names a piece of the split statement; every split's lemma unfolds it
    pub open spec fn at(self) -> Cuts {
        Cuts { rows: self.rows, w: shares_before(self.ws, self.ws.len()), b: self.b }
    }

    /// No section and no part is empty.
    #[verifier::opaque]
    pub open spec fn filled(self) -> bool {
        &&& forall|s: int| 0 <= s < self.ws.len() ==> #[trigger] self.ws[s] >= 1
        &&& forall|k: int| 0 <= k < self.at().n() ==> #[trigger] self.b[k] < self.b[k + 1]
    }

    /// The bounds are runs of the axis, there is a section, and no section and no part is empty.
    // verus-lint: allow(no-new-open-spec): names a piece of the split statement; every split's lemma unfolds it
    pub open spec fn wf(self) -> bool {
        self.at().wf() && self.ws.len() >= 1 && self.filled()
    }

    /// Part `k`'s run of section `s`.
    // verus-lint: allow(no-new-open-spec): names a piece of the split statement; every split's lemma unfolds it
    pub open spec fn run(self, k: int, s: int) -> SectionRun {
        let (own, before) = (
            ((self.b[k + 1] - self.b[k]) * self.ws[s]) as nat,
            self.b[k] * self.ws[s],
        );
        SectionRun { width: self.at().extent() * self.ws[s], first: before, count: own }
    }

    /// Part `k`'s run of each section, which the words of its slice name.
    // verus-lint: allow(no-new-open-spec): names a piece of the split statement; every split's lemma unfolds it
    pub open spec fn runs(self, k: int) -> Seq<SectionRun> {
        Seq::new(self.ws.len(), |s: int| self.run(k, s))
    }

    /// Each section's width and the lengths of the parts' runs of it, which the words of the join
    /// name.
    // verus-lint: allow(no-new-open-spec): names a piece of the split statement; every split's lemma unfolds it
    pub open spec fn shares(self) -> Seq<SectionShares> {
        Seq::new(
            self.ws.len(),
            |s: int|
                SectionShares {
                    width: self.at().extent() * self.ws[s],
                    counts: Seq::new(
                        self.at().n(),
                        |k: int| ((self.b[k + 1] - self.b[k]) * self.ws[s]) as nat,
                    ),
                },
        )
    }

    /// Part `k` of `t`.
    // verus-lint: allow(no-new-open-spec): names a piece of the split statement; every split's lemma unfolds it
    pub open spec fn cut(self, t: Tensor, k: int) -> Tensor {
        runs_of_rows(self.runs(k), self.rows, self.at().width(), t)
    }

    /// The same cut for a value that has `q` elements for each one of this value. A weight is such
    /// a value: it has a row of `q` elements for each number of the result's row.
    // verus-lint: allow(no-new-open-spec): names a piece of the split statement; every split's lemma unfolds it
    pub open spec fn times(self, q: nat) -> Sections {
        Sections { ws: self.ws.map_values(|w: nat| w * q), ..self }
    }
}

// ---------------------------------------------------------------- Lengths
/// The same cut of a value with another number of rows is well formed too, with the same widths.
pub proof fn lemma_other_rows(z: Sections, rows: nat)
    requires
        z.wf(),
    ensures
        (Sections { rows, ..z }).wf(),
        (Sections { rows, ..z }).at().width() == z.at().width(),
        (Sections { rows, ..z }).at().n() == z.at().n(),
{
    reveal(Sections::filled);
}

/// The slice and the join agree on the first `s` sections: how wide they are together, and how many
/// elements part `k` has in them.
pub proof fn lemma_section_sums(z: Sections, k: int, s: nat)
    requires
        z.wf(),
        0 <= k < z.at().n(),
        s <= z.ws.len(),
    ensures
        section_start(z.runs(k), s) == z.at().extent() * shares_before(z.ws, s),
        section_taken(z.runs(k), s) == (z.b[k + 1] - z.b[k]) * shares_before(z.ws, s),
        shares_start(z.shares(), s) == z.at().extent() * shares_before(z.ws, s),
        shares_of(z.shares(), k, s) == section_taken(z.runs(k), s),
    decreases s,
{
    lemma_cut_bounds(z.at(), k);
    let (e, m) = (z.at().extent(), (z.b[k + 1] - z.b[k]) as nat);
    if s == 0 {
        lemma_mul_basics(e as int);
        lemma_mul_basics(m as int);
    } else {
        let p = (s - 1) as nat;
        lemma_section_sums(z, k, p);
        let (a, w) = (shares_before(z.ws, p), z.ws[s - 1]);
        lemma_mul_is_distributive_add(e as int, a as int, w as int);
        lemma_mul_is_distributive_add(m as int, a as int, w as int);
        lemma_mul_nonnegative(m as int, w as int);
        assert(z.runs(k)[s - 1].width == e * w && z.runs(k)[s - 1].count == m * w);
        assert(z.shares()[s - 1].width == e * w && z.shares()[s - 1].counts[k] == m * w);
    }
}

/// The first `k` parts together have as many elements of section `s` as it has before part `k`'s
/// first unit.
proof fn lemma_shares_before(z: Sections, s: int, k: nat)
    requires
        z.wf(),
        0 <= s < z.ws.len(),
        k <= z.at().n(),
    ensures
        shares_before(z.shares()[s].counts, k) == z.b[k as int] * z.ws[s],
    decreases k,
{
    if k == 0 {
        lemma_runs_wf(z.b, z.at().n());
        lemma_mul_basics(z.ws[s] as int);
    } else {
        let p = (k - 1) as nat;
        lemma_shares_before(z, s, p);
        lemma_cut_bounds(z.at(), p as int);
        assert(z.shares()[s].counts[k - 1] == (z.b[k as int] - z.b[p as int]) * z.ws[s]);
        lemma_scale_mono(z.b[p as int], z.b[k as int], z.ws[s]);
    }
}

/// **The words of the slices and of the join are valid**: every run lies in its section and is not
/// empty, the parts' runs fill each section, and the sections add up to the row.
pub proof fn lemma_section_words(z: Sections, k: int)
    requires
        z.wf(),
        0 <= k < z.at().n(),
    ensures
        runs_inside(z.runs(k)) && runs_fit(z.runs(k), z.at().width()),
        section_start(z.runs(k), z.ws.len()) == z.at().width(),
        section_taken(z.runs(k), z.ws.len()) == z.at().part_width(k),
        shares_fit(z.shares(), z.at().n(), z.at().width()),
        shares_of(z.shares(), k, z.ws.len()) == z.at().part_width(k),
{
    reveal(Sections::filled);
    reveal(runs_inside);
    reveal(runs_fit);
    reveal(shares_fit);
    reveal(shares_fill);
    let (c, runs) = (z.at(), z.runs(k));
    let n = c.n();
    lemma_section_sums(z, k, z.ws.len());
    lemma_cut_bounds(c, k);
    assert forall|s: int| 0 <= s < runs.len() implies (#[trigger] runs[s]).count >= 1
        && runs[s].first + runs[s].count <= runs[s].width by {
        let w = z.ws[s];
        assert(z.b[k] < z.b[k + 1]);
        lemma_mul_strictly_positive((z.b[k + 1] - z.b[k]) as int, w as int);
        lemma_nat_distrib(z.b[k + 1], z.b[k], (z.b[k + 1] - z.b[k]) as nat, w);
        lemma_scale_mono(z.b[k + 1], c.extent(), w);
    }
    assert forall|s: int| 0 <= s < z.ws.len() implies shares_fill(#[trigger] z.shares()[s], n) by {
        lemma_shares_before(z, s, n);
        assert forall|j: int| 0 <= j < n implies #[trigger] z.shares()[s].counts[j] >= 1 by {
            assert(z.b[j] < z.b[j + 1]);
            lemma_mul_strictly_positive((z.b[j + 1] - z.b[j]) as int, z.ws[s] as int);
        }
    }
}

// ---------------------------------------------------------------- What a part holds
/// Where number `i` of a row of part `k` stands in the whole row.
// verus-lint: allow(no-new-open-spec): names a piece of the split statement; every split's lemma unfolds it
pub open spec fn part_entry(z: Sections, k: int, i: nat) -> nat {
    entry_of(z.runs(k), i, z.ws.len())
}

/// Number `i` of row `r` of a part is number `part_entry` of the value's row `r`.
pub proof fn lemma_section_cut(z: Sections, t: Tensor, k: int, r: nat, i: nat)
    requires
        z.wf(),
        0 <= k < z.at().n(),
        t.len() == z.rows * z.at().width(),
        r < z.rows,
        i < z.at().part_width(k),
    ensures
        part_entry(z, k, i) < z.at().width(),
        r * z.at().width() + part_entry(z, k, i) < t.len(),
        r * z.at().part_width(k) + i < z.cut(t, k).len(),
        z.cut(t, k)[(r * z.at().part_width(k) + i) as int] == t[(r * z.at().width() + part_entry(
            z,
            k,
            i,
        )) as int],
{
    lemma_section_words(z, k);
    lemma_runs_of_rows(z.runs(k), z.rows, z.at().width(), t, r, i);
}

/// The length of a part.
pub proof fn lemma_section_cut_len(z: Sections, t: Tensor, k: int)
    requires
        z.wf(),
        0 <= k < z.at().n(),
    ensures
        z.cut(t, k).len() == z.rows * z.at().part_width(k),
{
    lemma_section_words(z, k);
    lemma_by_row_lens();
}

/// Number `i` of row `r` of `y` is the number of `t` that part `k` has at that place.
// verus-lint: allow(no-new-open-spec): names a piece of the split statement; every split's lemma unfolds it
pub open spec fn same_number(z: Sections, t: Tensor, k: int, y: Tensor, r: nat, i: nat) -> bool {
    y[(r * z.at().part_width(k) + i) as int] == t[(r * z.at().width() + part_entry(z, k, i)) as int]
}

/// **A tensor of the part's length that has the part's number at every place is the part.**
pub proof fn lemma_section_cut_is(z: Sections, t: Tensor, k: int, y: Tensor)
    requires
        z.wf(),
        0 <= k < z.at().n(),
        t.len() == z.rows * z.at().width(),
        y.len() == z.rows * z.at().part_width(k),
        forall|r: nat, i: nat|
            r < z.rows && i < z.at().part_width(k) ==> #[trigger] same_number(z, t, k, y, r, i),
    ensures
        z.cut(t, k) == y,
{
    let v = z.at().part_width(k);
    lemma_section_cut_len(z, t, k);
    assert forall|j: int| 0 <= j < y.len() implies z.cut(t, k)[j] == y[j] by {
        lemma_index_digits(j as nat, z.rows, v);
        let (r, i) = ((j / v as int) as nat, (j % v as int) as nat);
        lemma_section_cut(z, t, k, r, i);
        assert(same_number(z, t, k, y, r, i));
    }
    assert(z.cut(t, k) =~= y);
}

/// The cut as a [`Division`], the form in which the lemmas for every kind of split take it.
// verus-lint: allow(no-new-open-spec): names a piece of the split statement; every split's lemma unfolds it
pub open spec fn by_sections(z: Sections) -> Division {
    Division { at: z.at(), cut: |t: Tensor, k: int| z.cut(t, k) }
}

/// The division `by_sections` is well formed: a part of zeros is zeros.
pub proof fn lemma_by_sections(z: Sections)
    requires
        z.wf(),
    ensures
        by_sections(z).wf(),
{
    reveal(Division::keeps_zeros);
    let d = by_sections(z);
    assert forall|k: int| 0 <= k < d.at.n() implies #[trigger] (d.cut)(zero_tensor(d.len()), k)
        == zero_tensor(d.part_len(k)) by {
        let t = zero_tensor(d.len());
        assert forall|r: nat, i: nat|
            r < z.rows && i < z.at().part_width(k) implies #[trigger] same_number(
            z,
            t,
            k,
            zero_tensor(d.part_len(k)),
            r,
            i,
        ) by {
            lemma_section_cut(z, t, k, r, i);
            lemma_section_cut_len(z, t, k);
        }
        lemma_section_cut_is(z, t, k, zero_tensor(d.part_len(k)));
    }
}

// ---------------------------------------------------------------- The parts put back
/// The units of section `s` before `b[k]` end inside the section, and the section ends inside the
/// row.
proof fn lemma_section_inside(z: Sections, s: nat, k: nat)
    requires
        z.wf(),
        s < z.ws.len(),
        k <= z.at().n(),
    ensures
        ({
            let (start, end) = (shares_start(z.shares(), s), shares_start(z.shares(), s + 1));
            &&& end == start + z.at().extent() * z.ws[s as int]
            &&& z.b[k as int] * z.ws[s as int] <= z.at().extent() * z.ws[s as int]
            &&& end <= z.at().width()
        }),
{
    assert(z.shares()[s as int].width == z.at().extent() * z.ws[s as int]);
    lemma_section_sums(z, 0, z.ws.len());
    lemma_starts_mono(z.shares(), s + 1, z.ws.len());
    lemma_runs_mono(z.b, z.at().n(), k, z.at().n());
    lemma_scale_mono(z.b[k as int], z.at().extent(), z.ws[s as int]);
}

/// Part `j`'s run of section `s`, read from the part's row where the join reads it, is the units
/// `b[j] .. b[j + 1]` of that section.
proof fn lemma_part_run(z: Sections, y: Tensor, s: nat, j: int)
    requires
        z.wf(),
        y.len() == z.at().width(),
        s < z.ws.len(),
        0 <= j < z.at().n(),
    ensures
        ({
            let (start, w) = (shares_start(z.shares(), s), z.ws[s as int]);
            &&& z.b[j] * w <= z.b[j + 1] * w
            &&& columns_of(
                taken_runs(z.runs(j), y, z.ws.len()),
                shares_of(z.shares(), j, s),
                z.shares()[s as int].counts[j],
            ) == y.subrange((start + z.b[j] * w) as int, (start + z.b[j + 1] * w) as int)
        }),
{
    let (runs, w) = (z.runs(j), z.ws[s as int]);
    lemma_cut_bounds(z.at(), j);
    lemma_scale_mono(z.b[j], z.b[j + 1], w);
    lemma_section_words(z, j);
    lemma_section_sums(z, j, s);
    assert(runs[s as int] == SectionRun {
        width: z.at().extent() * w,
        first: z.b[j] * w,
        count: ((z.b[j + 1] - z.b[j]) * w) as nat,
    });
    assert(z.shares()[s as int].counts[j] == runs[s as int].count);
    lemma_run_taken(runs, y, s, z.ws.len());
}

/// **Section `s` of a part's row is the part's units of that section**, for a value of one row. In
/// the part's row it comes after the part's units of the sections before it.
pub proof fn lemma_part_section(z: Sections, t: Tensor, k: int, s: nat)
    requires
        z.wf() && z.rows == 1,
        0 <= k < z.at().n(),
        t.len() == z.at().width(),
        s < z.ws.len(),
    ensures
        ({
            let (m, w, before) = (
                (z.b[k + 1] - z.b[k]) as nat,
                z.ws[s as int],
                shares_before(z.ws, s),
            );
            let (at, from) = (m * before, z.at().extent() * before + z.b[k] * w);
            &&& z.cut(t, k).len() == z.at().part_width(k)
            &&& at + m * w <= z.cut(t, k).len()
            &&& from + m * w <= t.len() && z.at().extent() * before + z.at().extent() * w <= t.len()
            &&& z.cut(t, k).subrange(at as int, (at + m * w) as int) == t.subrange(
                from as int,
                (from + m * w) as int,
            )
        }),
{
    let (runs, p, w, m) = (z.runs(k), z.cut(t, k), z.ws[s as int], (z.b[k + 1] - z.b[k]) as nat);
    let (cols, own) = (z.at().width(), z.at().part_width(k));
    lemma_section_words(z, k);
    lemma_section_sums(z, k, s);
    lemma_section_cut_len(z, t, k);
    lemma_mul_basics(cols as int);
    lemma_mul_basics(own as int);
    lemma_runs_row(runs, 1, cols, t, 0);
    lemma_only_row(t, cols);
    lemma_only_row(p, own);
    lemma_run_taken(runs, t, s, z.ws.len());
    lemma_section_inside(z, s, (k + 1) as nat);
    lemma_cut_bounds(z.at(), k);
    lemma_nat_distrib(z.b[k + 1], z.b[k], m, w);
    assert(runs[s as int] == SectionRun {
        width: z.at().extent() * w,
        first: z.b[k] * w,
        count: m * w,
    });
}

/// The first `k` parts' runs of section `s`, joined, are that section up to part `k`'s first unit.
proof fn lemma_joined_section(z: Sections, y: Tensor, parts: Seq<Tensor>, s: nat, k: nat)
    requires
        z.wf(),
        y.len() == z.at().width(),
        s < z.ws.len(),
        k <= z.at().n(),
        parts.len() == z.at().n(),
        forall|j: int|
            0 <= j < z.at().n() ==> #[trigger] parts[j] == taken_runs(z.runs(j), y, z.ws.len()),
    ensures
        ({
            let start = shares_start(z.shares(), s);
            &&& start + z.b[k as int] * z.ws[s as int] <= shares_start(z.shares(), s + 1) <= y.len()
            &&& joined_section(z.shares(), parts, s, k) == y.subrange(
                start as int,
                (start + z.b[k as int] * z.ws[s as int]) as int,
            )
        }),
    decreases k,
{
    let (start, w) = (shares_start(z.shares(), s), z.ws[s as int]);
    lemma_section_inside(z, s, k);
    if k == 0 {
        lemma_runs_wf(z.b, z.at().n());
        lemma_mul_basics(w as int);
        assert(joined_section(z.shares(), parts, s, k) =~= y.subrange(start as int, start as int));
    } else {
        let j = k - 1;
        lemma_joined_section(z, y, parts, s, j as nat);
        lemma_part_run(z, y, s, j);
        let (from, mid, to) = (
            start as int,
            (start + z.b[j] * w) as int,
            (start + z.b[k as int] * w) as int,
        );
        assert(parts[j] == taken_runs(z.runs(j), y, z.ws.len()));
        assert(joined_section(z.shares(), parts, s, k) == y.subrange(from, mid) + y.subrange(
            mid,
            to,
        ));
        assert(y.subrange(from, mid) + y.subrange(mid, to) =~= y.subrange(from, to));
    }
}

/// The sections' starts never decrease.
proof fn lemma_starts_mono(z: Seq<SectionShares>, s: nat, m: nat)
    requires
        s <= m,
    ensures
        shares_start(z, s) <= shares_start(z, m),
    decreases m,
{
    if s < m {
        lemma_starts_mono(z, s, (m - 1) as nat);
    }
}

/// The first `s` sections, put back from the parts, are the row up to the start of section `s`.
proof fn lemma_joined_sections(z: Sections, y: Tensor, parts: Seq<Tensor>, s: nat)
    requires
        z.wf(),
        y.len() == z.at().width(),
        s <= z.ws.len(),
        parts.len() == z.at().n(),
        forall|j: int|
            0 <= j < z.at().n() ==> #[trigger] parts[j] == taken_runs(z.runs(j), y, z.ws.len()),
    ensures
        shares_start(z.shares(), s) <= y.len(),
        joined_sections(z.shares(), parts, s) == y.subrange(0, shares_start(z.shares(), s) as int),
    decreases s,
{
    lemma_section_sums(z, 0, z.ws.len());
    lemma_starts_mono(z.shares(), s, z.ws.len());
    if s == 0 {
        assert(joined_sections(z.shares(), parts, s) =~= y.subrange(0, 0));
    } else {
        let p = (s - 1) as nat;
        lemma_joined_sections(z, y, parts, p);
        lemma_joined_section(z, y, parts, p, z.at().n());
        assert(z.shares()[p as int].width == z.at().extent() * z.ws[p as int]);
        assert(joined_sections(z.shares(), parts, s) =~= y.subrange(
            0,
            shares_start(z.shares(), s) as int,
        ));
    }
}

/// **The join of the parts of `t` is `t`, number for number.**
pub proof fn lemma_sections_join(z: Sections, w: Seq<nat>, t: Tensor, ins: Seq<Seq<Tensor>>)
    requires
        z.wf(),
        w[0] == z.rows && w[1] == z.at().width() && w[2] == z.at().n() && section_shares(w)
            == z.shares(),
        t.len() == z.rows * z.at().width(),
        single(ins, z.at().n()),
        forall|k: int| 0 <= k < z.at().n() ==> (#[trigger] ins[k])[0] == z.cut(t, k),
    ensures
        SectionConcat::exact(w, ins) == Some(t),
{
    reveal(section_concat_exact);
    let (c, shares, m) = (z.at(), z.shares(), z.ws.len());
    let (n, cols) = (c.n(), c.width());
    lemma_section_words(z, 0);
    assert forall|k: int| 0 <= k < n implies (#[trigger] ins[k])[0].len() == z.rows * shares_of(
        shares,
        k,
        m,
    ) by {
        lemma_section_words(z, k);
        lemma_section_cut_len(z, t, k);
    }
    lemma_section_sums(z, 0, m);
    let words = section_shares(w);
    let f = |r: nat| joined_sections(words, rows_at(words, w[2], ins, r), words.len());
    let g = |r: nat| row(t, cols, r);
    assert forall|r: nat| r < z.rows implies #[trigger] f(r) == g(r) by {
        let y = row(t, cols, r);
        lemma_row(t, z.rows, cols, r);
        let parts = rows_at(shares, n, ins, r);
        assert forall|j: int| 0 <= j < n implies #[trigger] parts[j] == taken_runs(
            z.runs(j),
            y,
            m,
        ) by {
            lemma_section_words(z, j);
            lemma_runs_row(z.runs(j), z.rows, cols, t, r);
            assert(ins[j][0] == z.cut(t, j));
        }
        lemma_joined_sections(z, y, parts, m);
        assert(shares_start(shares, m) == cols);
        assert(y.subrange(0, cols as int) =~= y);
    }
    lemma_by_row_ext(z.rows, cols, f, g);
    lemma_rows_rebuild(t, z.rows, cols);
}

} // verus!
