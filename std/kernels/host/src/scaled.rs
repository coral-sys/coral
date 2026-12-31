//! **A part of a weight of codes and scales, cut on the host.** The weight is matrices of codes,
//! one behind another, with lines of `line` numbers; behind all the codes stand the scales, one for
//! each block of `down` lines and `along` numbers of a line, row by row of blocks.
//!
//! A part keeps a run of the numbers of each line, or a run of whole lines, and only whole blocks.
//! Its codes are one cut (`HostSlice`) and its scales are another ([`scales_of`]). So the part is
//! again codes with scales behind them, and each number of it reads the code and the scale that it
//! reads in the whole (`lemma_scale_taken`, `lemma_number_taken`): the same number, in any format.
//! A run that begins or ends inside a block has no scales of its own and is refused.
use crate::slice::{HostSlice, SliceRun};
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use {
    crate::slice::{lemma_cuts_inside, lemma_part_byte, slice_byte, slice_elem},
    coral_math::index::{lemma_digits, lemma_index_digits, lemma_nat_distrib, lemma_split_digits},
    coral_op_dense::sections::entries::{
        entry_of, lemma_entry_inside, lemma_entry_times, lemma_times_sums, runs_times,
    },
    coral_op_dense::sections::SectionRun,
    vstd::arithmetic::{
        div_mod::{lemma_div_denominator, lemma_fundamental_div_mod, lemma_mod_multiples_vanish},
        mul::{lemma_mul_basics, lemma_mul_is_associative, lemma_mul_is_commutative},
    },
};

verus! {

/// **Which numbers share a scale**: blocks of `down` lines and `along` numbers of each, in a matrix
/// whose lines have `line` numbers.
#[derive(Clone, Copy)]
pub struct ScaleBlocks {
    /// The numbers of a line.
    pub line: usize,
    /// The lines of a block.
    pub down: usize,
    /// The numbers of a block in one line.
    pub along: usize,
}

impl ScaleBlocks {
    /// A line is whole blocks.
    // verus-lint: allow(no-new-open-spec): four comparisons
    pub open spec fn ok(self) -> bool {
        self.line >= 1 && self.down >= 1 && self.along >= 1 && self.line % self.along == 0
    }

    /// The numbers of a row of blocks.
    // verus-lint: allow(no-new-open-spec): one product
    pub open spec fn band(self) -> nat {
        self.line as nat * self.down as nat
    }

    /// The scales of a row of blocks.
    // verus-lint: allow(no-new-open-spec): one division
    pub open spec fn scales_per_block_row(self) -> nat {
        self.line as nat / self.along as nat
    }
}

/// **The scale of number `e`** in matrices whose lines have `line` numbers, with blocks as `b`
/// says: the one in the row of blocks of its line, at the block of its place in the line.
// verus-lint: allow(no-new-open-spec): the place of a scale, for a contract's own words
pub open spec fn scale_of(line: nat, b: ScaleBlocks, e: int) -> int {
    (e / line as int / b.down as int) * (line as int / b.along as int) + e % line as int
        / b.along as int
}

/// Every section, first and count is a multiple of `q`.
#[verifier::opaque]
pub open spec fn runs_whole(z: Seq<SectionRun>, q: nat) -> bool {
    forall|k: int|
        0 <= k < z.len() ==> (#[trigger] z[k]).width % q == 0 && z[k].first % q == 0 && z[k].count
            % q == 0
}

/// The runs in units of `q`, each unit `g` elements.
// verus-lint: allow(no-new-open-spec): three numbers of each run
pub open spec fn runs_by(z: Seq<SectionRun>, q: nat, g: nat) -> Seq<SectionRun> {
    z.map_values(
        |r: SectionRun|
            SectionRun { width: r.width / q * g, first: r.first / q * g, count: r.count / q * g },
    )
}

/// The part keeps a run of the numbers of each line, in whole blocks.
// verus-lint: allow(no-new-open-spec): three conditions
pub open spec fn by_columns(s: HostSlice, b: ScaleBlocks) -> bool {
    s.columns == b.line && s.rows % b.down == 0 && runs_whole(s.cuts(), b.along as nat)
}

/// The part keeps whole lines, in whole rows of blocks.
// verus-lint: allow(no-new-open-spec): a name for one condition
pub open spec fn by_lines(s: HostSlice, b: ScaleBlocks) -> bool {
    runs_whole(s.cuts(), b.band())
}

/// The numbers of a line of the part.
// verus-lint: allow(no-new-open-spec): one of two numbers
pub open spec fn part_line(s: HostSlice, b: ScaleBlocks) -> nat {
    if by_columns(s, b) {
        s.kept()
    } else {
        b.line as nat
    }
}

/// **`t` cuts the scales of the numbers that `s` keeps.**
#[verifier::opaque]
pub open spec fn scales_cut(s: HostSlice, b: ScaleBlocks, t: HostSlice) -> bool {
    &&& b.ok() && t.wf()
    &&& if by_columns(s, b) {
        t.rows == s.rows / b.down && t.cuts() == runs_by(s.cuts(), b.along as nat, 1)
    } else {
        by_lines(s, b) && t.rows == s.rows && t.cuts() == runs_by(
            s.cuts(),
            b.band(),
            b.scales_per_block_row(),
        )
    }
}

// ---------------------------------------------------------------- The cut
/// Whether the runs are whole in units of `q`.
#[allow(clippy::manual_is_multiple_of, reason = "Verus has no specification for is_multiple_of")]
pub(crate) fn runs_are_whole(s: &HostSlice, q: usize) -> (r: bool)
    requires
        q >= 1,
    ensures
        r == runs_whole(s.cuts(), q as nat),
{
    proof {
        reveal(runs_whole);
    }
    let mut k: usize = 0;
    while k < s.runs.len()
        invariant
            k <= s.runs@.len(),
            q >= 1,
            forall|i: int|
                0 <= i < k ==> (#[trigger] s.cuts()[i]).width % (q as nat) == 0 && s.cuts()[i].first
                    % (q as nat) == 0 && s.cuts()[i].count % (q as nat) == 0,
        decreases s.runs@.len() - k,
    {
        let run = &s.runs[k];
        let whole = run.section % q == 0 && run.first % q == 0 && run.count % q == 0;
        assert(s.cuts()[k as int] == SectionRun {
            width: run.section as nat,
            first: run.first as nat,
            count: run.count as nat,
        });
        if !whole {
            proof {
                reveal(runs_whole);
            }
            return false;
        }
        k += 1;
    }
    true
}

/// The runs in units of `q`, each unit `g` elements. `None`: a size does not fit.
fn runs_in(s: &HostSlice, q: usize, g: usize) -> (r: Option<Vec<SliceRun>>)
    requires
        q >= 1,
    ensures
        r matches Some(v) ==> v@.map_values(
            |r: SliceRun|
                SectionRun {
                    width: r.section as nat,
                    first: r.first as nat,
                    count: r.count as nat,
                },
        ) == runs_by(s.cuts(), q as nat, g as nat),
{
    let mut out: Vec<SliceRun> = Vec::with_capacity(s.runs.len());
    let mut k: usize = 0;
    while k < s.runs.len()
        invariant
            k <= s.runs@.len() && out@.len() == k,
            q >= 1,
            forall|i: int|
                0 <= i < k ==> {
                    let run = s.runs@[i];
                    &&& (#[trigger] out@[i]).section == run.section / q * g && out@[i].first
                        == run.first / q * g && out@[i].count == run.count / q * g
                },
        decreases s.runs@.len() - k,
    {
        let run = &s.runs[k];
        let (section, first, count) = (
            (run.section / q).checked_mul(g)?,
            (run.first / q).checked_mul(g)?,
            (run.count / q).checked_mul(g)?,
        );
        out.push(SliceRun { section, first, count });
        k += 1;
    }
    let ghost made = out@.map_values(
        |r: SliceRun|
            SectionRun { width: r.section as nat, first: r.first as nat, count: r.count as nat },
    );
    assert(made =~= runs_by(s.cuts(), q as nat, g as nat));
    Some(out)
}

/// **The cut of the scales that belongs to the cut `s` of the codes**, `width` bytes a scale.
/// `None`: the runs do not fit, a line is no whole blocks, a run begins or ends inside a block, or
/// a size does not fit.
#[allow(clippy::manual_is_multiple_of, reason = "Verus has no specification for is_multiple_of")]
pub fn scales_of(s: &HostSlice, b: &ScaleBlocks, width: usize) -> (r: Option<HostSlice>)
    ensures
        r matches Some(t) ==> s.wf() && scales_cut(*s, *b, t) && t.width == width,
{
    s.fits().ok()?;
    if b.line == 0 || b.down == 0 || b.along == 0 || b.line % b.along != 0 {
        return None;
    }
    proof {
        reveal(scales_cut);
    }
    let columns = s.columns == b.line && s.rows % b.down == 0 && runs_are_whole(s, b.along);
    let t = if columns {
        HostSlice {
            rows: s.rows / b.down,
            columns: b.line / b.along,
            runs: runs_in(s, b.along, 1)?,
            width,
        }
    } else {
        let band = b.line.checked_mul(b.down)?;
        proof {
            vstd::arithmetic::mul::lemma_mul_strictly_positive(b.line as int, b.down as int);
        }
        if !runs_are_whole(s, band) {
            return None;
        }
        let side = b.line / b.along;
        HostSlice {
            rows: s.rows,
            columns: (s.columns / band).checked_mul(side)?,
            runs: runs_in(s, band, side)?,
            width,
        }
    };
    t.fits().ok()?;
    Some(t)
}

// ---------------------------------------------------------------- Each number keeps its scale
/// Runs that are whole in units of `q` are `q` times the runs in units.
proof fn lemma_runs_by(z: Seq<SectionRun>, q: nat, g: nat)
    requires
        runs_whole(z, q),
        q >= 1,
    ensures
        runs_times(z, runs_by(z, q, 1), q),
        runs_times(runs_by(z, q, g), runs_by(z, q, 1), g),
{
    reveal(runs_whole);
    reveal(runs_times);
    let one = runs_by(z, q, 1);
    assert forall|k: int| 0 <= k < z.len() implies (#[trigger] z[k]).width == one[k].width * q
        && z[k].first == one[k].first * q && z[k].count == one[k].count * q by {
        lemma_units_back(z[k].width, q);
        lemma_units_back(z[k].first, q);
        lemma_units_back(z[k].count, q);
    }
    assert forall|k: int| 0 <= k < one.len() implies (#[trigger] runs_by(z, q, g)[k]).width
        == one[k].width * g && runs_by(z, q, g)[k].first == one[k].first * g && runs_by(
        z,
        q,
        g,
    )[k].count == one[k].count * g by {
        lemma_mul_basics((z[k].width / q) as int);
        lemma_mul_basics((z[k].first / q) as int);
        lemma_mul_basics((z[k].count / q) as int);
    }
}

/// A multiple of `q` is so many times `q`.
proof fn lemma_units_back(n: nat, q: nat)
    requires
        q >= 1,
        n % q == 0,
    ensures
        n == n / q * 1 * q,
{
    lemma_fundamental_div_mod(n as int, q as int);
    lemma_mul_is_commutative(q as int, (n / q) as int);
    lemma_mul_basics((n / q) as int);
}

/// The scale of number `o` of row `n` of blocks.
proof fn lemma_in_band(b: ScaleBlocks, n: nat, o: nat)
    requires
        b.ok(),
        o < b.band(),
    ensures
        scale_of(b.line as nat, b, (n * b.band() + o) as int) == n * b.scales_per_block_row() + o
            % b.line as nat / b.along as nat,
        o % b.line as nat / (b.along as nat) < b.scales_per_block_row(),
{
    let (l, d, a, x) = (b.line as nat, b.down as nat, b.along as nat, n * b.band() + o);
    vstd::arithmetic::mul::lemma_mul_strictly_positive(l as int, d as int);
    lemma_div_denominator(x as int, l as int, d as int);
    lemma_split_digits(n, o, b.band());
    assert(x as int % l as int == o as int % l as int) by {
        lemma_mul_is_associative(l as int, d as int, n as int);
        lemma_mul_is_commutative(b.band() as int, n as int);
        lemma_mod_multiples_vanish((d * n) as int, o as int, l as int);
    }
    lemma_units_back(l, a);
    lemma_mul_basics((l / a) as int);
    lemma_index_digits(o % l, b.scales_per_block_row(), a);
}

/// The lemma below for a part of the numbers of each line.
proof fn lemma_taken_in_lines(s: HostSlice, b: ScaleBlocks, t: HostSlice, e: int)
    requires
        s.wf(),
        scales_cut(s, b, t),
        by_columns(s, b),
        0 <= e < s.part(),
    ensures
        0 <= scale_of(part_line(s, b), b, e) < t.part(),
        slice_elem(t, scale_of(part_line(s, b), b, e)) == scale_of(
            b.line as nat,
            b,
            slice_elem(s, e),
        ),
{
    reveal(scales_cut);
    reveal(slice_elem);
    reveal(HostSlice::kept);
    let (y, z, q, m) = (s.cuts(), t.cuts(), b.along as nat, s.cuts().len());
    let (kept, few, line, side) = (s.kept(), t.kept(), s.columns as nat, t.columns as nat);
    lemma_runs_by(y, q, 1);
    lemma_times_sums(y, z, q, m);
    lemma_cuts_inside(s);
    lemma_cuts_inside(t);
    assert(kept == few * q && line == side * q);
    lemma_index_digits(e as nat, s.rows as nat, kept);
    let (row, i) = (e as nat / kept, e as nat % kept);
    lemma_index_digits(i, few, q);
    let (j, h) = (i / q, i % q);
    lemma_entry_times(y, z, q, j, h, m);
    lemma_entry_inside(y, i, m);
    let at = entry_of(z, j, m);
    // Where it stands in the whole.
    lemma_split_digits(row, entry_of(y, i, m), line);
    lemma_split_digits(at, h, q);
    lemma_split_digits(side, 0, q);
    lemma_split_digits(few, 0, q);
    // Its row of blocks is one of the scales'.
    lemma_units_back(s.rows as nat, b.down as nat);
    lemma_mul_basics((s.rows / b.down) as int);
    lemma_index_digits(row, t.rows as nat, b.down as nat);
    lemma_digits(row / b.down as nat, t.rows as nat, j, few);
    lemma_split_digits(row / b.down as nat, j, few);
}

/// The lemma below for a part of whole lines.
proof fn lemma_taken_in_bands(s: HostSlice, b: ScaleBlocks, t: HostSlice, e: int)
    requires
        s.wf(),
        scales_cut(s, b, t),
        !by_columns(s, b),
        0 <= e < s.part(),
    ensures
        0 <= scale_of(part_line(s, b), b, e) < t.part(),
        slice_elem(t, scale_of(part_line(s, b), b, e)) == scale_of(
            b.line as nat,
            b,
            slice_elem(s, e),
        ),
{
    reveal(scales_cut);
    reveal(slice_elem);
    reveal(HostSlice::kept);
    let (y, z, q, g, m) = (s.cuts(), t.cuts(), b.band(), b.scales_per_block_row(), s.cuts().len());
    let one = runs_by(y, q, 1);
    vstd::arithmetic::mul::lemma_mul_strictly_positive(b.line as int, b.down as int);
    lemma_runs_by(y, q, g);
    lemma_times_sums(y, one, q, m);
    lemma_times_sums(z, one, g, m);
    lemma_cuts_inside(s);
    lemma_cuts_inside(t);
    // Rows of blocks that a row of the cut has, and that it keeps.
    let (all, few) = (
        coral_op_dense::sections::section_start(one, m),
        coral_op_dense::sections::section_taken(one, m),
    );
    assert(s.kept() == few * q && s.columns == all * q && t.kept() == few * g && t.columns == all
        * g);
    lemma_index_digits(e as nat, s.rows as nat, s.kept());
    let (row, i) = (e as nat / s.kept(), e as nat % s.kept());
    lemma_index_digits(i, few, q);
    let (j, o) = (i / q, i % q);
    let h = o % b.line as nat / b.along as nat;
    let at = entry_of(one, j, m);
    lemma_entry_times(y, one, q, j, o, m);
    // In the whole it is number `o` of row `row * all + at` of blocks, in the part of row
    // `row * few + j`.
    lemma_mul_is_associative(row as int, all as int, q as int);
    lemma_mul_is_associative(row as int, few as int, q as int);
    lemma_nat_distrib(row * all + at, row * all, at, q);
    lemma_nat_distrib(row * few + j, row * few, j, q);
    assert(slice_elem(s, e) == (row * all + at) * q + o);
    assert(e == (row * few + j) * q + o);
    lemma_in_band(b, row * all + at, o);
    lemma_in_band(b, row * few + j, o);
    // The same places among the scales.
    lemma_entry_times(z, one, g, j, h, m);
    lemma_mul_is_associative(row as int, all as int, g as int);
    lemma_mul_is_associative(row as int, few as int, g as int);
    lemma_nat_distrib(row * all + at, row * all, at, g);
    lemma_nat_distrib(row * few + j, row * few, j, g);
    lemma_digits(j, few, h, g);
    lemma_digits(row, s.rows as nat, j * g + h, t.kept());
    lemma_split_digits(row, j * g + h, t.kept());
}

/// **Each number of the part reads the scale that it reads in the whole**: number `e` of the part
/// is number `slice_elem(s, e)` of the whole, and the scale at its own place among the part's
/// scales is the whole's at that number's.
pub proof fn lemma_scale_taken(s: HostSlice, b: ScaleBlocks, t: HostSlice, e: int)
    requires
        s.wf(),
        scales_cut(s, b, t),
        0 <= e < s.part(),
    ensures
        0 <= scale_of(part_line(s, b), b, e) < t.part(),
        slice_elem(t, scale_of(part_line(s, b), b, e)) == scale_of(
            b.line as nat,
            b,
            slice_elem(s, e),
        ),
{
    if by_columns(s, b) {
        lemma_taken_in_lines(s, b, t, e);
    } else {
        lemma_taken_in_bands(s, b, t, e);
    }
}

/// `got` is the part `s` of `from`, byte for byte.
#[verifier::opaque]
// verus-lint: allow(bytes): the source is host bytes
pub open spec fn cut_from(s: HostSlice, from: Seq<u8>, got: Seq<u8>) -> bool {
    forall|y: int| 0 <= y < s.len() ==> #[trigger] got[y] == from[slice_byte(s, y)]
}

/// **A part of codes with its part of scales is a part of the numbers**: number `e` of it has the
/// code byte of the number that it is in the whole, and each byte of its scale is that number's. So
/// whatever the format, it is the same number.
// verus-lint: allow(bytes): the source is host bytes
pub proof fn lemma_number_taken(
    s: HostSlice,
    b: ScaleBlocks,
    t: HostSlice,
    codes: (Seq<u8>, Seq<u8>),
    scales: (Seq<u8>, Seq<u8>),
    e: int,
    i: int,
)
    requires
        s.wf() && s.width == 1,
        scales_cut(s, b, t),
        cut_from(s, codes.0, codes.1),
        cut_from(t, scales.0, scales.1),
        0 <= e < s.part(),
        0 <= i < t.width,
    ensures
        codes.1[e] == codes.0[slice_elem(s, e)],
        scales.1[scale_of(part_line(s, b), b, e) * t.width + i] == scales.0[scale_of(
            b.line as nat,
            b,
            slice_elem(s, e),
        ) * t.width + i],
{
    reveal(cut_from);
    assert(t.wf()) by {
        reveal(scales_cut);
    }
    lemma_scale_taken(s, b, t, e);
    lemma_part_byte(s, e, 0);
    lemma_mul_basics(e);
    lemma_mul_basics(slice_elem(s, e));
    let at = scale_of(part_line(s, b), b, e);
    lemma_part_byte(t, at, i);
    assert(codes.1[e * s.width + 0] == codes.0[slice_byte(s, e * s.width + 0)]);
    assert(scales.1[at * t.width + i] == scales.0[slice_byte(t, at * t.width + i)]);
}

} // verus!
#[cfg(test)]
mod tests;
