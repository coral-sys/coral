//! **One part of a row-major array, cut on the host**: of each of `rows` rows of `columns` elements
//! of `width` bytes, a run of each of the row's sections, one after another (the value of
//! `coral/section-slice`), into an owned buffer, contiguous. A row that is one section gives one
//! run, which is the value of `coral/slice`.
//!
//! Element `e` of the part is element `slice_elem(e)` of the array: in its row, the one that the
//! operator's own `entry_of` names. A GPU's rows of a matrix are one run of the whole
//! (`rows == 1`), its columns a run of every row, and its rows of a matrix that holds several, such
//! as `[q | k | v]`, a run of each of them.
use coral_collections::pieces::BytePieces;
use vstd::prelude::*;

#[cfg(verus_keep_ghost)]
use {
    coral_math::index::{
        lemma_block, lemma_digits, lemma_index_digits, lemma_nat_distrib, lemma_split_digits,
    },
    coral_op_dense::sections::entries::{entry_of, lemma_entry_inside, runs_inside},
    coral_op_dense::sections::{runs_fit, section_start, section_taken, SectionRun},
};

pub use refused::SliceErr;

/// [`SliceErr`], in a module of its own: Verus generates undocumented accessors for variants that
/// carry data, so the module allows that and holds nothing else.
mod refused {
    #![allow(
        missing_docs,
        reason = "Verus generates undocumented accessors for variants that carry data"
    )]
    use vstd::prelude::*;

    verus! {

/// Why a part is refused.
#[derive(Debug, PartialEq, Eq)]
pub enum SliceErr {
    /// The array has no row, or an element has no byte.
    Nothing,
    /// The run of this section takes nothing.
    EmptyRun(usize),
    /// The run of this section goes past the section's end.
    PastSection(usize),
    /// The sections do not add up to a row.
    Sections,
    /// A size does not fit in `usize`.
    Size,
    /// The source holds another number of bytes than `rows * columns * width`.
    Source,
}

} // verus!
}

verus! {

/// One section of a row, and the run of it that a part keeps.
#[derive(Clone, Copy)]
pub struct SliceRun {
    /// Elements in the section.
    pub section: usize,
    /// The first kept one, from the section's first element.
    pub first: usize,
    /// Kept elements.
    pub count: usize,
}

/// **The part that a GPU gets of an array**: of each of `rows` rows of `columns` elements, `width`
/// bytes each, the run of each section.
pub struct HostSlice {
    /// The number of rows.
    pub rows: usize,
    /// Elements in a row.
    pub columns: usize,
    /// The sections of a row, in its order, and the run of each that is kept.
    pub runs: Vec<SliceRun>,
    /// Bytes an element.
    pub width: usize,
}

impl HostSlice {
    /// The sections and their runs, as `coral/section-slice` reads them from its words.
    // verus-lint: allow(no-new-open-spec): three fields, each as it is
    pub open spec fn cuts(self) -> Seq<SectionRun> {
        self.runs@.map_values(
            |r: SliceRun|
                SectionRun {
                    width: r.section as nat,
                    first: r.first as nat,
                    count: r.count as nat,
                },
        )
    }

    /// There is something to keep, every run lies in its section and takes something, and the
    /// sections add up to a row.
    #[verifier::opaque]
    pub open spec fn wf(self) -> bool {
        self.rows >= 1 && self.width >= 1 && runs_fit(self.cuts(), self.columns as nat)
    }

    /// Kept elements of a row.
    #[verifier::opaque]
    pub open spec fn kept(self) -> nat {
        section_taken(self.cuts(), self.cuts().len())
    }

    /// Elements of the array.
    // verus-lint: allow(no-new-open-spec): one product
    pub open spec fn whole(self) -> nat {
        self.rows as nat * self.columns as nat
    }

    /// Elements of the part.
    // verus-lint: allow(no-new-open-spec): one product
    pub open spec fn part(self) -> nat {
        self.rows as nat * self.kept()
    }

    /// Bytes of the array.
    #[verifier::opaque]
    pub open spec fn src_len(self) -> nat {
        self.whole() * self.width as nat
    }

    /// Bytes of the part.
    #[verifier::opaque]
    pub open spec fn len(self) -> nat {
        self.part() * self.width as nat
    }

    /// The part is the array: one row that is one section, all of it kept.
    #[verifier::opaque]
    pub open spec fn is_copy(self) -> bool {
        self.rows == 1 && self.cuts() == seq![
            SectionRun { width: self.columns as nat, first: 0, count: self.columns as nat },
        ]
    }
}

/// **The element of the array that element `e` of the part is**: in the row of `e`, the place that
/// `coral/section-slice` reads for it.
#[verifier::opaque]
pub open spec fn slice_elem(s: HostSlice, e: int) -> int {
    (e / s.kept() as int) * s.columns as int + entry_of(
        s.cuts(),
        (e % s.kept() as int) as nat,
        s.cuts().len(),
    ) as int
}

/// **The source byte of part byte `y`**: the same byte of the element that the part's element is.
#[verifier::opaque]
pub open spec fn slice_byte(s: HostSlice, y: int) -> int {
    slice_elem(s, y / s.width as int) * s.width as int + y % s.width as int
}

/// The first `n` elements of part `s` of the array bytes `src` are in `got`, and nothing else.
#[verifier::opaque]
// verus-lint: allow(bytes): the source is host bytes
spec fn cut_so_far(src: Seq<u8>, s: HostSlice, got: Seq<u8>, n: nat) -> bool {
    got.len() == n * s.width as nat && forall|y: int|
        0 <= y < got.len() ==> #[trigger] got[y] == src[slice_byte(s, y)]
}

/// **Part `s` of array bytes `src`, into `dst`** (replacing what it held): every kept run copied in
/// order, so byte `y` of `dst` is byte `slice_byte(s, y)` of `src`. Refused, with `dst`
/// unspecified, unless the runs fit the row, the sizes fit, and `src` is the whole array; nothing
/// else is refused.
pub fn slice_into(src: &BytePieces<'_>, s: &HostSlice, dst: &mut Vec<u8>) -> (r: Result<
    (),
    SliceErr,
>)
    ensures
        r is Ok ==> s.wf() && src@.len() == s.src_len() && final(dst)@.len() == s.len(),
        r is Ok ==> forall|y: int|
            0 <= y < s.len() ==> #[trigger] final(dst)@[y] == src@[slice_byte(*s, y)],
        s.wf() && src@.len() == s.src_len() ==> r is Ok,
{
    let kept = s.fits()?;
    s.is_whole(src.len())?;
    dst.clear();
    proof {
        reveal(cut_so_far);
        vstd::arithmetic::mul::lemma_mul_basics(kept as int);
        vstd::arithmetic::mul::lemma_mul_basics(s.width as int);
    }
    let mut row: usize = 0;
    while row < s.rows
        invariant
            row <= s.rows,
            s.wf(),
            src@.len() == s.src_len(),
            kept == s.kept(),
            cut_so_far(src@, *s, dst@, row as nat * s.kept()),
        decreases s.rows - row,
    {
        push_row(src, s, row, dst);
        proof {
            lemma_block(row as nat, s.rows as nat, s.kept());
        }
        row += 1;
    }
    proof {
        reveal(cut_so_far);
        reveal(HostSlice::len);
    }
    Ok(())
}

/// Row `row`'s runs, appended.
fn push_row(src: &BytePieces<'_>, s: &HostSlice, row: usize, dst: &mut Vec<u8>)
    requires
        s.wf(),
        src@.len() == s.src_len(),
        row < s.rows,
        cut_so_far(src@, *s, old(dst)@, row as nat * s.kept()),
    ensures
        cut_so_far(src@, *s, final(dst)@, row as nat * s.kept() + s.kept()),
{
    proof {
        reveal(HostSlice::kept);
    }
    let ghost z = s.cuts();
    let (mut start, mut k): (usize, usize) = (0, 0);
    while k < s.runs.len()
        invariant
            k <= s.runs@.len(),
            z == s.cuts(),
            s.wf(),
            src@.len() == s.src_len(),
            row < s.rows,
            start == section_start(z, k as nat),
            cut_so_far(src@, *s, dst@, row as nat * s.kept() + section_taken(z, k as nat)),
        decreases s.runs@.len() - k,
    {
        proof {
            lemma_run_in_row(*s, k as nat);
        }
        push_run(src, s, (row, k), start, dst);
        start += s.runs[k].section;
        k += 1;
    }
}

/// The run of section `at.1` of row `at.0`, appended: one memory copy. The section starts at
/// element `start` of the row.
fn push_run(
    src: &BytePieces<'_>,
    s: &HostSlice,
    at: (usize, usize),
    start: usize,
    dst: &mut Vec<u8>,
)
    requires
        s.wf(),
        src@.len() == s.src_len(),
        at.0 < s.rows,
        at.1 < s.runs@.len(),
        start == section_start(s.cuts(), at.1 as nat),
        cut_so_far(
            src@,
            *s,
            old(dst)@,
            at.0 as nat * s.kept() + section_taken(s.cuts(), at.1 as nat),
        ),
    ensures
        cut_so_far(
            src@,
            *s,
            final(dst)@,
            at.0 as nat * s.kept() + section_taken(s.cuts(), at.1 as nat + 1),
        ),
{
    let (row, k) = at;
    let run = &s.runs[k];
    proof {
        lemma_run_in_row(*s, k as nat);
        lemma_run_bytes(*s, row as nat, k as nat);
    }
    let total = src.len();
    assert(s.src_len() == total);
    let from = (row * s.columns + start + run.first) * s.width;
    let bytes = run.count * s.width;
    let ghost before = dst@;
    let piece = src.part(from, bytes);
    assert(piece is Some);
    if let Some(piece) = piece {
        piece.append_to(dst);
    }
    proof {
        assert forall|j: int| 0 <= j < bytes implies #[trigger] dst@[before.len() + j] == src@[from
            + j] by {
            assert(src@.subrange(from as int, from + bytes)[j] == src@[from + j]);
        }
        lemma_run_appended(src@, *s, (row as nat, k as nat), before, dst@);
    }
}

impl HostSlice {
    /// **A copy of `n` elements of `width` bytes**: the part that keeps all of one row.
    pub fn copy(n: usize, width: usize) -> (s: HostSlice)
        ensures
            s.is_copy() && s.columns == n && s.width == width,
    {
        let s = HostSlice {
            rows: 1,
            columns: n,
            runs: vec![SliceRun { section: n, first: 0, count: n }],
            width,
        };
        proof {
            reveal(HostSlice::is_copy);
            assert(s.cuts() =~= seq![SectionRun { width: n as nat, first: 0, count: n as nat }]);
        }
        s
    }

    /// **Whether the runs fit a row**: the kept elements of a row, or what is wrong.
    pub fn fits(&self) -> (r: Result<usize, SliceErr>)
        ensures
            r matches Ok(kept) ==> self.wf() && kept == self.kept(),
            self.wf() ==> r is Ok,
    {
        proof {
            reveal(HostSlice::wf);
            reveal(HostSlice::kept);
            reveal(runs_fit);
        }
        if self.rows == 0 || self.width == 0 {
            return Err(SliceErr::Nothing);
        }
        let ghost z = self.cuts();
        let (mut start, mut kept, mut k): (usize, usize, usize) = (0, 0, 0);
        while k < self.runs.len()
            invariant
                k <= self.runs@.len(),
                z == self.cuts(),
                start == section_start(z, k as nat),
                kept == section_taken(z, k as nat),
                kept <= start <= self.columns,
                forall|i: int|
                    0 <= i < k ==> (#[trigger] z[i]).count >= 1 && z[i].first + z[i].count
                        <= z[i].width,
            decreases self.runs@.len() - k,
        {
            let (section, first, count) = (
                self.runs[k].section,
                self.runs[k].first,
                self.runs[k].count,
            );
            proof {
                reveal(HostSlice::wf);
                reveal(runs_fit);
                assert(z[k as int] == SectionRun {
                    width: section as nat,
                    first: first as nat,
                    count: count as nat,
                });
                if runs_fit(z, self.columns as nat) {
                    lemma_starts_grow(z, k as nat + 1, z.len());
                }
            }
            if count == 0 {
                return Err(SliceErr::EmptyRun(k));
            }
            if count > section || first > section - count {
                return Err(SliceErr::PastSection(k));
            }
            if section > self.columns - start {
                return Err(SliceErr::Sections);
            }
            start += section;
            kept += count;
            k += 1;
        }
        proof {
            reveal(runs_fit);
        }
        if k == 0 || start != self.columns {
            return Err(SliceErr::Sections);
        }
        Ok(kept)
    }

    /// Whether `n` bytes are the whole array.
    fn is_whole(&self, n: usize) -> (r: Result<(), SliceErr>)
        requires
            self.wf(),
        ensures
            r is Ok <==> n == self.src_len(),
    {
        proof {
            reveal(HostSlice::src_len);
        }
        let whole = match self.rows.checked_mul(self.columns) {
            Some(x) => x,
            None => {
                proof {
                    lemma_wide(*self);
                }
                return Err(SliceErr::Size);
            },
        };
        match whole.checked_mul(self.width) {
            Some(total) => if total == n {
                Ok(())
            } else {
                Err(SliceErr::Source)
            },
            None => Err(SliceErr::Size),
        }
    }
}

/// The array has at least as many bytes as elements.
proof fn lemma_wide(s: HostSlice)
    requires
        s.wf(),
    ensures
        s.whole() <= s.src_len(),
{
    reveal(HostSlice::wf);
    reveal(HostSlice::src_len);
    vstd::arithmetic::mul::lemma_mul_inequality(1, s.width as int, s.whole() as int);
    vstd::arithmetic::mul::lemma_mul_is_commutative(s.width as int, s.whole() as int);
    vstd::arithmetic::mul::lemma_mul_basics(s.whole() as int);
}

/// The sections before a later one start no later.
proof fn lemma_starts_grow(z: Seq<SectionRun>, k: nat, m: nat)
    requires
        k <= m <= z.len(),
    ensures
        section_start(z, k) <= section_start(z, m),
        section_taken(z, k) <= section_taken(z, m),
    decreases m,
{
    if k < m {
        lemma_starts_grow(z, k, (m - 1) as nat);
    }
}

/// Section `k` lies in a row, and its run in the section.
proof fn lemma_run_in_row(s: HostSlice, k: nat)
    requires
        s.wf(),
        k < s.runs@.len(),
    ensures
        section_start(s.cuts(), k) + s.runs@[k as int].section <= s.columns,
        s.runs@[k as int].first + s.runs@[k as int].count <= s.runs@[k as int].section,
        section_start(s.cuts(), k + 1) == section_start(s.cuts(), k) + s.runs@[k as int].section,
        section_taken(s.cuts(), k + 1) == section_taken(s.cuts(), k) + s.runs@[k as int].count,
        section_taken(s.cuts(), k + 1) <= s.kept(),
{
    reveal(HostSlice::wf);
    reveal(HostSlice::kept);
    reveal(runs_fit);
    let z = s.cuts();
    lemma_starts_grow(z, k + 1, z.len());
    assert(z[k as int].first + z[k as int].count <= z[k as int].width);
}

/// Number `d` of section `k`'s run stands behind the runs before it, and is that element of the
/// section.
proof fn lemma_entry_of_run(z: Seq<SectionRun>, k: nat, d: nat, m: nat)
    requires
        k < m <= z.len(),
        d < z[k as int].count,
    ensures
        section_taken(z, k) + d < section_taken(z, m),
        entry_of(z, section_taken(z, k) + d, m) == section_start(z, k) + z[k as int].first + d,
    decreases m,
{
    if k + 1 < m {
        lemma_entry_of_run(z, k, d, (m - 1) as nat);
    }
}

/// The bytes of section `k`'s run in row `row` lie in the array.
proof fn lemma_run_bytes(s: HostSlice, row: nat, k: nat)
    requires
        s.wf(),
        row < s.rows,
        k < s.runs@.len(),
    ensures
        ({
            let run = s.runs@[k as int];
            let from = row * s.columns + section_start(s.cuts(), k) + run.first;
            &&& 0 <= row * s.columns && row * s.columns + s.columns <= s.whole() <= s.src_len()
            &&& 0 <= from * s.width && 0 <= run.count * s.width
            &&& from * s.width + run.count * s.width <= s.src_len()
        }),
{
    reveal(HostSlice::src_len);
    lemma_run_in_row(s, k);
    lemma_wide(s);
    let (run, w) = (s.runs@[k as int], s.width as nat);
    let from = row * s.columns as nat + section_start(s.cuts(), k) + run.first as nat;
    lemma_block(row, s.rows as nat, s.columns as nat);
    lemma_nat_distrib(from + run.count as nat, from, run.count as nat, w);
    vstd::arithmetic::mul::lemma_mul_inequality(
        (from + run.count) as int,
        s.whole() as int,
        w as int,
    );
    vstd::arithmetic::mul::lemma_mul_nonnegative(row as int, s.columns as int);
    vstd::arithmetic::mul::lemma_mul_nonnegative(from as int, w as int);
    vstd::arithmetic::mul::lemma_mul_nonnegative(run.count as int, w as int);
}

/// **What a run adds**: behind the part's elements before it, its bytes in order are the part's
/// next elements.
// verus-lint: allow(bytes): the source is host bytes
proof fn lemma_run_appended(
    src: Seq<u8>,
    s: HostSlice,
    at: (nat, nat),
    before: Seq<u8>,
    after: Seq<u8>,
)
    requires
        s.wf(),
        at.0 < s.rows,
        at.1 < s.runs@.len(),
        cut_so_far(src, s, before, at.0 * s.kept() + section_taken(s.cuts(), at.1)),
        after.len() == before.len() + s.runs@[at.1 as int].count * s.width,
        forall|y: int| 0 <= y < before.len() ==> after[y] == before[y],
        forall|j: int|
            0 <= j < s.runs@[at.1 as int].count * s.width ==> #[trigger] after[before.len() + j]
                == src[(at.0 * s.columns + section_start(s.cuts(), at.1)
                + s.runs@[at.1 as int].first) * s.width + j],
    ensures
        cut_so_far(src, s, after, at.0 * s.kept() + section_taken(s.cuts(), at.1 + 1)),
{
    reveal(cut_so_far);
    let ((row, k), w) = (at, s.width as nat);
    let run = s.runs@[k as int];
    let n = row * s.kept() + section_taken(s.cuts(), k);
    lemma_run_in_row(s, k);
    lemma_nat_distrib(n + run.count as nat, n, run.count as nat, w);
    assert forall|y: int| 0 <= y < after.len() implies #[trigger] after[y] == src[slice_byte(
        s,
        y,
    )] by {
        if y < before.len() {
            assert(after[y] == before[y]);
        } else {
            let j = y - before.len();
            lemma_byte_of_run(s, at, j as nat);
            assert(after[before.len() + j] == after[y]);
        }
    }
}

/// Byte `j` of section `at.1`'s run in row `at.0`, as a byte of the part and of the array.
proof fn lemma_byte_of_run(s: HostSlice, at: (nat, nat), j: nat)
    requires
        s.wf(),
        at.1 < s.runs@.len(),
        j < s.runs@[at.1 as int].count * s.width,
    ensures
        slice_byte(s, ((at.0 * s.kept() + section_taken(s.cuts(), at.1)) * s.width + j) as int) == (
        at.0 * s.columns + section_start(s.cuts(), at.1) + s.runs@[at.1 as int].first) * s.width
            + j,
{
    reveal(slice_byte);
    reveal(slice_elem);
    reveal(HostSlice::kept);
    let ((row, k), w, z) = (at, s.width as nat, s.cuts());
    let run = s.runs@[k as int];
    lemma_index_digits(j, run.count as nat, w);
    let (d, b) = ((j / w), (j % w));
    let (n, i) = (row * s.kept() + section_taken(z, k), section_taken(z, k) + d);
    lemma_nat_distrib(n + d, n, d, w);
    lemma_split_digits(n + d, b, w);
    lemma_entry_of_run(z, k, d, z.len());
    lemma_split_digits(row, i, s.kept());
    let from = row * s.columns as nat + section_start(z, k) + run.first as nat;
    lemma_nat_distrib(from + d, from, d, w);
}

/// **Byte `b` of part element `e` is byte `b` of the element that `e` is of**, and both lie inside
/// their arrays.
pub proof fn lemma_part_byte(s: HostSlice, e: int, b: int)
    requires
        s.wf(),
        0 <= e < s.part(),
        0 <= b < s.width,
    ensures
        0 <= slice_elem(s, e) < s.whole(),
        0 <= e * s.width + b < s.len(),
        slice_byte(s, e * s.width + b) == slice_elem(s, e) * s.width + b,
        0 <= slice_elem(s, e) * s.width + b < s.src_len(),
{
    reveal(HostSlice::wf);
    reveal(HostSlice::kept);
    reveal(HostSlice::len);
    reveal(HostSlice::src_len);
    reveal(slice_byte);
    reveal(slice_elem);
    let (z, w) = (s.cuts(), s.width as nat);
    lemma_cuts_inside(s);
    lemma_index_digits(e as nat, s.rows as nat, s.kept());
    let (row, i) = ((e / s.kept() as int) as nat, (e % s.kept() as int) as nat);
    lemma_entry_inside(z, i, z.len());
    lemma_digits(row, s.rows as nat, entry_of(z, i, z.len()), s.columns as nat);
    lemma_digits(e as nat, s.part(), b as nat, w);
    lemma_digits(slice_elem(s, e) as nat, s.whole(), b as nat, w);
    lemma_split_digits(e as nat, b as nat, w);
}

/// A part has a row, and its runs lie in their sections, which make up a row.
pub proof fn lemma_cuts_inside(s: HostSlice)
    requires
        s.wf(),
    ensures
        runs_inside(s.cuts()),
        section_start(s.cuts(), s.cuts().len()) == s.columns,
        s.rows >= 1 && s.kept() >= 1 && s.width >= 1,
{
    reveal(HostSlice::wf);
    reveal(HostSlice::kept);
    reveal(runs_fit);
    reveal(runs_inside);
    let z = s.cuts();
    assert(z[0].count >= 1);
    lemma_starts_grow(z, 1, z.len());
    assert(section_taken(z, 1) == section_taken(z, 0) + z[0].count);
}

/// **Every part byte comes from inside the array.**
pub proof fn lemma_slice_byte_in(s: HostSlice, y: int)
    requires
        s.wf(),
        0 <= y < s.len(),
    ensures
        0 <= slice_byte(s, y) < s.src_len(),
{
    reveal(HostSlice::len);
    lemma_index_digits(y as nat, s.part(), s.width as nat);
    lemma_part_byte(s, y / s.width as int, y % s.width as int);
}

} // verus!
#[cfg(test)]
mod tests;
