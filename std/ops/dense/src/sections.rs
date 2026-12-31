//! The operators that cut a row by its sections and join the parts again: `section-slice` and
//! `section-concat`. A layer may keep several values in one row, `[q | k | v]`. To split it, each
//! part takes a run of every section, so part `g` has the row `[q_g | k_g | v_g]`.
//! [`Slice`](crate::copy::Slice) takes a single run of a row, so it cannot describe such a part
//! when the sections differ in width. Both operators only move elements: a kernel's result must be
//! the exact one.
#[cfg(verus_keep_ghost)]
use crate::copy::columns_of;
#[cfg(verus_keep_ghost)]
use crate::places::*;
use crate::places::{lens_are, product};
#[cfg(verus_keep_ghost)]
use crate::witness::*;
#[cfg(verus_keep_ghost)]
use coral_math::index::row;
use coral_graph_ir::plugin::list::Named;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::{attr_words, unlimited};
use coral_graph_ir::plugin::op::{unlimited_exec, OpClass, OpSpec, PortBound};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use coral_spec::model::graph::OpKind;
use vstd::prelude::*;

pub mod entries;
pub mod examples;

verus! {

// ---------------------------------------------------------------- section-slice
/// `coral/section-slice`. Words: rows, columns, then three for each section of a row: its width,
/// and the first element and the length of the run that is taken from it. Input: `rows` rows of
/// `columns`. Each row of the result is the sections' runs, one after another. The operator has no
/// value if the sections do not add up to `columns`, or if a run is empty or does not lie in its
/// section.
pub struct SectionSlice;

/// One section of a row, and the run that is taken from it.
pub ghost struct SectionRun {
    /// Elements in the section.
    pub width: nat,
    /// Where the run starts, from the section's first element.
    pub first: nat,
    /// Elements in the run.
    pub count: nat,
}

/// The sections that the words of `section-slice` name, in the order of the row.
// verus-lint: allow(no-new-open-spec): how the words of `section-slice` are read
pub open spec fn section_runs(w: Seq<nat>) -> Seq<SectionRun> {
    Seq::new(
        ((w.len() - 2) / 3) as nat,
        |s: int| SectionRun { width: w[3 * s + 2], first: w[3 * s + 3], count: w[3 * s + 4] },
    )
}

/// The width of the first `s` sections: where section `s` starts.
// verus-lint: allow(no-new-open-spec): a recursive sum, five lines
pub open spec fn section_start(z: Seq<SectionRun>, s: nat) -> nat
    decreases s,
{
    if s == 0 {
        0
    } else {
        section_start(z, (s - 1) as nat) + z[s - 1].width
    }
}

/// The elements that the first `s` runs take.
// verus-lint: allow(no-new-open-spec): a recursive sum, five lines
pub open spec fn section_taken(z: Seq<SectionRun>, s: nat) -> nat
    decreases s,
{
    if s == 0 {
        0
    } else {
        section_taken(z, (s - 1) as nat) + z[s - 1].count
    }
}

/// The runs of the first `s` sections of the row `t`, one after another.
// verus-lint: allow(no-new-open-spec): the meaning of `section-slice` at one row
pub open spec fn taken_runs(z: Seq<SectionRun>, t: Tensor, s: nat) -> Tensor
    decreases s,
{
    if s == 0 {
        Seq::empty()
    } else {
        taken_runs(z, t, (s - 1) as nat) + columns_of(
            t,
            section_start(z, (s - 1) as nat) + z[s - 1].first,
            z[s - 1].count,
        )
    }
}

/// Every run lies in its section and is not empty, and the sections add up to a row of `cols`.
#[verifier::opaque]
pub open spec fn runs_fit(z: Seq<SectionRun>, cols: nat) -> bool {
    &&& z.len() >= 1
    &&& forall|s: int|
        0 <= s < z.len() ==> (#[trigger] z[s]).count >= 1 && z[s].first + z[s].count <= z[s].width
    &&& section_start(z, z.len()) == cols
}

/// The runs `z` of each of `rows` rows of `t`.
// verus-lint: allow(no-new-open-spec): the meaning of `section-slice`, for sections that are given
pub open spec fn runs_of_rows(z: Seq<SectionRun>, rows: nat, cols: nat, t: Tensor) -> Tensor {
    by_row(rows, section_taken(z, z.len()), |r: nat| taken_runs(z, row(t, cols, r), z.len()))
}

/// The value of `section-slice`.
#[verifier::opaque]
pub open spec fn section_slice_exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
    let (rows, cols, z) = (w[0], w[1], section_runs(w));
    if single(ins, 1) && runs_fit(z, cols) && ins[0][0].len() == rows * cols {
        Some(runs_of_rows(z, rows, cols, ins[0][0]))
    } else {
        None
    }
}

/// What the words of `section-slice` must be.
#[verifier::opaque]
pub open spec fn section_slice_wf(w: Seq<nat>) -> bool {
    w.len() >= 5 && (w.len() - 2) % 3 == 0 && w[0] >= 1 && runs_fit(section_runs(w), w[1])
}

/// The width of section `s` and the length of its run, or `None` if the run is empty or does not
/// lie in the section.
fn read_run(w: &[u64], s: usize) -> (r: Option<(u64, u64)>)
    requires
        3 * s + 4 < w@.len(),
    ensures
        r matches Some((width, count)) ==> {
            let z = section_runs(attr_words(w@))[s as int];
            width == z.width && count == z.count && z.count >= 1 && z.first + z.count <= z.width
        },
{
    let words = w.len();
    let (width, first, count) = (w[3 * s + 2], w[3 * s + 3], w[3 * s + 4]);
    if count == 0 || count > width || first > width - count {
        None
    } else {
        Some((width, count))
    }
}

/// The number of elements in one row of the result, or `None` if the words do not fit
/// (`section_slice_wf`) or a sum overflows a `u64`.
#[allow(clippy::manual_is_multiple_of, reason = "Verus specifies %, which the proof reads")]
fn read_section_runs(w: &[u64]) -> (r: Option<u64>)
    ensures
        r matches Some(n) ==> section_slice_wf(attr_words(w@)) && n == section_taken(
            section_runs(attr_words(w@)),
            section_runs(attr_words(w@)).len(),
        ),
{
    if w.len() < 5 || (w.len() - 2) % 3 != 0 || w[0] == 0 {
        return None;
    }
    let words = w.len();
    let sections = (words - 2) / 3;
    let ghost z = section_runs(attr_words(w@));
    let (mut start, mut taken, mut s): (u64, u64, usize) = (0, 0, 0);
    while s < sections
        invariant
            s <= sections,
            z == section_runs(attr_words(w@)),
            z.len() == sections,
            words == w@.len() && words == 3 * sections + 2,
            start == section_start(z, s as nat),
            taken == section_taken(z, s as nat),
            forall|i: int|
                0 <= i < s ==> (#[trigger] z[i]).count >= 1 && z[i].first + z[i].count
                    <= z[i].width,
        decreases sections - s,
    {
        let (width, count) = read_run(w, s)?;
        start = start.checked_add(width)?;
        taken = taken.checked_add(count)?;
        s += 1;
    }
    proof {
        reveal(runs_fit);
        reveal(section_slice_wf);
    }
    if start == w[1] {
        Some(taken)
    } else {
        None
    }
}

impl Named for SectionSlice {
    open spec fn id() -> Seq<char> {
        "coral/section-slice"@
    }

    fn id_exec() -> (s: &'static str) {
        "coral/section-slice"
    }
}

impl OpSpec for SectionSlice {
    open spec fn ports() -> (Seq<PortBound>, Option<PortBound>) {
        (unlimited(1), None)
    }

    fn ports_exec() -> (r: (Vec<PortBound>, Option<PortBound>)) {
        (unlimited_exec(1), None)
    }

    open spec fn class(w: Seq<nat>) -> OpClass {
        OpClass::Exact
    }

    fn class_exec(_w: &[u64]) -> (r: Option<OpClass>) {
        Some(OpClass::Exact)
    }

    fn meaning_exec() -> [u8; 32] {
        [
            0x32,
            0x4a,
            0x82,
            0xac,
            0xf3,
            0x05,
            0x6b,
            0xa4,
            0x94,
            0xd8,
            0xf8,
            0x69,
            0x9d,
            0xbd,
            0x5d,
            0xad,
            0xb4,
            0x6b,
            0xf2,
            0x3c,
            0xab,
            0x9b,
            0xb3,
            0x57,
            0xf1,
            0x73,
            0xe2,
            0x84,
            0x9c,
            0x9a,
            0xf3,
            0x08,
        ]
    }

    open spec fn wf(w: Seq<nat>) -> bool {
        section_slice_wf(w)
    }

    open spec fn kind(w: Seq<nat>) -> OpKind {
        OpKind::Continuous
    }

    open spec fn exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
        section_slice_exact(w, ins)
    }

    proof fn lemma_class(w: Seq<nat>, ins: Seq<Seq<Tensor>>, out: Tensor) {
    }

    fn out_len(w: &[u64], lens: &[u64]) -> (n: Option<u64>) {
        proof {
            reveal(section_slice_exact);
            reveal(section_slice_wf);
            lemma_by_row_lens();
        }
        let taken = read_section_runs(w)?;
        let want = [product(w[0], w[1])];
        if lens_are(lens, &want) {
            proof {
                lemma_inputs(lens@, 0real);
                assert(want@[0] == Some(lens@[0]));
                assert(section_slice_exact(attr_words(w@), inputs(lens@, 0real)) is Some);
            }
            product(w[0], taken)
        } else {
            None
        }
    }

    fn check(w: &[u64]) -> (r: Option<OpKind>) {
        read_section_runs(w)?;
        Some(OpKind::Continuous)
    }
}

// ---------------------------------------------------------------- section-concat
/// `coral/section-concat`: joins the parts that [`SectionSlice`] cut. Words: rows, columns, inputs,
/// then for each section of a row its width and how many of its elements each input holds. Input
/// `k` has `rows` rows, each made of the input's run of every section, one after another. In each
/// row of the result, a section is the inputs' runs of it, in input order. The operator has no
/// value if a run is empty, if the runs of a section do not add up to it, or if the sections do not
/// add up to `columns`.
pub struct SectionConcat;

/// One section of a row, and how much of it each input holds.
pub ghost struct SectionShares {
    /// Elements in the section.
    pub width: nat,
    /// Elements that each input holds, in input order.
    pub counts: Seq<nat>,
}

/// The section whose words start at word `at`: its width, then the counts of `n` inputs.
// verus-lint: allow(no-new-open-spec): how the words of `section-concat` are read
pub open spec fn shares_at(w: Seq<nat>, at: int, n: nat) -> SectionShares {
    SectionShares { width: w[at], counts: Seq::new(n, |k: int| w[at + 1 + k]) }
}

/// The sections that the words of `section-concat` name, in the order of the row.
// verus-lint: allow(no-new-open-spec): how the words of `section-concat` are read
pub open spec fn section_shares(w: Seq<nat>) -> Seq<SectionShares> {
    Seq::new(
        ((w.len() - 3) / (w[2] + 1) as int) as nat,
        |s: int| shares_at(w, s * (w[2] + 1) + 3, w[2]),
    )
}

/// The width of the first `s` sections together.
// verus-lint: allow(no-new-open-spec): a recursive sum, five lines
pub open spec fn shares_start(z: Seq<SectionShares>, s: nat) -> nat
    decreases s,
{
    if s == 0 {
        0
    } else {
        shares_start(z, (s - 1) as nat) + z[s - 1].width
    }
}

/// What the first `k` inputs hold of one section.
// verus-lint: allow(no-new-open-spec): a recursive sum, five lines
pub open spec fn shares_before(counts: Seq<nat>, k: nat) -> nat
    decreases k,
{
    if k == 0 {
        0
    } else {
        shares_before(counts, (k - 1) as nat) + counts[k - 1]
    }
}

/// What input `k` holds of the first `s` sections: where its run of section `s` starts in its row.
// verus-lint: allow(no-new-open-spec): a recursive sum, five lines
pub open spec fn shares_of(z: Seq<SectionShares>, k: int, s: nat) -> nat
    decreases s,
{
    if s == 0 {
        0
    } else {
        shares_of(z, k, (s - 1) as nat) + z[s - 1].counts[k]
    }
}

/// The first `k` inputs' runs of section `s`, one after another; `parts` are the inputs' rows.
// verus-lint: allow(no-new-open-spec): the meaning of `section-concat` at one section
pub open spec fn joined_section(z: Seq<SectionShares>, parts: Seq<Tensor>, s: nat, k: nat) -> Tensor
    decreases k,
{
    if k == 0 {
        Seq::empty()
    } else {
        joined_section(z, parts, s, (k - 1) as nat) + columns_of(
            parts[k - 1],
            shares_of(z, k - 1, s),
            z[s as int].counts[k - 1],
        )
    }
}

/// The first `s` sections of the row that the inputs' rows `parts` give.
// verus-lint: allow(no-new-open-spec): the meaning of `section-concat` at one row
pub open spec fn joined_sections(z: Seq<SectionShares>, parts: Seq<Tensor>, s: nat) -> Tensor
    decreases s,
{
    if s == 0 {
        Seq::empty()
    } else {
        joined_sections(z, parts, (s - 1) as nat) + joined_section(
            z,
            parts,
            (s - 1) as nat,
            parts.len(),
        )
    }
}

/// The inputs' runs add up to each section, no run is empty, and the sections add up to a row of
/// `cols`.
#[verifier::opaque]
pub open spec fn shares_fit(z: Seq<SectionShares>, n: nat, cols: nat) -> bool {
    &&& z.len() >= 1 && n >= 1
    &&& forall|s: int| 0 <= s < z.len() ==> shares_fill(#[trigger] z[s], n)
    &&& shares_start(z, z.len()) == cols
}

/// The `n` inputs' runs of one section add up to it, and none is empty.
#[verifier::opaque]
pub open spec fn shares_fill(z: SectionShares, n: nat) -> bool {
    &&& z.counts.len() == n && shares_before(z.counts, n) == z.width
    &&& forall|k: int| 0 <= k < n ==> #[trigger] z.counts[k] >= 1
}

/// Row `r` of each of the `n` inputs, as wide as the input's share of a full row.
// verus-lint: allow(no-new-open-spec): what `section-concat` reads for one row
pub open spec fn rows_at(z: Seq<SectionShares>, n: nat, ins: Seq<Seq<Tensor>>, r: nat) -> Seq<
    Tensor,
> {
    Seq::new(n, |k: int| row(ins[k][0], shares_of(z, k, z.len()), r))
}

/// The value of `section-concat`.
#[verifier::opaque]
pub open spec fn section_concat_exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
    let (rows, cols, n, z) = (w[0], w[1], w[2], section_shares(w));
    if single(ins, n) && shares_fit(z, n, cols) && (forall|k: int|
        0 <= k < n ==> (#[trigger] ins[k])[0].len() == rows * shares_of(z, k, z.len())) {
        Some(by_row(rows, cols, |r: nat| joined_sections(z, rows_at(z, n, ins, r), z.len())))
    } else {
        None
    }
}

/// What the words of `section-concat` must be.
#[verifier::opaque]
pub open spec fn section_concat_wf(w: Seq<nat>) -> bool {
    w.len() >= 5 && w[0] >= 1 && w[2] >= 1 && (w.len() - 3) % (w[2] + 1) as int == 0 && shares_fit(
        section_shares(w),
        w[2],
        w[1],
    )
}

/// The width of the section whose words start at `at`, or `None` if its `n` runs do not add up to
/// it or one is empty.
fn read_shares(w: &[u64], at: usize, n: usize) -> (r: Option<u64>)
    requires
        at + n < w@.len(),
    ensures
        r matches Some(v) ==> v == w@[at as int] && shares_fill(
            shares_at(attr_words(w@), at as int, n as nat),
            n as nat,
        ),
{
    let words = w.len();
    let ghost counts = shares_at(attr_words(w@), at as int, n as nat).counts;
    let (mut sum, mut k): (u64, usize) = (0, 0);
    while k < n
        invariant
            k <= n,
            words == w@.len() && at + n < words,
            counts == shares_at(attr_words(w@), at as int, n as nat).counts,
            sum == shares_before(counts, k as nat),
            forall|i: int| 0 <= i < k ==> #[trigger] counts[i] >= 1,
        decreases n - k,
    {
        let count = w[at + 1 + k];
        assert(counts[k as int] == count);
        if count == 0 {
            return None;
        }
        sum = sum.checked_add(count)?;
        k += 1;
    }
    proof {
        reveal(shares_fill);
    }
    if sum == w[at] {
        Some(sum)
    } else {
        None
    }
}

/// How many sections the words of `section-concat` name, or `None` if the words do not fit
/// (`section_concat_wf`) or a sum overflows a `u64`.
#[allow(clippy::manual_is_multiple_of, reason = "Verus specifies %, which the proof reads")]
fn read_section_shares(w: &[u64]) -> (r: Option<usize>)
    ensures
        r matches Some(m) ==> section_concat_wf(attr_words(w@)) && m == section_shares(
            attr_words(w@),
        ).len() && w@.len() == 3 + m * (w@[2] + 1),
{
    if w.len() < 5 || w[0] == 0 || w[2] == 0 || w[2] >= w.len() as u64 {
        return None;
    }
    let n = w[2] as usize;
    let step = n + 1;
    if (w.len() - 3) % step != 0 {
        return None;
    }
    let words = w.len();
    let sections = (words - 3) / step;
    let ghost z = section_shares(attr_words(w@));
    proof {
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(w@.len() - 3, step as int);
        vstd::arithmetic::mul::lemma_mul_is_commutative(step as int, sections as int);
        vstd::arithmetic::mul::lemma_mul_basics(step as int);
    }
    let (mut start, mut s, mut at): (u64, usize, usize) = (0, 0, 3);
    while s < sections
        invariant
            s <= sections,
            n == w@[2],
            step == n + 1,
            z == section_shares(attr_words(w@)),
            z.len() == sections,
            words == w@.len() && words == sections * step + 3,
            at == s * step + 3,
            start == shares_start(z, s as nat),
            forall|i: int| 0 <= i < s ==> shares_fill(#[trigger] z[i], n as nat),
        decreases sections - s,
    {
        proof {
            vstd::arithmetic::mul::lemma_mul_is_distributive_add_other_way(
                step as int,
                s as int,
                1,
            );
            vstd::arithmetic::mul::lemma_mul_inequality(s + 1, sections as int, step as int);
        }
        let width = read_shares(w, at, n)?;
        assert(z[s as int] == shares_at(attr_words(w@), at as int, n as nat));
        start = start.checked_add(width)?;
        s += 1;
        at += step;
    }
    proof {
        reveal(shares_fit);
        reveal(section_concat_wf);
    }
    if start == w[1] && sections >= 1 {
        Some(sections)
    } else {
        None
    }
}

/// The number of elements in one row of input `k` of `n`, or `None` if the sum overflows a `u64`.
fn share_of(w: &[u64], n: usize, sections: usize, k: usize) -> (r: Option<u64>)
    requires
        k < n && n == w@[2],
        w@.len() == 3 + sections * (w@[2] + 1),
        section_shares(attr_words(w@)).len() == sections,
    ensures
        r matches Some(v) ==> v == shares_of(
            section_shares(attr_words(w@)),
            k as int,
            sections as nat,
        ),
{
    let ghost z = section_shares(attr_words(w@));
    let ghost step = n + 1;
    let words = w.len();
    proof {
        vstd::arithmetic::mul::lemma_mul_basics(step as int);
    }
    let (mut sum, mut s): (u64, usize) = (0, 0);
    let mut at: usize = 3;
    while s < sections
        invariant
            s <= sections,
            k < n && n == w@[2],
            step == n + 1,
            z == section_shares(attr_words(w@)),
            z.len() == sections,
            words == w@.len() && w@.len() == 3 + sections * step,
            at == s * step + 3,
            sum == shares_of(z, k as int, s as nat),
        decreases sections - s,
    {
        proof {
            vstd::arithmetic::mul::lemma_mul_is_distributive_add_other_way(step, s as int, 1);
            vstd::arithmetic::mul::lemma_mul_inequality(s + 1, sections as int, step);
        }
        assert(z[s as int] == shares_at(attr_words(w@), at as int, n as nat));
        sum = sum.checked_add(w[at + 1 + k])?;
        s += 1;
        at += n + 1;
    }
    Some(sum)
}

impl Named for SectionConcat {
    open spec fn id() -> Seq<char> {
        "coral/section-concat"@
    }

    fn id_exec() -> (s: &'static str) {
        "coral/section-concat"
    }
}

impl OpSpec for SectionConcat {
    open spec fn ports() -> (Seq<PortBound>, Option<PortBound>) {
        (unlimited(0), Some(PortBound::Unlimited))
    }

    fn ports_exec() -> (r: (Vec<PortBound>, Option<PortBound>)) {
        (unlimited_exec(0), Some(PortBound::Unlimited))
    }

    open spec fn class(w: Seq<nat>) -> OpClass {
        OpClass::Exact
    }

    fn class_exec(_w: &[u64]) -> (r: Option<OpClass>) {
        Some(OpClass::Exact)
    }

    fn meaning_exec() -> [u8; 32] {
        [
            0xb4,
            0xe9,
            0xe1,
            0x7e,
            0x95,
            0xe6,
            0x3c,
            0x4b,
            0x90,
            0xfd,
            0xf2,
            0x0f,
            0xb8,
            0xcd,
            0x1f,
            0x10,
            0x05,
            0x10,
            0x5f,
            0x51,
            0x41,
            0xca,
            0x6c,
            0x9c,
            0x91,
            0xa8,
            0xea,
            0xfb,
            0xac,
            0xac,
            0x06,
            0xeb,
        ]
    }

    open spec fn wf(w: Seq<nat>) -> bool {
        section_concat_wf(w)
    }

    open spec fn kind(w: Seq<nat>) -> OpKind {
        OpKind::Continuous
    }

    open spec fn exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
        section_concat_exact(w, ins)
    }

    proof fn lemma_class(w: Seq<nat>, ins: Seq<Seq<Tensor>>, out: Tensor) {
    }

    fn out_len(w: &[u64], lens: &[u64]) -> (n: Option<u64>) {
        proof {
            reveal(section_concat_exact);
            reveal(section_concat_wf);
            lemma_by_row_lens();
        }
        let sections = read_section_shares(w)?;
        let ghost z = section_shares(attr_words(w@));
        if lens.len() as u64 != w[2] {
            return None;
        }
        let n = lens.len();
        let mut k: usize = 0;
        while k < n
            invariant
                k <= n && n == lens@.len() && n == w@[2],
                z == section_shares(attr_words(w@)),
                z.len() == sections,
                w@.len() == 3 + sections * (w@[2] + 1),
                forall|i: int|
                    0 <= i < k ==> #[trigger] lens@[i] == w@[0] * shares_of(z, i, z.len()),
            decreases n - k,
        {
            let own = share_of(w, n, sections, k)?;
            if product(w[0], own)? != lens[k] {
                return None;
            }
            k += 1;
        }
        proof {
            lemma_inputs(lens@, 0real);
            assert(section_concat_exact(attr_words(w@), inputs(lens@, 0real)) is Some);
        }
        product(w[0], w[1])
    }

    fn check(w: &[u64]) -> (r: Option<OpKind>) {
        read_section_shares(w)?;
        Some(OpKind::Continuous)
    }
}

} // verus!
