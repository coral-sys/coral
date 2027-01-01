//! **The keys that the attention is to read are the contract's operand**
//! (`lemma_members_are_the_list`): what [`crate::proofs::attention`] says of each position of a
//! row's request (`member`) is the list that [`crate::proofs::lists`] says of `Operand::Extended`
//! (`gone_on`).
//!
//! The store takes the step's rows as the bits of their numbers, and the operand has the numbers
//! (`bits_of`). The old rows are the port's: that its members are the pool's before the step is
//! asked here by name (`old_rows_are`), and not shown.
#[cfg(verus_keep_ghost)]
use crate::ir::Element;
#[cfg(verus_keep_ghost)]
use crate::meaning::{num::*, HloMeaning, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::attention::ReadAfterStore;
#[cfg(verus_keep_ghost)]
use crate::proofs::{lists::*, rows::*, store::StoreArrays};
use vstd::prelude::*;

verus! {

/// `bits` has the bits of the numbers of `new`, cell by cell.
#[verifier::opaque]
pub open spec fn bits_of(new: HloMeaning, bits: HloMeaning) -> bool {
    forall|w: RunStart, c: int, i: int, e: int| #[trigger]
        cell(bits(w), c, i, e) == rebitten(
            w.decode,
            cell(new(w), c, i, e),
            Element::Bf16,
            Element::U16,
        )
}

/// **What is stored of row `h` reads back as the row's numbers**, on chip `c` in one run: read in
/// bf16, each integer of `bits` is the number that `new` has there, where it has one. The bits of
/// the numbers do so ([`bits_of`]), and so may other integers.
#[verifier::opaque]
pub open spec fn reads_back(
    w: RunStart,
    new: HloMeaning,
    bits: HloMeaning,
    (c, h): (int, int),
) -> bool {
    forall|e: int|
        0 <= e < new(w).ty.shape[1] && (#[trigger] cell(new(w), c, h, e)) is Real ==> rebitten(
            w.decode,
            cell(bits(w), c, h, e),
            Element::U16,
            Element::Bf16,
        ) == cell(new(w), c, h, e)
}

/// What a store is given of the keys (`half` 0) or of the values (1).
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn half_of(a: StoreArrays, half: int) -> HloMeaning {
    if half == 0 {
        a.keys
    } else {
        a.values
    }
}

/// The bits of numbers read back as them.
pub(crate) proof fn lemma_bits_read_back(
    w: RunStart,
    new: HloMeaning,
    bits: HloMeaning,
    (c, h): (int, int),
)
    requires
        bits_of(new, bits),
    ensures
        reads_back(w, new, bits, (c, h)),
{
    reveal(reads_back);
    assert forall|e: int| (#[trigger] cell(new(w), c, h, e)) is Real implies rebitten(
        w.decode,
        cell(bits(w), c, h, e),
        Element::U16,
        Element::Bf16,
    ) == cell(new(w), c, h, e) by {
        reveal(bits_of);
        lemma_there_and_back(w, cell(new(w), c, h, e));
    }
}

/// The rows that the attention is to read for row `t` of request `r`: its request's keys (`half` 0)
/// or values (1) at `n` positions from the first.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn members(y: ReadAfterStore, w: RunStart, r: int, half: int, n: int) -> Seq<
    TensorNumbers,
> {
    Seq::new(
        n as nat,
        |j: int| numbers_at(y.call.z.dim as nat, |e: int| y.member(w, r, half, j, e)),
    )
}

/// The same from position `from` up to, not with, position `n`: what a row sees through a window.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn members_from(
    y: ReadAfterStore,
    w: RunStart,
    (r, half): (int, int),
    (from, n): (int, int),
) -> Seq<TensorNumbers> {
    Seq::new(
        (n - from) as nat,
        |j: int| numbers_at(y.call.z.dim as nat, |e: int| y.member(w, r, half, from + j, e)),
    )
}

/// From the first position on they are all.
pub(crate) proof fn lemma_from_the_first(
    y: ReadAfterStore,
    w: RunStart,
    (r, half): (int, int),
    n: int,
)
    ensures
        members_from(y, w, (r, half), (0, n)) == members(y, w, r, half, n),
{
    let (a, b) = (members_from(y, w, (r, half), (0, n)), members(y, w, r, half, n));
    assert forall|j: int| 0 <= j < a.len() implies a[j] == b[j] by {
        assert(a[j] =~= b[j]);
    }
    assert(a =~= b);
}

/// **What the port shows row `t`** is what the pool had of its request before the step, from the
/// first position on that the row sees. A fact about the port's view, a condition here.
#[verifier::opaque]
pub open spec fn old_rows_are(
    old: ListMeaning,
    y: ReadAfterStore,
    w: RunStart,
    t: int,
    r: int,
    half: int,
    from: int,
) -> bool {
    old(w, y.call.chip, t) == members_from(y, w, (r, half), (from, y.had(r)))
}

/// A number that is known is its bits read back.
proof fn lemma_there_and_back(w: RunStart, x: HloNum)
    requires
        x is Real,
    ensures
        rebitten(
            w.decode,
            rebitten(w.decode, x, Element::Bf16, Element::U16),
            Element::U16,
            Element::Bf16,
        ) == x,
{
    reveal(rebitten);
}

/// The step's own part of it: the member at the position of row `h` is that row's number.
pub(crate) proof fn lemma_own_member(
    y: ReadAfterStore,
    w: RunStart,
    new: HloMeaning,
    at: (int, int),
    h: int,
    e: int,
)
    requires
        y.had(at.0) >= 0 && y.call.start(at.0) <= h,
        at.1 == 0 || at.1 == 1,
        reads_back(w, new, half_of(y.from, at.1), (y.call.chip, h)),
        0 <= e < new(w).ty.shape[1] && cell(new(w), y.call.chip, h, e) is Real,
    ensures
        y.member(w, at.0, at.1, y.had(at.0) + (h - y.call.start(at.0)), e) == cell(
            new(w),
            y.call.chip,
            h,
            e,
        ),
{
    reveal(ReadAfterStore::member);
    reveal(reads_back);
    let c = cell(new(w), y.call.chip, h, e);
    assert(c is Real);
}

/// **The two lists are one**, for row `t` of request `r`: `new` is the body node's value, whose
/// bits the store was given, and `first` has the request's first row in this call.
pub proof fn lemma_members_are_the_list(
    y: ReadAfterStore,
    w: RunStart,
    old: ListMeaning,
    new: HloMeaning,
    first: FirstRow,
    at: (int, int, int),
    from: int,
)
    requires
        0 <= from <= y.had(at.1),
        y.call.is_row_of(at.0, at.1) && y.had(at.1) >= 0,
        at.2 == 0 || at.2 == 1,
        first(w, at.0) == y.call.start(at.1),
        old_rows_are(old, y, w, at.0, at.1, at.2, from),
        forall|h: int|
            y.call.start(at.1) <= h <= at.0 ==> #[trigger] reads_back(
                w,
                new,
                half_of(y.from, at.2),
                (y.call.chip, h),
            ),
        new(w).ty.shape[1] == y.call.z.dim,
        forall|h: int, e: int|
            y.call.start(at.1) <= h <= at.0 && 0 <= e < y.call.z.dim ==> (#[trigger] cell(
                new(w),
                y.call.chip,
                h,
                e,
            )) is Real,
    ensures
        gone_on(old, new, first)(w, y.call.chip, at.0) == members_from(
            y,
            w,
            (at.1, at.2),
            (from, y.call.position(at.0, at.1) + 1),
        ),
{
    reveal(reads_back);
    let (t, r, half) = at;
    let (c, had, start) = (y.call.chip, y.had(r), y.call.start(r));
    let (mine, theirs) = (
        gone_on(old, new, first)(w, c, t),
        members_from(y, w, (r, half), (from, y.call.position(t, r) + 1)),
    );
    assert(old(w, c, t) == members_from(y, w, (r, half), (from, had))) by {
        reveal(old_rows_are);
    }
    assert(mine.len() == theirs.len());
    assert forall|j: int| 0 <= j < mine.len() implies mine[j] == theirs[j] by {
        if from + j >= had {
            let h = start + (from + j - had);
            assert forall|e: int| 0 <= e < y.call.z.dim implies #[trigger] theirs[j].get(e) == cell(
                new(w),
                c,
                h,
                e,
            ) by {
                assert(cell(new(w), c, h, e) is Real);
                assert(reads_back(w, new, half_of(y.from, half), (c, h)));
                lemma_own_member(y, w, new, (r, half), h, e);
            }
            assert(mine[j] == numbers_of_row(new(w), c, h));
        }
        assert(mine[j] =~= theirs[j]);
    }
    assert(mine =~= theirs);
}

} // verus!
