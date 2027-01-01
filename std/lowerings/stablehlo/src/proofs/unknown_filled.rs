//! **What a pinned kernel gives whatever the numbers are that nobody knows** (`known_of`).
//!
//! In the meaning of a program a kernel is a function of its operands (`RunStart::kernels`), and
//! it gives some value also where they are not known. A module hands it such operands; the lines
//! of its text hand it integers, those that the chip has there, and it may give them another value.
//! So a module's run takes of a kernel `K` only what `K` gives however the unknown elements are
//! filled in (`fills`). That is what the lines have too (`lemma_kernel_goes_along`).
//!
//! It is derived from `K`, and it says less than `K`: nobody believes anything of it. Where all
//! elements are known it is `K` (`lemma_known_where_all_is`), and where the result hangs on an
//! unknown one it is nothing (`lemma_nothing_where_it_hangs`).
#[cfg(verus_keep_ghost)]
use crate::calls::PinnedKernel;
#[cfg(verus_keep_ghost)]
use crate::ir::{Element, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::{border::has_place, num::*, ops::*, HloElements, KernelResults};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Operands that fill others
/// **`more` fills `xs`**: the same types, and each element that `xs` knows. Where `xs` does not
/// know one, `more` may have any.
#[verifier::opaque]
pub open spec fn fills(more: Seq<HloValue>, xs: Seq<HloValue>) -> bool {
    &&& more.len() == xs.len()
    &&& forall|j: int| 0 <= j < xs.len() ==> (#[trigger] more[j]).ty == xs[j].ty
    &&& forall|j: int, c: int, i: HloIndex|
        0 <= j < xs.len() && !((xs[j].at)(c, i) is Unknown) ==> #[trigger] (more[j].at)(c, i) == (
        xs[j].at)(c, i)
}

/// Each element is an integer or not known. So it is in the reading that says nothing of floats.
#[verifier::opaque]
pub open spec fn only_integers(xs: Seq<HloValue>) -> bool {
    forall|j: int, c: int, i: HloIndex|
        0 <= j < xs.len() ==> {
            let x = #[trigger] (xs[j].at)(c, i);
            x is Int || x is Unknown
        }
}

/// Kernel `k` gives `r` there for all operands that fill `xs`.
#[verifier::opaque]
pub open spec fn gives_always(
    kernels: KernelResults,
    k: PinnedKernel,
    xs: Seq<HloValue>,
    n: int,
    (c, i): (int, HloIndex),
    r: HloNum,
) -> bool {
    forall|more: Seq<HloValue>| fills(more, xs) ==> #[trigger] kernels(k, more, n)(c, i) == r
}

/// **What the kernels give whatever the unknown elements are**, and nothing else. Of operands that
/// hold only integers a result that is no integer is not taken: in the reading without floats a
/// value is an integer or nothing.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn known_of(kernels: KernelResults) -> KernelResults {
    |k: PinnedKernel, xs: Seq<HloValue>, n: int|
        |c: int, i: HloIndex|
            {
                let r = kernels(k, xs, n)(c, i);
                if gives_always(kernels, k, xs, n, (c, i), r) && (r is Int || !only_integers(xs)) {
                    r
                } else {
                    HloNum::Unknown
                }
            }
}

/// Operands fill themselves.
pub proof fn lemma_fills_itself(xs: Seq<HloValue>)
    ensures
        fills(xs, xs),
{
    reveal(fills);
}

/// What it says, the kernel gives, for all operands that fill these.
pub proof fn lemma_kernel_goes_along(
    kernels: KernelResults,
    k: PinnedKernel,
    (more, xs): (Seq<HloValue>, Seq<HloValue>),
    n: int,
    (c, i): (int, HloIndex),
)
    requires
        fills(more, xs),
    ensures
        ({
            let r = known_of(kernels)(k, xs, n)(c, i);
            &&& r is Unknown || r == kernels(k, more, n)(c, i)
            &&& only_integers(xs) ==> r is Unknown || r is Int
        }),
{
    reveal(gives_always);
    assert(kernels(k, more, n)(c, i) == kernels(k, more, n)(c, i));
}

/// **What a statement of a kernel has to show, that it be true of this too**: that the kernel gives
/// `r` for all operands that fill these, and that `r` is an integer or some operand holds a number
/// that is none.
pub proof fn lemma_known_says(
    kernels: KernelResults,
    k: PinnedKernel,
    xs: Seq<HloValue>,
    n: int,
    (c, i): (int, HloIndex),
    r: HloNum,
)
    requires
        forall|more: Seq<HloValue>| fills(more, xs) ==> #[trigger] kernels(k, more, n)(c, i) == r,
        r is Int || r is Unknown || !only_integers(xs),
    ensures
        known_of(kernels)(k, xs, n)(c, i) == r,
{
    lemma_fills_itself(xs);
    assert(kernels(k, xs, n)(c, i) == r);
    reveal(gives_always);
}

// ---------------------------------------------------------------- Where all is known
/// A kernel's result hangs on the elements that the chips have, and on nothing beside them.
#[verifier::opaque]
pub open spec fn looks_inside(kernels: KernelResults, chips: nat) -> bool {
    forall|k: PinnedKernel, xs: Seq<HloValue>, ys: Seq<HloValue>, n: int|
        #![trigger kernels(k, xs, n), kernels(k, ys, n)]
        xs.len() == ys.len() && (forall|j: int|
            0 <= j < xs.len() ==> (#[trigger] xs[j]).ty == ys[j].ty) && (forall|
            j: int,
            c: int,
            i: HloIndex,
        |
            0 <= j < xs.len() && has_place(chips, xs[j].ty.shape, c, i) ==> #[trigger] (xs[j].at)(
                c,
                i,
            ) == (ys[j].at)(c, i)) ==> kernels(k, xs, n) == kernels(k, ys, n)
}

/// Every element that a chip has is known.
#[verifier::opaque]
pub open spec fn all_known_inside(xs: Seq<HloValue>, chips: nat) -> bool {
    forall|j: int, c: int, i: HloIndex|
        0 <= j < xs.len() && has_place(chips, xs[j].ty.shape, c, i) ==> !(#[trigger] (xs[j].at)(
            c,
            i,
        ) is Unknown)
}

/// **Where every element is known this is the kernel**: it weakens none in a run whose numbers are
/// known. A result that is no integer, of operands that hold only integers, is the one thing that
/// it leaves out.
///
/// **No proof needs this**: it is here for the reader, who may ask whether `known_of` says too
/// little of a kernel. That a kernel looks inside its arrays alone is shown of none and believed of
/// none; it is a premise of this lemma, and of no theorem.
pub proof fn lemma_known_where_all_is(
    kernels: KernelResults,
    k: PinnedKernel,
    xs: Seq<HloValue>,
    n: int,
    (c, i): (int, HloIndex),
    chips: nat,
)
    requires
        looks_inside(kernels, chips) && all_known_inside(xs, chips),
        kernels(k, xs, n)(c, i) is Int || !only_integers(xs),
    ensures
        known_of(kernels)(k, xs, n)(c, i) == kernels(k, xs, n)(c, i),
{
    assert forall|more: Seq<HloValue>| fills(more, xs) implies #[trigger] kernels(k, more, n)(c, i)
        == kernels(k, xs, n)(c, i) by {
        reveal(fills);
        reveal(all_known_inside);
        reveal(looks_inside);
        assert(kernels(k, more, n) == kernels(k, xs, n));
    }
    lemma_known_says(kernels, k, xs, n, (c, i), kernels(k, xs, n)(c, i));
}

// ---------------------------------------------------------------- Where it hangs on an unknown one
/// **Two fillings with two results give nothing.**
pub proof fn lemma_nothing_where_it_hangs(
    kernels: KernelResults,
    k: PinnedKernel,
    xs: Seq<HloValue>,
    (more, other): (Seq<HloValue>, Seq<HloValue>),
    n: int,
    (c, i): (int, HloIndex),
)
    requires
        fills(more, xs) && fills(other, xs),
        kernels(k, more, n)(c, i) != kernels(k, other, n)(c, i),
    ensures
        known_of(kernels)(k, xs, n)(c, i) is Unknown,
{
    let r = kernels(k, xs, n)(c, i);
    if gives_always(kernels, k, xs, n, (c, i), r) {
        reveal(gives_always);
        assert(kernels(k, more, n)(c, i) == r && kernels(k, other, n)(c, i) == r);
    }
}

/// The value with one element put to `r`.
// verus-lint: allow(no-new-open-spec): the fillings that a proof about a kernel names
pub open spec fn put_at(x: HloValue, (c, i): (int, HloIndex), r: HloNum) -> HloValue {
    HloValue {
        ty: x.ty,
        at: |d: int, e: HloIndex|
            if d == c && e == i {
                r
            } else {
                (x.at)(d, e)
            },
    }
}

/// The operands with one element of operand `j` put to `r`.
// verus-lint: allow(no-new-open-spec): the fillings that a proof about a kernel names
pub open spec fn with_one(xs: Seq<HloValue>, j: int, at: (int, HloIndex), r: HloNum) -> Seq<
    HloValue,
> {
    xs.update(j, put_at(xs[j], at, r))
}

/// Where an element is not known, the operands with any number there fill these.
pub proof fn lemma_with_one_fills(xs: Seq<HloValue>, j: int, (c, i): (int, HloIndex), r: HloNum)
    requires
        0 <= j < xs.len() && (xs[j].at)(c, i) is Unknown,
    ensures
        fills(with_one(xs, j, (c, i), r), xs),
        (with_one(xs, j, (c, i), r)[j].at)(c, i) == r,
{
    let more = with_one(xs, j, (c, i), r);
    assert forall|m: int, d: int, e: HloIndex|
        0 <= m < xs.len() && !((xs[m].at)(d, e) is Unknown) implies #[trigger] (more[m].at)(d, e)
        == (xs[m].at)(d, e) by {
        if m == j {
            assert(!(d == c && e == i));
        }
    }
    reveal(fills);
}

/// **An element that a kernel hands on as it is stays what it is**, known or not. Where it is not
/// known, one filling has 0 there and another 1.
pub proof fn lemma_handed_on(
    kernels: KernelResults,
    k: PinnedKernel,
    xs: Seq<HloValue>,
    n: int,
    (c, i): (int, HloIndex),
    (j, d, e): (int, int, HloIndex),
)
    requires
        0 <= j < xs.len(),
        forall|more: Seq<HloValue>|
            fills(more, xs) ==> #[trigger] kernels(k, more, n)(c, i) == (more[j].at)(d, e),
    ensures
        known_of(kernels)(k, xs, n)(c, i) == (xs[j].at)(d, e),
{
    let x = (xs[j].at)(d, e);
    if x is Unknown {
        let (a, b) = (
            with_one(xs, j, (d, e), HloNum::Int(0)),
            with_one(xs, j, (d, e), HloNum::Int(1)),
        );
        lemma_with_one_fills(xs, j, (d, e), HloNum::Int(0));
        lemma_with_one_fills(xs, j, (d, e), HloNum::Int(1));
        assert(kernels(k, a, n)(c, i) == HloNum::Int(0));
        assert(kernels(k, b, n)(c, i) == HloNum::Int(1));
        lemma_nothing_where_it_hangs(kernels, k, xs, (a, b), n, (c, i));
    } else {
        assert forall|more: Seq<HloValue>| fills(more, xs) implies #[trigger] kernels(k, more, n)(
            c,
            i,
        ) == x by {
            reveal(fills);
        }
        if !(x is Int) {
            assert(!only_integers(xs)) by {
                reveal(only_integers);
            }
        }
        lemma_known_says(kernels, k, xs, n, (c, i), x);
    }
}

// ---------------------------------------------------------------- A kernel that shows it
/// A kernel whose result is 5 where its first operand begins with 0, and else 6.
spec fn five_or_six() -> KernelResults {
    |k: PinnedKernel, xs: Seq<HloValue>, n: int|
        |c: int, i: HloIndex|
            if (xs[0].at)(0, seq![0int]) == HloNum::Int(0) {
                HloNum::Int(5)
            } else {
                HloNum::Int(6)
            }
}

/// Its result hangs on that element. Where it is not known this says nothing, though the kernel
/// itself gives 6; where it is 0 it says 5.
proof fn lemma_five_or_six(k: PinnedKernel)
    ensures
        ({
            let ty = Ty { element: Element::I32, shape: seq![1u64] };
            let of = |r: HloNum| seq![HloValue { ty, at: |c: int, i: HloIndex| r }];
            let (none, zero) = (of(HloNum::Unknown), of(HloNum::Int(0)));
            &&& five_or_six()(k, none, 0)(0, seq![0int]) == HloNum::Int(6)
            &&& known_of(five_or_six())(k, none, 0)(0, seq![0int]) is Unknown
            &&& known_of(five_or_six())(k, zero, 0)(0, seq![0int]) == HloNum::Int(5)
        }),
{
    let ty = Ty { element: Element::I32, shape: seq![1u64] };
    let of = |r: HloNum| seq![HloValue { ty, at: |c: int, i: HloIndex| r }];
    let (none, zero, at) = (of(HloNum::Unknown), of(HloNum::Int(0)), (0int, seq![0int]));
    let (a, b) = (with_one(none, 0, at, HloNum::Int(0)), with_one(none, 0, at, HloNum::Int(1)));
    lemma_with_one_fills(none, 0, at, HloNum::Int(0));
    lemma_with_one_fills(none, 0, at, HloNum::Int(1));
    lemma_nothing_where_it_hangs(five_or_six(), k, none, (a, b), 0, at);
    assert forall|more: Seq<HloValue>| fills(more, zero) implies #[trigger] five_or_six()(
        k,
        more,
        0,
    )(0, seq![0int]) == HloNum::Int(5) by {
        reveal(fills);
        assert((zero[0].at)(0, seq![0int]) == HloNum::Int(0));
        assert((more[0].at)(0, seq![0int]) == HloNum::Int(0));
    }
    lemma_known_says(five_or_six(), k, zero, 0, at, HloNum::Int(5));
}

} // verus!
