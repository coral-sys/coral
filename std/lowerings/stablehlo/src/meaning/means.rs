//! **What each call of the builder adds**, as a function of what the values before it are: the
//! operations of [`crate::meaning::ops`] with their operands not yet given a run. The builder's
//! postconditions are equations between these, with no quantifier, so that an operator of twenty
//! calls costs its proof twenty equations.
#[cfg(verus_keep_ghost)]
use crate::calls::PinnedKernel;
#[cfg(verus_keep_ghost)]
use crate::ir::{BinaryOperation, Fold, Number, Order, Ty, UnaryOperation};
#[cfg(verus_keep_ghost)]
use crate::layout::Cut;
#[cfg(verus_keep_ghost)]
use crate::meaning::drawn;
#[cfg(verus_keep_ghost)]
use crate::meaning::ops;
#[cfg(verus_keep_ghost)]
use crate::meaning::ops::HloValue;
#[cfg(verus_keep_ghost)]
use crate::meaning::{HloMeaning, RunStart};
use vstd::prelude::*;

verus! {

/// The values of `xs` in one run.
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn all_in(xs: Seq<HloMeaning>, w: RunStart) -> Seq<HloValue> {
    Seq::new(xs.len(), |j: int| xs[j](w))
}

/// [`ops::constant`].
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn constant(n: Number, to: Ty) -> HloMeaning {
    |w: RunStart| ops::constant(w, n, to)
}

/// [`ops::iota`].
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn iota(dim: int, to: Ty) -> HloMeaning {
    |w: RunStart| ops::iota(w, dim, to)
}

/// [`ops::chip_index`].
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn chip_index(to: Ty) -> HloMeaning {
    |w: RunStart| ops::chip_index(w, to)
}

/// [`ops::convert`].
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn convert(x: HloMeaning, to: Ty) -> HloMeaning {
    |w: RunStart| ops::convert(w, x(w), to)
}

/// [`ops::bits_as`].
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn bits_as(x: HloMeaning, to: Ty) -> HloMeaning {
    |w: RunStart| ops::bits_as(w, x(w), to)
}

/// [`ops::unary`].
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn unary(op: UnaryOperation, x: HloMeaning, to: Ty) -> HloMeaning {
    |w: RunStart| ops::unary(w, op, x(w), to)
}

/// [`ops::binary`].
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn binary(op: BinaryOperation, x: HloMeaning, y: HloMeaning, to: Ty) -> HloMeaning {
    |w: RunStart| ops::binary(w, op, x(w), y(w), to)
}

/// [`ops::compare`].
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn compare(order: Order, x: HloMeaning, y: HloMeaning, to: Ty) -> HloMeaning {
    |w: RunStart| ops::compare(w, order, x(w), y(w), to)
}

/// [`ops::select`].
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn select(on: HloMeaning, yes: HloMeaning, no: HloMeaning, to: Ty) -> HloMeaning {
    |w: RunStart| ops::select(w, on(w), yes(w), no(w), to)
}

/// [`ops::reshape`].
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn reshape(x: HloMeaning, to: Ty) -> HloMeaning {
    |w: RunStart| ops::reshape(w, x(w), to)
}

/// [`ops::barrier`].
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn barrier(x: HloMeaning, to: Ty) -> HloMeaning {
    |w: RunStart| ops::barrier(w, x(w), to)
}

/// [`ops::transpose`].
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn transpose(perm: Seq<usize>, x: HloMeaning, to: Ty) -> HloMeaning {
    |w: RunStart| ops::transpose(w, perm, x(w), to)
}

/// [`ops::broadcast`].
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn broadcast(dims: Seq<usize>, x: HloMeaning, to: Ty) -> HloMeaning {
    |w: RunStart| ops::broadcast(w, dims, x(w), to)
}

/// [`ops::slice`].
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn slice(from: Seq<u64>, x: HloMeaning, to: Ty) -> HloMeaning {
    |w: RunStart| ops::slice(w, from, x(w), to)
}

/// [`ops::take_rows`].
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn take_rows(x: HloMeaning, at: HloMeaning, to: Ty) -> HloMeaning {
    |w: RunStart| ops::take_rows(w, x(w), at(w), to)
}

/// [`ops::take_along`].
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn take_along(x: HloMeaning, at: HloMeaning, to: Ty) -> HloMeaning {
    |w: RunStart| ops::take_along(w, x(w), at(w), to)
}

/// [`ops::put_rows`].
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn put_rows(x: HloMeaning, at: HloMeaning, rows: HloMeaning, to: Ty) -> HloMeaning {
    |w: RunStart| ops::put_rows(w, x(w), at(w), rows(w), to)
}

/// [`ops::put_rows_all_differ`].
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn put_rows_all_differ(
    x: HloMeaning,
    at: HloMeaning,
    rows: HloMeaning,
    to: Ty,
) -> HloMeaning {
    |w: RunStart| ops::put_rows_all_differ(w, x(w), at(w), rows(w), to)
}

/// [`ops::dot`].
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn dot(
    batch: (Seq<usize>, Seq<usize>),
    contract: (Seq<usize>, Seq<usize>),
    x: HloMeaning,
    y: HloMeaning,
    to: Ty,
) -> HloMeaning {
    |w: RunStart| ops::dot(w, batch, contract, x(w), y(w), to)
}

/// [`ops::reduce`].
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn reduce(f: Fold, dims: Seq<usize>, x: HloMeaning, to: Ty) -> HloMeaning {
    |w: RunStart| ops::reduce(w, f, dims, x(w), to)
}

/// [`ops::is_none`].
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn is_none(x: HloMeaning, to: Ty) -> HloMeaning {
    |w: RunStart| ops::is_none(w, x(w), to)
}

/// [`drawn::luck`].
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn luck(at: int, to: Ty) -> HloMeaning {
    |w: RunStart| drawn::luck(w, at, to)
}

/// [`drawn::rank_key`].
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn rank_key(x: HloMeaning, bits: HloMeaning, to: Ty) -> HloMeaning {
    |w: RunStart| drawn::rank_key(w, x(w), bits(w), to)
}

/// [`drawn::front`].
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn front(
    bits: int,
    of: (HloMeaning, HloMeaning, HloMeaning, HloMeaning),
    to: Ty,
) -> HloMeaning {
    |w: RunStart| drawn::front(w, bits, (of.0(w), of.1(w), of.2(w), of.3(w)), to)
}

/// [`ops::clamp`].
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn clamp(at: int, bounds: (int, int), x: HloMeaning, to: Ty) -> HloMeaning {
    |w: RunStart| ops::clamp(w, at, bounds, x(w), to)
}

/// [`ops::sorted`].
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn sorted(at: int, keys: HloMeaning, x: HloMeaning, to: Ty) -> HloMeaning {
    |w: RunStart| ops::sorted(w, at, keys(w), x(w), to)
}

/// [`ops::all_reduce`].
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn all_reduce(parts: int, x: HloMeaning, to: Ty) -> HloMeaning {
    |w: RunStart| ops::all_reduce(w, parts, x(w), to)
}

/// [`ops::all_gather`].
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn all_gather(cut: Cut, x: HloMeaning, to: Ty) -> HloMeaning {
    |w: RunStart| ops::all_gather(w, cut, x(w), to)
}

/// [`ops::all_to_all`].
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn all_to_all(from: Cut, along: int, x: HloMeaning, to: Ty) -> HloMeaning {
    |w: RunStart| ops::all_to_all(w, from, along, x(w), to)
}

/// [`ops::concatenate`].
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn concatenate(dim: int, parts: Seq<HloMeaning>, to: Ty) -> HloMeaning {
    |w: RunStart| ops::concatenate(w, dim, all_in(parts, w), to)
}

/// [`ops::called`].
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn called(kernel: PinnedKernel, xs: Seq<HloMeaning>, k: int, to: Ty) -> HloMeaning {
    |w: RunStart| ops::called(w, kernel, all_in(xs, w), k, to)
}

} // verus!
