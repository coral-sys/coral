//! A view of a store stays inside the row that its word names.
//!
//! A store keeps a row for each request ([`Buf::store`](crate::buffer::Buf::store)). A view finds
//! the row by one word of a table, times the bytes of a row, and what it adds to that has to stay
//! below those bytes: else it is the row beside it, which is another request's.
use crate::contract::Builder;
use crate::num::WhyNot;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::BufferIx;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{lemma_mul_nonnegative, lemma_mul_upper_bound};
use vstd::prelude::*;
use vstd::view::View as _;

verus! {

/// `b` is a store, on whichever of `gpus` GPUs.
pub closed spec fn is_a_store(b: int, stores: Seq<BufferIx>, gpus: int) -> bool {
    exists|i: int| 0 <= i < stores.len() && (#[trigger] stores[i]).0 as int / gpus == b / gpus
}

/// Cell `x` lies at one word times the bytes of a row, and less than a row further on, at every
/// point of the box.
pub closed spec fn in_its_row(dims: nat, bounds: Seq<Linear>, x: Cell) -> bool {
    &&& x.offset.words.len() == 1
    &&& forall|args: Args, pt: Point| #[trigger]
        in_box(args, pt, dims, bounds) ==> match eval_linear(args, pt, x.offset.linear) {
            Some(n) => 0 <= n && n + x.dtype.width <= x.offset.words[0].0,
            None => false,
        }
}

/// Each cell of `v` in a store lies in the row that its word names.
pub closed spec fn in_its_rows(v: View, stores: Seq<BufferIx>, gpus: int) -> bool {
    forall|c: int|
        0 <= c < v.cells.len() && is_a_store((#[trigger] v.cells[c]).buffer.0 as int, stores, gpus)
            ==> in_its_row(v.rank, v.bounds, v.cells[c])
}

/// All of them do.
pub closed spec fn all_in_rows(all: Seq<View>, stores: Seq<BufferIx>, gpus: int) -> bool {
    forall|v: int| 0 <= v < all.len() ==> in_its_rows(#[trigger] all[v], stores, gpus)
}

/// The views that the launches of `k` read and write do.
pub closed spec fn launches_keep(k: KernelContract, stores: Seq<BufferIx>, gpus: int) -> bool {
    forall|e: int|
        0 <= e < k.events.len() ==> all_in_rows((#[trigger] k.events[e]).reads, stores, gpus)
            && all_in_rows(k.events[e].writes, stores, gpus)
}

/// **Every view of a store, of a launch, an input or an output, stays inside the row that its word
/// names.**
pub closed spec fn rows_kept_apart(k: KernelContract, stores: Seq<BufferIx>, gpus: int) -> bool {
    &&& launches_keep(k, stores, gpus)
    &&& forall|p: int|
        0 <= p < k.inputs.len() ==> in_its_rows((#[trigger] k.inputs[p]).view, stores, gpus)
    &&& forall|p: int|
        0 <= p < k.outputs.len() ==> in_its_rows((#[trigger] k.outputs[p]).view, stores, gpus)
}

impl Builder {
    /// The stores, each by its number on the first GPU.
    // verus-lint: allow(no-new-open-spec): open to this crate alone, whose words build on it; a reader sees it closed
    pub open(crate) spec fn stores_said(self) -> Seq<BufferIx> {
        self.stores@
    }
}

/// Whether `b` is one.
fn a_store(b: u64, stores: &Vec<BufferIx>, gpus: u64) -> (r: bool)
    requires
        gpus > 0,
    ensures
        r == is_a_store(b as int, stores@, gpus as int),
{
    for i in 0..stores.len()
        invariant
            gpus > 0,
            forall|j: int|
                0 <= j < i ==> (#[trigger] stores@[j]).0 as int / gpus as int != b as int
                    / gpus as int,
    {
        if stores[i].0 / gpus == b / gpus {
            return true;
        }
    }
    false
}

/// The largest that coordinate `x` takes, if its bound is a number.
fn most(bounds: &Vec<LinearData>, x: &VarData) -> (r: Option<u64>)
    ensures
        r matches Some(most) ==> most < 0x8000_0000_0000_0000 && forall|
            rank: nat,
            args: Args,
            pt: Point,
        | #[trigger]
            in_box(args, pt, rank, linears_den(bounds@)) ==> match var_val(args, pt, x.den()) {
                Some(n) => 0 <= n <= most,
                None => false,
            },
{
    let VarData::Dim(d) = x else {
        return None;
    };
    if *d >= bounds.len() as u64 {
        return None;
    }
    let b = &bounds[*d as usize];
    if b.constant < 1 || b.terms.len() > 0 || b.stride_terms.len() > 0 {
        return None;
    }
    proof {
        assert forall|rank: nat, args: Args, pt: Point| #[trigger]
            in_box(args, pt, rank, linears_den(bounds@)) implies match var_val(args, pt, x.den()) {
            Some(n) => 0 <= n <= b.constant - 1,
            None => false,
        } by {
            let all = linears_den(bounds@);
            assert(all[*d as int] == b.den());
            assert(eval_linear(args, pt, all[*d as int]) == Some(b.constant as int));
        }
    }
    Some(b.constant as u64 - 1)
}

/// Whether cell `x` of a view of `rank` coordinates below `bounds` lies in the row that its word
/// names.
fn stays(Ghost(rank): Ghost<nat>, bounds: &Vec<LinearData>, x: &CellData) -> (r: bool)
    ensures
        r ==> in_its_row(rank, linears_den(bounds@), x.den()),
{
    let l = &x.offset.linear;
    if x.offset.words.len() != 1 || l.stride_terms.len() > 0 || l.constant < 0
        || x.offset.words[0].0 < 1 {
        return false;
    }
    let row = x.offset.words[0].0 as u64;
    let mut top = 0u64;
    let ghost terms = l.den().terms;
    for i in 0..l.terms.len()
        invariant
            row < 0x8000_0000_0000_0000 && top <= row,
            *l == x.offset.linear && terms == l.den().terms,
            forall|args: Args, pt: Point| #[trigger]
                in_box(args, pt, rank, linears_den(bounds@)) ==> match sum_terms(
                    args,
                    pt,
                    terms,
                    i as nat,
                ) {
                    Some(n) => 0 <= n <= top,
                    None => false,
                },
    {
        let times = l.terms[i].0;
        let Some(most) = most(bounds, &l.terms[i].1) else {
            return false;
        };
        if times < 0 {
            return false;
        }
        proof {
            lemma_mul_upper_bound(
                times as int,
                0x8000_0000_0000_0000,
                most as int,
                0x8000_0000_0000_0000,
            );
            lemma_mul_nonnegative(times as int, most as int);
        }
        let more = times as u128 * most as u128;
        if more > (row - top) as u128 {
            return false;
        }
        top += more as u64;
        proof {
            assert forall|args: Args, pt: Point| #[trigger]
                in_box(args, pt, rank, linears_den(bounds@)) implies match sum_terms(
                args,
                pt,
                terms,
                (i + 1) as nat,
            ) {
                Some(n) => 0 <= n <= top,
                None => false,
            } by {
                assert(terms[i as int] == (times as int, l.terms@[i as int].1.den()));
                let at = var_val(args, pt, terms[i as int].1)->0;
                lemma_mul_nonnegative(times as int, at);
                lemma_mul_upper_bound(times as int, times as int, at, most as int);
            }
        }
    }
    let r = l.constant as u128 + top as u128 + x.width as u128 <= row as u128;
    proof {
        if r {
            assert(x.den().offset.words[0].0 == row);
            assert forall|args: Args, pt: Point| #[trigger]
                in_box(args, pt, rank, linears_den(bounds@)) implies match eval_linear(
                args,
                pt,
                x.den().offset.linear,
            ) {
                Some(n) => 0 <= n && n + x.den().dtype.width <= row,
                None => false,
            } by {
                assert(sum_strides(args, pt, l.den().stride_terms, 0) == Some(0int));
            }
        }
    }
    r
}

/// Whether each cell of `v` in a store does.
fn all_stay(v: &ViewData, stores: &Vec<BufferIx>, gpus: u64) -> (r: bool)
    requires
        gpus > 0,
    ensures
        r ==> in_its_rows(v.den(), stores@, gpus as int),
{
    proof {
        reveal(ViewData::den);
    }
    for c in 0..v.cells.len()
        invariant
            gpus > 0,
            v.den().rank == v.rank as nat && v.den().bounds == linears_den(v.bounds@),
            v.den().cells == cells_den(v.cells@),
            forall|j: int|
                0 <= j < c && is_a_store(
                    (#[trigger] v.den().cells[j]).buffer.0 as int,
                    stores@,
                    gpus as int,
                ) ==> in_its_row(v.den().rank, v.den().bounds, v.den().cells[j]),
    {
        let x = &v.cells[c];
        assert(v.den().cells[c as int] == x.den());
        if a_store(x.buffer.0, stores, gpus) && !stays(Ghost(v.rank as nat), &v.bounds, x) {
            return false;
        }
    }
    true
}

/// Whether each of the views does.
fn views_stay(all: &Vec<ViewData>, stores: &Vec<BufferIx>, gpus: u64) -> (r: bool)
    requires
        gpus > 0,
    ensures
        r ==> all_in_rows(views_den(all@), stores@, gpus as int),
{
    for i in 0..all.len()
        invariant
            gpus > 0,
            forall|v: int|
                0 <= v < i ==> in_its_rows(#[trigger] views_den(all@)[v], stores@, gpus as int),
    {
        if !all_stay(&all[i], stores, gpus) {
            return false;
        }
        assert(views_den(all@)[i as int] == all@[i as int].den());
    }
    true
}

/// Whether each view of the launches does.
fn launches_stay(k: &ContractData, stores: &Vec<BufferIx>, gpus: u64) -> (r: bool)
    requires
        gpus > 0,
    ensures
        r ==> launches_keep(k.den(), stores@, gpus as int),
{
    proof {
        reveal(ContractData::den);
    }
    for e in 0..k.events.len()
        invariant
            gpus > 0,
            k.den().events.len() == k.events@.len(),
            forall|i: int|
                0 <= i < k.events@.len() ==> #[trigger] k.den().events[i] == k.events@[i].den(),
            forall|i: int|
                0 <= i < e ==> all_in_rows(
                    (#[trigger] k.den().events[i]).reads,
                    stores@,
                    gpus as int,
                ) && all_in_rows(k.den().events[i].writes, stores@, gpus as int),
    {
        let one = &k.events[e];
        if !views_stay(&one.reads, stores, gpus) || !views_stay(&one.writes, stores, gpus) {
            return false;
        }
        proof {
            reveal(EventData::den);
            assert(k.den().events[e as int] == one.den());
        }
    }
    true
}

/// Whether the view of each input does.
fn inputs_stay(all: &Vec<PortData>, stores: &Vec<BufferIx>, gpus: u64) -> (r: bool)
    requires
        gpus > 0,
    ensures
        r ==> forall|p: int|
            0 <= p < all@.len() ==> in_its_rows(
                (#[trigger] all@[p]).den().view,
                stores@,
                gpus as int,
            ),
{
    for p in 0..all.len()
        invariant
            gpus > 0,
            forall|i: int|
                0 <= i < p ==> in_its_rows((#[trigger] all@[i]).den().view, stores@, gpus as int),
    {
        if !all_stay(&all[p].view, stores, gpus) {
            return false;
        }
    }
    true
}

/// Whether the view of each output does.
fn outputs_stay(all: &Vec<OutputData>, stores: &Vec<BufferIx>, gpus: u64) -> (r: bool)
    requires
        gpus > 0,
    ensures
        r ==> forall|p: int|
            0 <= p < all@.len() ==> in_its_rows(
                (#[trigger] all@[p]).den().view,
                stores@,
                gpus as int,
            ),
{
    for p in 0..all.len()
        invariant
            gpus > 0,
            forall|i: int|
                0 <= i < p ==> in_its_rows((#[trigger] all@[i]).den().view, stores@, gpus as int),
    {
        if !all_stay(&all[p].view, stores, gpus) {
            return false;
        }
    }
    true
}

/// Why a view of a store may leave the row that its word names.
pub(crate) fn refuses_other_rows(k: &ContractData, stores: &Vec<BufferIx>, gpus: u64) -> (r: Option<
    WhyNot,
>)
    ensures
        r is None ==> rows_kept_apart(k.den(), stores@, gpus as int),
{
    if gpus > 0 && launches_stay(k, stores, gpus) && inputs_stay(&k.inputs, stores, gpus)
        && outputs_stay(&k.outputs, stores, gpus) {
        proof {
            reveal(ContractData::den);
            assert forall|p: int| 0 <= p < k.den().inputs.len() implies in_its_rows(
                (#[trigger] k.den().inputs[p]).view,
                stores@,
                gpus as int,
            ) by {
                assert(k.den().inputs[p] == k.inputs@[p].den());
            }
            assert forall|p: int| 0 <= p < k.den().outputs.len() implies in_its_rows(
                (#[trigger] k.den().outputs[p]).view,
                stores@,
                gpus as int,
            ) by {
                assert(k.den().outputs[p] == k.outputs@[p].den());
            }
        }
        None
    } else {
        Some(
            "a view of a store leaves the row that its word names, or names none: it may be another request's",
        )
    }
}

} // verus!
