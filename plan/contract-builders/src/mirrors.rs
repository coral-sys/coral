//! An input that holds the values of another one, a copy: the same buffer on another GPU, or, on a
//! mesh of chips that are one device, the same view in another buffer.
//!
//! **The builder knows no values.** It asks where a copy lies, and not whether it is one: the copy
//! of another weight of the same shape, or a piece of a cut weight, looks right here. The plan
//! check refuses both, since a copy and its port have to be one value of the graph (`mirror_ok`,
//! coral-plan-units).
use crate::num::WhyNot;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::BufferIx;
use coral_plan_ir::terms::{affine_eq, affines_eq, linear_eq, linears_eq};
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::{Cell, View};
use vstd::prelude::*;
use vstd::view::View as _;

verus! {

/// Cell by cell, `v` lies in the buffers of `w` on another of `gpus` GPUs. A buffer's number is its
/// place times the GPUs, and its GPU.
pub closed spec fn on_another_gpu(v: View, w: View, gpus: int) -> bool {
    &&& gpus > 1 && v.cells.len() == w.cells.len() && v.cells.len() > 0
    &&& forall|c: int|
        #![trigger v.cells[c]]
        0 <= c < v.cells.len() ==> v.cells[c].buffer.0 != w.cells[c].buffer.0
            && v.cells[c].buffer.0 as int / gpus == w.cells[c].buffer.0 as int / gpus
}

/// `on_another_gpu`, soundly.
pub(crate) fn check_on_another_gpu(v: &ViewData, w: &ViewData, gpus: u64) -> (r: bool)
    ensures
        r ==> on_another_gpu(v.den(), w.den(), gpus as int),
{
    if gpus < 2 || v.cells.len() != w.cells.len() || v.cells.len() == 0 {
        return false;
    }
    for c in 0..v.cells.len()
        invariant
            gpus > 1 && v.cells@.len() == w.cells@.len(),
            forall|i: int|
                0 <= i < c ==> (#[trigger] v.cells@[i]).buffer.0 != w.cells@[i].buffer.0
                    && v.cells@[i].buffer.0 / gpus == w.cells@[i].buffer.0 / gpus,
    {
        let (a, b) = (v.cells[c].buffer.0, w.cells[c].buffer.0);
        if a == b || a / gpus != b / gpus {
            return false;
        }
    }
    proof {
        reveal(ViewData::den);
        assert forall|c: int|
            #![trigger v.den().cells[c]]
            0 <= c < v.den().cells.len() implies v.den().cells[c].buffer.0
            != w.den().cells[c].buffer.0 && v.den().cells[c].buffer.0 as int / gpus as int
            == w.den().cells[c].buffer.0 as int / gpus as int by {
            assert(v.den().cells[c] == v.cells@[c].den());
            assert(w.den().cells[c] == w.cells@[c].den());
        }
    }
    true
}

/// `v` is the view `w` in other buffers, cell by cell, and differs in nothing else: a copy on
/// another chip of a mesh, whose chips have a buffer each on one device.
pub closed spec fn in_other_buffers(v: View, w: View) -> bool {
    &&& v.cells.len() == w.cells.len() && v.cells.len() > 0
    &&& v == (View { cells: v.cells, ..w })
    &&& forall|c: int|
        #![trigger v.cells[c]]
        0 <= c < v.cells.len() ==> v.cells[c].buffer != w.cells[c].buffer && v.cells[c] == (Cell {
            buffer: v.cells[c].buffer,
            ..w.cells[c]
        })
}

/// `in_other_buffers`, soundly.
pub(crate) fn check_in_other_buffers(v: &ViewData, w: &ViewData) -> (r: bool)
    ensures
        r ==> in_other_buffers(v.den(), w.den()),
{
    if v.rank != w.rank || v.codec != w.codec || v.write_units.len() != 0 || w.write_units.len()
        != 0 || v.cells.len() != w.cells.len() || v.cells.len() == 0 {
        return false;
    }
    if !linears_eq(&v.bounds, &w.bounds) || !affines_eq(&v.guards, &w.guards) || !linear_eq(
        &v.lane,
        &w.lane,
    ) {
        return false;
    }
    for c in 0..v.cells.len()
        invariant
            v.cells@.len() == w.cells@.len(),
            forall|i: int|
                0 <= i < c ==> (#[trigger] v.cells@[i]).buffer.0 != w.cells@[i].buffer.0
                    && v.cells@[i].offset.den() == w.cells@[i].offset.den() && v.cells@[i].width
                    == w.cells@[i].width,
    {
        let (a, b) = (&v.cells[c], &w.cells[c]);
        if a.buffer.0 == b.buffer.0 || a.width != b.width || !affine_eq(&a.offset, &b.offset) {
            return false;
        }
    }
    proof {
        reveal(ViewData::den);
        let (x, y) = (v.den(), w.den());
        assert(x.write_units =~= y.write_units);
        assert(x == (View { cells: x.cells, ..y }));
        assert forall|c: int|
            #![trigger x.cells[c]]
            0 <= c < x.cells.len() implies x.cells[c].buffer != y.cells[c].buffer && x.cells[c] == (
        Cell { buffer: x.cells[c].buffer, ..y.cells[c] }) by {
            assert(x.cells[c] == v.cells@[c].den());
            assert(y.cells[c] == w.cells@[c].den());
        }
    }
    true
}

/// Some cell of `v` and some cell of `w` lie in one buffer.
pub closed spec fn share_a_buffer(v: View, w: View) -> bool {
    exists|i: int, j: int|
        0 <= i < v.cells.len() && 0 <= j < w.cells.len() && (#[trigger] v.cells[i]).buffer == (
        #[trigger] w.cells[j]).buffer
}

/// A buffer of `k` that holds the values of another input is shown as nothing else: no input with
/// values of its own lies in it.
pub closed spec fn mirrors_are_that_alone(k: KernelContract) -> bool {
    forall|p: int, q: int|
        0 <= p < k.inputs.len() && 0 <= q < k.inputs.len() && (
        #[trigger] k.inputs[p]).mirror is Some && (#[trigger] k.inputs[q]).mirror is None
            ==> !share_a_buffer(k.inputs[p].view, k.inputs[q].view)
}

/// Whether some cell of `w` lies in buffer `b`.
fn lies_in(b: &BufferIx, w: &ViewData) -> (r: bool)
    ensures
        r == exists|j: int| 0 <= j < w.cells@.len() && (#[trigger] w.cells@[j]).buffer.0 == b.0,
{
    for j in 0..w.cells.len()
        invariant
            forall|k: int| 0 <= k < j ==> (#[trigger] w.cells@[k]).buffer.0 != b.0,
    {
        if w.cells[j].buffer.0 == b.0 {
            return true;
        }
    }
    false
}

/// The cells of a view, one by one.
proof fn cells_said(v: ViewData)
    ensures
        v.den().cells.len() == v.cells@.len(),
        forall|i: int|
            0 <= i < v.cells@.len() ==> (#[trigger] v.den().cells[i]).buffer.0
                == v.cells@[i].buffer.0,
{
    reveal(ViewData::den);
}

/// `share_a_buffer`.
fn shares(v: &ViewData, w: &ViewData) -> (r: bool)
    ensures
        !r ==> !share_a_buffer(v.den(), w.den()),
{
    for i in 0..v.cells.len()
        invariant
            forall|a: int, b: int|
                0 <= a < i && 0 <= b < w.cells@.len() ==> (#[trigger] v.cells@[a]).buffer.0 != (
                #[trigger] w.cells@[b]).buffer.0,
    {
        if lies_in(&v.cells[i].buffer, w) {
            return true;
        }
    }
    proof {
        cells_said(*v);
        cells_said(*w);
        assert forall|i: int, j: int|
            0 <= i < v.den().cells.len() && 0 <= j < w.den().cells.len() implies (
        #[trigger] v.den().cells[i]).buffer != (#[trigger] w.den().cells[j]).buffer by {
            assert(v.cells@[i].buffer.0 != w.cells@[j].buffer.0);
        }
    }
    false
}

/// Whether an input of `all` with values of its own lies in a buffer of `v`.
fn shown_as_its_own(v: &ViewData, all: &Vec<PortData>) -> (r: bool)
    ensures
        !r ==> forall|q: int|
            0 <= q < all@.len() && (#[trigger] all@[q]).mirror is None ==> !share_a_buffer(
                v.den(),
                all@[q].view.den(),
            ),
{
    for q in 0..all.len()
        invariant
            forall|b: int|
                0 <= b < q && (#[trigger] all@[b]).mirror is None ==> !share_a_buffer(
                    v.den(),
                    all@[b].view.den(),
                ),
    {
        if all[q].mirror.is_none() && shares(v, &all[q].view) {
            return true;
        }
    }
    false
}

/// Why a buffer of `k` that holds the values of another input is shown as an input of its own too.
fn refuses_shown_twice(k: &ContractData) -> (r: Option<WhyNot>)
    ensures
        r is None ==> mirrors_are_that_alone(k.den()),
{
    let all = &k.inputs;
    for p in 0..all.len()
        invariant
            *all == k.inputs,
            forall|a: int, b: int|
                0 <= a < p && 0 <= b < all@.len() && (#[trigger] all@[a]).mirror is Some && (
                #[trigger] all@[b]).mirror is None ==> !share_a_buffer(
                    all@[a].view.den(),
                    all@[b].view.den(),
                ),
    {
        if all[p].mirror.is_some() && shown_as_its_own(&all[p].view, all) {
            return Some(
                "an input holds the values of another one, and its buffer is shown as an input of its own too",
            );
        }
    }
    proof {
        reveal(ContractData::den);
        assert forall|p: int, q: int|
            0 <= p < k.den().inputs.len() && 0 <= q < k.den().inputs.len() && (
            #[trigger] k.den().inputs[p]).mirror is Some && (
            #[trigger] k.den().inputs[q]).mirror is None implies !share_a_buffer(
            k.den().inputs[p].view,
            k.den().inputs[q].view,
        ) by {
            assert(k.den().inputs[p] == all@[p].den());
            assert(k.den().inputs[q] == all@[q].den());
        }
    }
    None
}

/// The view `v` may be a copy of the view `w`: the same buffer on another of `gpus` GPUs, or, in
/// the contract of one device, the same view in other buffers.
pub closed spec fn may_be_a_copy(v: View, w: View, gpus: int) -> bool {
    on_another_gpu(v, w, gpus) || (gpus == 1 && in_other_buffers(v, w))
}

/// Each input of `k` that holds the values of another one lies where a copy of it may.
pub closed spec fn mirrors_lie_apart(k: KernelContract, gpus: int) -> bool {
    forall|p: int|
        0 <= p < k.inputs.len() ==> ((#[trigger] k.inputs[p]).mirror matches Some(of) ==> of
            < k.inputs.len() && may_be_a_copy(k.inputs[p].view, k.inputs[of as int].view, gpus))
}

/// Why an input of `k` does not hold the values that it says.
pub(crate) fn refuses_mirrors(k: &ContractData, gpus: u64) -> (r: Option<WhyNot>)
    ensures
        r is None ==> mirrors_lie_apart(k.den(), gpus as int) && mirrors_are_that_alone(k.den()),
{
    let all = &k.inputs;
    for p in 0..all.len()
        invariant
            *all == k.inputs,
            forall|i: int|
                0 <= i < p ==> ((#[trigger] all@[i]).mirror matches Some(of) ==> of < all@.len()
                    && may_be_a_copy(all@[i].view.den(), all@[of as int].view.den(), gpus as int)),
    {
        if let Some(of) = all[p].mirror {
            if of >= all.len() as u64 {
                return Some("an input holds the values of one that the contract has not");
            }
            let (own, first) = (&all[p].view, &all[of as usize].view);
            if !check_on_another_gpu(own, first, gpus) && !(gpus == 1 && check_in_other_buffers(
                own,
                first,
            )) {
                return Some(
                    if gpus == 1 {
                        "an input holds the values of another one: the same view in another buffer"
                    } else {
                        "an input holds the values of another one: the same buffer on another GPU"
                    },
                );
            }
        }
    }
    proof {
        reveal(ContractData::den);
        reveal(PortData::den);
        assert forall|p: int| 0 <= p < k.den().inputs.len() implies ((
        #[trigger] k.den().inputs[p]).mirror matches Some(of) ==> of < k.den().inputs.len()
            && may_be_a_copy(
            k.den().inputs[p].view,
            k.den().inputs[of as int].view,
            gpus as int,
        )) by {
            assert(k.den().inputs[p] == all@[p].den());
            if let Some(of) = all@[p].mirror {
                assert(k.den().inputs[of as int] == all@[of as int].den());
            }
        }
    }
    refuses_shown_twice(k)
}

} // verus!
#[cfg(test)]
#[path = "mirrors_tests.rs"]
mod tests;
