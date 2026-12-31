//! **A mask hides no operand whole**: `masked![..]` names cells that a launch loads and that count
//! for nothing. Where an input shows cells of the same buffer, the mask stands under a condition
//! that the input does not have, or it covers what an operation computes from.
//!
//! What it cannot see: a condition that says nothing (`0 <= t`), and whether the condition leaves
//! out every cell that the item uses. A cell that one item masks another may well use: a token's
//! block loads the positions of the tokens behind it.
use crate::num::WhyNot;
use coral_plan_ir::data::*;
use coral_plan_ir::terms::affine_eq;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::Port;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{Affine, View};
use vstd::prelude::*;
use vstd::view::View as _;

verus! {

/// The first cells of `a` and of `b` lie in one buffer.
pub closed spec fn of_one_buffer(a: View, b: View) -> bool {
    a.cells.len() > 0 && b.cells.len() > 0 && a.cells[0].buffer == b.cells[0].buffer
}

/// One of the conditions `a` is none of `b`.
pub closed spec fn asks_more(a: Seq<Affine>, b: Seq<Affine>) -> bool {
    exists|g: int| 0 <= g < a.len() && !b.contains(#[trigger] a[g])
}

/// Each of the views `masked` has a condition that no input of its buffer has.
pub closed spec fn masks_ask_more(inputs: Seq<Port>, masked: Seq<View>) -> bool {
    forall|m: int, i: int|
        #![trigger masked[m], inputs[i]]
        0 <= m < masked.len() && 0 <= i < inputs.len() && of_one_buffer(masked[m], inputs[i].view)
            ==> asks_more(masked[m].guards, inputs[i].view.guards)
}

/// Whether the first cells of `a` and of `b` lie in one buffer.
fn is_of_one_buffer(a: &ViewData, b: &ViewData) -> (r: bool)
    ensures
        r == of_one_buffer(a.den(), b.den()),
{
    reveal(ViewData::den);
    a.cells.len() > 0 && b.cells.len() > 0 && a.cells[0].buffer.0 == b.cells[0].buffer.0
}

/// Whether `g` is one of `all`.
fn is_among(all: &Vec<AffineData>, g: &AffineData) -> (r: bool)
    ensures
        r == affines_den(all@).contains(g.den()),
{
    for i in 0..all.len()
        invariant
            forall|k: int| 0 <= k < i ==> #[trigger] affines_den(all@)[k] != g.den(),
    {
        if affine_eq(&all[i], g) {
            assert(affines_den(all@)[i as int] == g.den());
            return true;
        }
    }
    assert(affines_den(all@).len() == all@.len());
    false
}

/// Whether `a` has a condition that `b` has not.
fn does_ask_more(a: &ViewData, b: &ViewData) -> (r: bool)
    ensures
        r ==> asks_more(a.den().guards, b.den().guards),
{
    for g in 0..a.guards.len() {
        if !is_among(&b.guards, &a.guards[g]) {
            proof {
                reveal(ViewData::den);
                assert(a.den().guards[g as int] == a.guards@[g as int].den());
                assert(b.den().guards == affines_den(b.guards@));
            }
            return true;
        }
    }
    false
}

/// Whether the mask `v` has a condition that no input of its buffer has.
fn asks_more_than_inputs(inputs: &Vec<PortData>, v: &ViewData) -> (r: bool)
    ensures
        r ==> forall|i: int|
            0 <= i < inputs@.len() && of_one_buffer(v.den(), (#[trigger] inputs@[i]).den().view)
                ==> asks_more(v.den().guards, inputs@[i].den().view.guards),
{
    for i in 0..inputs.len()
        invariant
            forall|k: int|
                0 <= k < i && of_one_buffer(v.den(), (#[trigger] inputs@[k]).den().view)
                    ==> asks_more(v.den().guards, inputs@[k].den().view.guards),
    {
        proof {
            reveal(PortData::den);
        }
        if is_of_one_buffer(v, &inputs[i].view) && !does_ask_more(v, &inputs[i].view) {
            return false;
        }
    }
    true
}

/// What holds of each mask and each input holds of the contract's.
proof fn lemma_masks(c: ContractData, masked: Seq<ViewData>)
    requires
        forall|m: int, i: int|
            0 <= m < masked.len() && 0 <= i < c.inputs@.len() && of_one_buffer(
                (#[trigger] masked[m]).den(),
                (#[trigger] c.inputs@[i]).den().view,
            ) ==> asks_more(masked[m].den().guards, c.inputs@[i].den().view.guards),
    ensures
        masks_ask_more(c.den().inputs, views_den(masked)),
{
    reveal(ContractData::den);
    let (inputs, all) = (c.den().inputs, views_den(masked));
    assert forall|m: int, i: int|
        #![trigger all[m], inputs[i]]
        0 <= m < all.len() && 0 <= i < inputs.len() && of_one_buffer(
            all[m],
            inputs[i].view,
        ) implies asks_more(all[m].guards, inputs[i].view.guards) by {
        assert(all[m] == masked[m].den());
        assert(inputs[i] == c.inputs@[i].den());
    }
}

/// Why one of the views `masked` is refused beside the inputs of `c`.
pub(crate) fn refuses(c: &ContractData, masked: &Vec<ViewData>) -> (r: Option<WhyNot>)
    ensures
        r is None ==> masks_ask_more(c.den().inputs, views_den(masked@)),
{
    for m in 0..masked.len()
        invariant
            forall|x: int, i: int|
                0 <= x < m && 0 <= i < c.inputs@.len() && of_one_buffer(
                    (#[trigger] masked@[x]).den(),
                    (#[trigger] c.inputs@[i]).den().view,
                ) ==> asks_more(masked@[x].den().guards, c.inputs@[i].den().view.guards),
    {
        if !asks_more_than_inputs(&c.inputs, &masked[m]) {
            return Some(
                "a mask covers cells that an input shows: `masked![..]` names those that count for nothing, under a condition that the input has not",
            );
        }
    }
    proof {
        lemma_masks(*c, masked@);
    }
    None
}

} // verus!
