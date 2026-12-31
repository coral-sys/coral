//! One output of a unit, as the unit's proof reads it. Every output passes in one form
//! (`one_output`: `out_exact`), and what the proof has of it at the unit's entry is `out_covered`:
//! member counts, lengths, a point for every element of an item that stores it, no two elements in
//! one place, and offsets that evaluate; and `out_quiet`: no event of the unit writes a word the
//! output loads.
use crate::counts::*;
use crate::one_output::*;
use crate::unit::*;
use crate::unit_port::*;
use crate::unit_sound::*;
use coral_plan_ir::data::*;
use coral_plan_ir::facts::*;
use coral_plan_analysis::ranges::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- Statements
/// Output `o` stores a body value, or copies a port that has no pin.
// verus-lint: allow(no-new-open-spec): one match on the source
pub open spec fn source_free(k: KernelContract, o: int) -> bool {
    k.outputs[o].source matches Operand::Input(p) ==> k.inputs[p as int].pin.get() is None
}

/// Output `o`, whose values have `len` elements, passes: it stores each element that it is asked
/// for once.
// verus-lint: allow(no-new-open-spec): the conjunction of two rules, one of them opaque
pub open spec fn out_fits(f: FrameData, k: ContractData, b: BindingData, o: int, len: u64) -> bool {
    source_free(k.den(), o) && out_exact(f, k, b, o, len)
}

/// Live term `l` of output `o` reads the item alone, and its pinned coordinate if it has one, is
/// the view's guard of its number, and evaluates for every item.
#[verifier::opaque]
pub open spec fn live_ok(h: Here, o: int, l: int) -> bool {
    let x = h.k.outputs[o];
    &&& (match x.pin.get() {
        None => affine_dims_below(x.live[l], 1),
        Some(_) => affine_pinned(x.live[l], 1),
    })
    &&& l < x.view.guards.len() && x.view.guards[l] == x.live[l]
    &&& forall|i: int|
        0 <= i < h.n() ==> (#[trigger] live_eval(h.m, h.args, x, x.live[l], i)) is Some
}

/// Every point of output `o` names an item and one of its members, and every element that an item
/// stores has a point.
#[verifier::opaque]
pub open spec fn out_points(h: Here, o: int) -> bool {
    let v = h.k.outputs[o].view;
    &&& forall|i: int, j: int, e: int|
        0 <= i < h.n() && live_at(h.m, h.args, h.k.outputs[o], i) && 0 <= j < member_count(
            h.m,
            h.args,
            h.out(o),
            i,
        ) && 0 <= e < member_len(h.args, v, i, j) ==> #[trigger] has_point(h.m, h.args, v, i, j, e)
    &&& forall|pt: Point| #[trigger]
        point_ok(h.m, h.args, v, pt) ==> pt.len() >= 2 && 0 <= pt[0] < h.n() && 0 <= pt[1]
            < member_count(h.m, h.args, h.out(o), pt[0])
}

/// What the unit's proof needs of output `o` at entry.
#[verifier::opaque]
pub open spec fn out_covered(h: Here, o: int, len: u64) -> bool {
    let x = h.k.outputs[o];
    &&& port_lens_ok(h.k, h.args, h.m, h.out(o), len) && out_points(h, o)
    &&& h.b.outputs[o].pin == x.pin && source_free(h.k, o)
    &&& x.pin.get() matches Some(c) ==> pin_bound(h.k, x.view, x.live.len(), c, h.args, h.m)
    &&& forall|l: int| 0 <= l < x.live.len() ==> #[trigger] live_ok(h, o, l)
    &&& view_injective(h.m, h.args, x.view) && view_defined(h.m, h.args, x.view)
}

/// The writes `z` miss every word that output `o`'s view, name and live terms load.
#[verifier::opaque]
pub open spec fn out_quiet(h: Here, o: int, z: ISet<Addr>) -> bool {
    let x = h.k.outputs[o];
    &&& view_words(h.args, x.view, h.b.outputs[o]).disjoint(z)
    &&& forall|i: int, l: int|
        0 <= i < h.n() && 0 <= l < x.live.len() ==> (#[trigger] pin_reads(
            h.args,
            x.pin,
            i,
            x.live[l],
        )).disjoint(z)
}

/// `out_points`, from its two parts.
pub(crate) proof fn lemma_points_of(h: Here, o: int)
    requires
        forall|i: int, j: int, e: int|
            0 <= i < h.n() && live_at(h.m, h.args, h.k.outputs[o], i) && 0 <= j < member_count(
                h.m,
                h.args,
                h.out(o),
                i,
            ) && 0 <= e < member_len(h.args, h.k.outputs[o].view, i, j) ==> #[trigger] has_point(
                h.m,
                h.args,
                h.k.outputs[o].view,
                i,
                j,
                e,
            ),
        forall|pt: Point| #[trigger]
            point_ok(h.m, h.args, h.k.outputs[o].view, pt) ==> pt.len() >= 2 && 0 <= pt[0] < h.n()
                && 0 <= pt[1] < member_count(h.m, h.args, h.out(o), pt[0]),
    ensures
        out_points(h, o),
{
    reveal(out_points);
}

/// `out_points` at one point.
pub proof fn lemma_out_point(h: Here, o: int, pt: Point)
    requires
        out_points(h, o),
        point_ok(h.m, h.args, h.k.outputs[o].view, pt),
    ensures
        pt.len() >= 2 && 0 <= pt[0] < h.n() && 0 <= pt[1] < member_count(
            h.m,
            h.args,
            h.out(o),
            pt[0],
        ),
{
    reveal(out_points);
}

/// `out_points` at one element.
pub proof fn lemma_out_element(h: Here, o: int, i: int, j: int, e: int)
    requires
        out_points(h, o),
        0 <= i < h.n() && live_at(h.m, h.args, h.k.outputs[o], i),
        0 <= j < member_count(h.m, h.args, h.out(o), i),
        0 <= e < member_len(h.args, h.k.outputs[o].view, i, j),
    ensures
        has_point(h.m, h.args, h.k.outputs[o].view, i, j, e),
{
    reveal(out_points);
}

// ---------------------------------------------------------------- What the proof has of an output
// that passes
/// The output of the plan data, in the core's terms.
pub(crate) proof fn lemma_out_data(k: ContractData, b: BindingData, o: int)
    requires
        0 <= o < k.outputs@.len() && o < b.outputs@.len(),
    ensures
        k.den().outputs[o] == k.outputs@[o].den(),
        k.den().outputs[o].view == k.outputs@[o].view.den(),
        k.den().items == k.items.den(),
        b.den().outputs[o] == b.outputs@[o].den(),
{
    reveal(ContractData::den);
}

/// **An output that passes is covered** at the unit's entry.
pub proof fn lemma_out_covered(h: Here, x: UnitIn, o: int, len: u64)
    requires
        x.at(h),
        0 <= o < x.k.outputs@.len() && o < x.b.outputs@.len(),
        out_fits(x.a.f, x.k, x.b, o, len),
    ensures
        out_covered(h, o, len),
{
    lemma_exact_covered(h, x, o, len);
}

/// **No event of the unit writes a word an output that passes loads**: event `at.2`, for output
/// `at.0` of length `at.1`.
pub proof fn lemma_out_quiet(h: Here, x: UnitIn, at: (int, u64, int), m: Mem)
    requires
        x.at(h),
        0 <= at.0 < x.k.outputs@.len() && at.0 < x.b.outputs@.len(),
        out_fits(x.a.f, x.k, x.b, at.0, at.1),
        x.runs(at.2, m),
    ensures
        out_quiet(h, at.0, x.writes(at.2, m)),
{
    lemma_exact_quiet(h, x, at.0, at.1, at.2, m);
}

} // verus!
