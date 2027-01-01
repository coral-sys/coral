//! **A clamp of integers** ([`Operation::Clamp`]): the text has it as the lines of [`clamp_lines`],
//! the larger bound, the smaller of the two, the smaller bound, the larger of the two. The printer
//! writes them from here, so there is no second list of them. That they move any integer between
//! the bounds is proved in this file ([`presses`]).
use super::{refuse, ModuleBuilder, Copies};
use crate::ir::{BinaryOperation, Element, Number, Operation, Instruction, Type, Val};
#[cfg(verus_keep_ghost)]
use crate::ir::Ty;
use crate::layout::MeshShape;
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, num::*, ops::*, values, HloMeaning, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::module::types_on_all;
use crate::why::EmitError;
use vstd::prelude::*;
use vstd::slice::slice_to_vec;

verus! {

/// Whether a clamp of integers of type `e` may have these bounds.
fn bounds_fit(e: Element, least: i64, most: i64) -> (r: bool)
    ensures
        r ==> are_bounds(e, (least as int, most as int)),
{
    let (low, high) = match e {
        Element::I32 => (i32::MIN as i64, i32::MAX as i64),
        Element::U32 => (0, u32::MAX as i64),
        Element::I64 => (i64::MIN, i64::MAX),
        _ => return false,
    };
    low <= least && least <= most && most <= high
}

/// **What the lines of a clamp do**: every integer of the type goes to the nearest one between the
/// bounds. They are steps of a module whose one input is the integers, of type `of`; `v` is the
/// result.
#[verifier::opaque]
pub(crate) open spec fn presses(
    steps: Seq<Instruction>,
    v: Val,
    of: Ty,
    bounds: (int, int),
) -> bool {
    forall|w: RunStart, c: int, i: HloIndex|
        w.inputs.len() == 1 && (#[trigger] (w.inputs[0])(c, i)) is Int ==> (values(
            w,
            seq![of],
            Seq::empty(),
            steps,
        )[v.0 as int].at)(c, i) == HloNum::Int(between((w.inputs[0])(c, i)->Int_0, bounds))
}

/// Those lines.
///
/// # Errors
/// Bounds that no clamp of this type has.
pub(crate) fn clamp_lines(of: &Type, least: i64, most: i64) -> (r: Result<
    (Vec<Instruction>, Val),
    EmitError,
>)
    ensures
        r matches Ok((steps, v)) ==> presses(steps@, v, of.spec(), (least as int, most as int)),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    if !bounds_fit(of.element, least, most) {
        return refuse("clamp", "bounds that are no two integers of the type, in order");
    }
    // It is never run, so it is for no chip.

    let mesh = MeshShape { chips: 0 };
    let types = vec![super::copied(of)];
    proof {
        reveal(types_on_all);
    }
    let mut b = ModuleBuilder::begun(mesh, vec![], types, vec![false], vec![Copies::unknown()]);
    let x = Val(0);
    let ghost was = b;
    proof {
        reveal(ModuleBuilder::is_empty);
        assert(was.input_types() =~= seq![of.spec()]);
        assert(was.has(x));
    }
    let shape = slice_to_vec(b.shape(x));
    let high = b.constant(Number::Int(most), of.element, &shape)?;
    let below = b.binary(BinaryOperation::Minimum, x, high)?;
    let low = b.constant(Number::Int(least), of.element, &shape)?;
    let v = b.binary(BinaryOperation::Maximum, below, low)?;
    if !b.calls.is_empty() {
        return refuse("clamp", "a call of a kernel");
    }
    proof {
        reveal(presses);
        let bounds = (least as int, most as int);
        assert forall|w: RunStart, c: int, i: HloIndex|
            w.inputs.len() == 1 && (#[trigger] (w.inputs[0])(c, i)) is Int implies (values(
            w,
            seq![of.spec()],
            Seq::empty(),
            b.steps@,
        )[v.0 as int].at)(c, i) == HloNum::Int(between((w.inputs[0])(c, i)->Int_0, bounds)) by {
            let n = (w.inputs[0])(c, i)->Int_0;
            assert((was.m(x)(w).at)(c, i) == HloNum::Int(n));
            assert((b.m(v)(w).at)(c, i) == HloNum::Int(between(n, bounds))) by {
                reveal(number);
                reveal(two);
                reveal(two_integers);
            }
            assert(b.input_types() =~= seq![of.spec()] && b.calls@ =~= Seq::empty());
        }
    }
    Ok((b.steps, v))
}

/// Every place of `v` is an integer from `least` to `most`, on every chip, in both readings and
/// whatever the program was given.
#[verifier::opaque]
pub open spec fn all_between(v: HloMeaning, least: int, most: int) -> bool {
    forall|w: RunStart, c: int, i: HloIndex|
        (#[trigger] (v(w).at)(c, i)) matches HloNum::Int(n) && least <= n <= most
}

/// The same integers in i64 lie between the same bounds.
pub(crate) proof fn lemma_convert_between(x: HloMeaning, least: int, most: int, to: Ty)
    requires
        all_between(x, least, most),
        to.element is I64,
        i64::MIN <= least && most <= i64::MAX,
    ensures
        all_between(means::convert(x, to), least, most),
{
    reveal(all_between);
    reveal(converted);
    assert forall|w: RunStart, c: int, i: HloIndex|
        (#[trigger] (means::convert(x, to)(w).at)(c, i)) matches HloNum::Int(n) && least <= n
            <= most by {
        assert((x(w).at)(c, i) is Int);
    }
}

/// And in another shape.
pub(crate) proof fn lemma_reshape_between(x: HloMeaning, least: int, most: int, to: Ty)
    requires
        all_between(x, least, most),
        to.element is I64,
    ensures
        all_between(means::reshape(x, to), least, most),
{
    reveal(all_between);
    assert forall|w: RunStart, c: int, i: HloIndex|
        (#[trigger] (means::reshape(x, to)(w).at)(c, i)) matches HloNum::Int(n) && least <= n
            <= most by {
        assert((x(w).at)(c, unflat(x(w).ty.shape, flat(to.shape, i))) is Int);
    }
}

impl ModuleBuilder {
    /// The integers `x`, each moved into `least..=most`. **They lie between these whatever `x`
    /// is**, also where nothing is known of it (`all_between`).
    pub fn clamp(&mut self, x: Val, least: i64, most: i64) -> (r: Result<Val, EmitError>)
        ensures
            old(self).wf() ==> final(self).grows(*old(self)),
            old(self).wf() && r is Ok ==> old(self).has(x),
            old(self).wf() ==> (r matches Ok(v) ==> {
                let (to, bounds) = (old(self).type_of(x), (least as int, most as int));
                &&& are_bounds(to.element, bounds)
                &&& final(self).has_as(v, to, means::clamp(v.0 as int, bounds, old(self).m(x), to))
                &&& all_between(final(self).m(v), least as int, most as int)
            }),
    {
        proof {
            reveal(crate::meaning::result);
            reveal(ModuleBuilder::keeps);
        }
        if !self.knows(x) {
            return refuse("value", "the module has no such value");
        }
        if self.is_kept(x) {
            return refuse("clamp", "a whole kept array");
        }
        let Type { element, shape } = super::copied(self.ty(x));
        if !bounds_fit(element, least, most) {
            return refuse("clamp", "bounds that are no two integers of the type, in order");
        }
        // The printer asks for these lines again, and they are there then too.

        clamp_lines(&Type { element, shape: slice_to_vec(&shape) }, least, most)?;
        let ghost to = Ty { element, shape: shape@ };
        let r = self.push(Operation::Clamp { least, most }, vec![x], element, shape);
        proof {
            if r is Ok && old(self).wf() {
                let (v, bounds) = (r->Ok_0, (least as int, most as int));
                assert(self.m(v) =~= means::clamp(v.0 as int, bounds, old(self).m(x), to));
                old(self).lemma_typed_as(x);
                assert(all_between(self.m(v), least as int, most as int)) by {
                    reveal(crate::proofs::rows::typed_as);
                    reveal(all_between);
                    reveal(pressed);
                }
            }
        }
        r
    }
}

} // verus!
