//! **Whether the bits of a float are of no number** ([`Operation::IsNone`]): infinite or a NaN. The
//! text has it as the four lines of [`none_lines`], which look at the exponent alone, and the
//! printer writes them from here. That on every pattern they say what the format says is proved
//! here (`lines_tell`, `lemma_all_ones`, `lemma_numbers_told`).
use super::{refuse, Copies, ModuleBuilder};
use crate::ids::MeshShape;
use crate::ir::{BinaryOperation, Element, Instruction, Number, Operation, Order, Type, Val};
#[cfg(verus_keep_ghost)]
use crate::ir::Ty;
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, num::*, ops::*, values, HloMeaning, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::module::types_on_all;
use crate::why::EmitError;
#[cfg(verus_keep_ghost)]
use coral_math::field::{exp_field, field_val, non_finite, FieldLayout, Special};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Scalar;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::power2::{lemma2_to64, pow2};
use vstd::prelude::*;
use vstd::slice::slice_to_vec;

verus! {

/// The bits of infinity in integers of type `e`, which are those of a bf16 or of an f32: all ones
/// in the exponent, none behind.
pub(crate) open spec fn infinity_in(e: Element) -> int {
    if e is U16 {
        0x7F80
    } else {
        0x7F80_0000
    }
}

/// The format whose bits integers of type `e` are.
pub(crate) open spec fn layout_in(e: Element) -> FieldLayout {
    FieldLayout {
        exp_bits: 8,
        man_bits: if e is U16 {
            7
        } else {
            23
        },
        bias: 127,
        special: Special::Ieee,
    }
}

/// The pattern `p` has all ones in its exponent.
pub(crate) open spec fn all_ones(e: Element, p: int) -> bool {
    (p as u64 & infinity_in(e) as u64) == infinity_in(e) as u64
}

/// **That is so just where the pattern is no number.**
pub(crate) proof fn lemma_all_ones(e: Element, p: nat)
    requires
        e is U16 || e is U32,
        p < patterns(e),
    ensures
        all_ones(e, p as int) <==> non_finite(layout_in(e), p),
{
    lemma2_to64();
    let x = p as u64;
    if e is U16 {
        assert((x & 0x7F80u64) == 0x7F80u64 <==> (x / 0x80u64) % 0x100u64 == 0xFFu64)
            by (bit_vector);
    } else {
        assert((x & 0x7F80_0000u64) == 0x7F80_0000u64 <==> (x / 0x80_0000u64) % 0x100u64 == 0xFFu64)
            by (bit_vector);
    }
    assert(exp_field(layout_in(e), p) == (p / pow2(layout_in(e).man_bits)) % pow2(8));
}

/// `decode` reads the bits of format `f`, in integers of type `e`, as they are: what it takes for a
/// number is the number of these bits. **A named condition**: the plan's table of codecs says it of
/// `coral/bf16` and `coral/f32`.
pub(crate) open spec fn reads_bits(
    decode: spec_fn(Element, int) -> HloNum,
    f: Element,
    e: Element,
) -> bool {
    forall|p: nat|
        p < patterns(e) && #[trigger] decode(f, p as int) is Real ==> field_val(layout_in(e), p)
            == Scalar::Finite(decode(f, p as int)->Real_0)
}

/// **So the lines say no of every number's bits**, which is what the operation means.
pub(crate) proof fn lemma_numbers_told(
    decode: spec_fn(Element, int) -> HloNum,
    f: Element,
    e: Element,
    p: nat,
)
    requires
        e is U16 || e is U32,
        reads_bits(decode, f, e),
        p < patterns(e),
        decode(f, p as int) is Real,
    ensures
        !all_ones(e, p as int),
{
    lemma_all_ones(e, p);
}

/// The lines tell of each pattern whether it is of no number: `steps` with the patterns, of type
/// `of`, as their one input; `v` is the result.
#[verifier::opaque]
pub(crate) open spec fn lines_tell(steps: Seq<Instruction>, v: Val, of: Ty) -> bool {
    forall|w: RunStart, c: int, i: HloIndex|
        w.inputs.len() == 1 && (#[trigger] (w.inputs[0])(c, i)) is Int && 0 <= (w.inputs[0])(
            c,
            i,
        )->Int_0 < patterns(of.element) ==> (values(
            w,
            seq![of],
            Seq::empty(),
            steps,
        )[v.0 as int].at)(c, i) == truth(all_ones(of.element, (w.inputs[0])(c, i)->Int_0))
}

/// The four calls of [`none_lines`], of the bits `x`.
spec fn lines_of(x: HloMeaning, of: Ty, infinite: i64) -> HloMeaning {
    let ones = means::constant(Number::Int(infinite), of);
    means::compare(
        Order::Eq,
        means::binary(BinaryOperation::And, x, ones, of),
        ones,
        Ty { element: Element::Bool, shape: of.shape },
    )
}

/// What they give for one pattern.
proof fn lemma_lines_at(
    x: HloMeaning,
    of: Ty,
    infinite: i64,
    w: RunStart,
    at: (int, HloIndex),
    n: int,
)
    requires
        of.element is U16 || of.element is U32,
        infinite == infinity_in(of.element),
        (x(w).at)(at.0, at.1) == HloNum::Int(n),
        0 <= n < patterns(of.element),
    ensures
        (lines_of(x, of, infinite)(w).at)(at.0, at.1) == truth(all_ones(of.element, n)),
{
    let (p, q) = (n as u64, infinity_in(of.element) as u64);
    assert(p & q <= p) by (bit_vector);
    reveal(number);
    reveal(two);
    reveal(two_integers);
    reveal(compared);
}

/// Those lines.
///
/// # Errors
/// Integers that are no bits of a bf16 or an f32.
pub(crate) fn none_lines(of: &Type) -> (r: Result<(Vec<Instruction>, Val), EmitError>)
    ensures
        r matches Ok((steps, v)) ==> {
            &&& of.element is U16 || of.element is U32
            &&& lines_tell(steps@, v, of.spec())
        },
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let infinite: i64 = match of.element {
        Element::U16 => 0x7F80,
        Element::U32 => 0x7F80_0000,
        _ => return refuse("no number", "the bits of neither a bf16 nor an f32"),
    };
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
        assert(was.types_kept().len() == 1 && was.has(x));
    }
    let shape = slice_to_vec(b.shape(x));
    let ones = b.constant(Number::Int(infinite), of.element, &shape)?;
    let exponent = b.binary(BinaryOperation::And, x, ones)?;
    let ones = b.constant(Number::Int(infinite), of.element, &shape)?;
    let v = b.compare(Order::Eq, exponent, ones)?;
    if !b.calls.is_empty() {
        return refuse("no number", "a call of a kernel");
    }
    proof {
        reveal(lines_tell);
        let e = of.element;
        assert(b.m(v) == lines_of(was.m(x), of.spec(), infinite));
        assert forall|w: RunStart, c: int, i: HloIndex|
            w.inputs.len() == 1 && (#[trigger] (w.inputs[0])(c, i)) is Int && 0 <= (w.inputs[0])(
                c,
                i,
            )->Int_0 < patterns(e) implies (values(
            w,
            seq![of.spec()],
            Seq::empty(),
            b.steps@,
        )[v.0 as int].at)(c, i) == truth(all_ones(e, (w.inputs[0])(c, i)->Int_0)) by {
            let n = (w.inputs[0])(c, i)->Int_0;
            assert((was.m(x)(w).at)(c, i) == HloNum::Int(n));
            lemma_lines_at(was.m(x), of.spec(), infinite, w, (c, i), n);
            assert(b.input_types() =~= seq![of.spec()] && b.calls@ =~= Seq::empty());
        }
    }
    Ok((b.steps, v))
}

impl ModuleBuilder {
    /// Whether each of `x`, the bits of floats, is of no number. **Of the bits of a real number it
    /// is false; of anything else nothing is said.**
    pub fn is_none(&mut self, x: Val) -> (r: Result<Val, EmitError>)
        ensures
            old(self).wf() ==> final(self).grows(*old(self)),
            old(self).wf() && r is Ok ==> old(self).has(x),
            old(self).wf() ==> (r matches Ok(v) ==> {
                let to = Ty { element: Element::Bool, shape: old(self).type_of(x).shape };
                final(self).has_as(v, to, means::is_none(old(self).m(x), to))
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
            return refuse("no number", "a whole kept array");
        }
        let Type { element, shape } = super::copied(self.ty(x));
        // The printer asks for these lines again, and they are there then too.
        none_lines(&Type { element, shape: slice_to_vec(&shape) })?;
        let r = self.push(Operation::IsNone, vec![x], Element::Bool, shape);
        proof {
            if r is Ok && old(self).wf() {
                let to = Ty { element: Element::Bool, shape: old(self).type_of(x).shape };
                assert(self.m(r->Ok_0) =~= means::is_none(old(self).m(x), to));
            }
        }
        r
    }
}

} // verus!
