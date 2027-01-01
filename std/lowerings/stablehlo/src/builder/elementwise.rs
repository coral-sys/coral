//! **The operations that work on each number by itself**: constants and running numbers, another
//! format, the same bits read as another type, one, two or three values number by number, and the
//! barrier, which gives a value on as it is.
use super::{Made, ModuleBuilder, refuse};
use super::fits::{copied, holds, same_element, same_shape, same_type, width};
use crate::ir::{
    BinaryOperation, Element, Number, Operation, Order, Type, UnaryOperation, Val, is_float,
};
#[cfg(verus_keep_ghost)]
use crate::ir::Ty;
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, result};
use crate::text::numbers::has_text;
use crate::why::EmitError;
use vstd::slice::slice_to_vec;
use vstd::prelude::*;

verus! {

impl ModuleBuilder {
    /// `number` at every place of `shape`.
    pub fn constant(&mut self, number: Number, element: Element, shape: &[u64]) -> (r: Made)
        ensures
            old(self).wf() ==> final(self).grows(*old(self)),
            old(self).wf() ==> (r matches Ok(v) ==> final(self).has_as(
                v,
                (Ty { element, shape: shape@ }),
                means::constant(number, (Ty { element, shape: shape@ })),
            )),
    {
        proof {
            reveal(result);
            reveal(ModuleBuilder::keeps);
        }
        let fits = match number {
            Number::Int(i) => holds(element, i, 1),
            Number::Ratio(over, under) => is_float(element) && under != 0 && holds(
                element,
                over,
                under,
            ),
            Number::TwiceRootOfTwoOverPi | Number::MinusInfinity => {
                matches!(element, Element::Bf16 | Element::F32)
            },
        };
        if !fits {
            return refuse("constant", "the element type has no such number");
        }
        if !has_text(number, element) {
            return Err(EmitError::NoText { number, element });
        }
        let r = self.push(Operation::Constant(number), vec![], element, slice_to_vec(shape));
        proof {
            if r is Ok && old(self).wf() {
                let v = r->Ok_0;
                assert(self.m(v) =~= means::constant(number, (Ty { element, shape: shape@ })));
            }
        }
        r
    }

    /// Each element's index along `dim`.
    pub fn iota(&mut self, element: Element, shape: &[u64], dim: usize) -> (r: Made)
        ensures
            old(self).wf() ==> final(self).grows(*old(self)),
            old(self).wf() ==> (r matches Ok(v) ==> final(self).has_as(
                v,
                (Ty { element, shape: shape@ }),
                means::iota(dim as int, (Ty { element, shape: shape@ })),
            )),
            old(self).wf() ==> (r is Ok ==> dim < shape@.len()),
    {
        proof {
            reveal(result);
            reveal(ModuleBuilder::keeps);
        }
        if dim >= shape.len() || same_element(element, Element::Bool) {
            return refuse("iota", "no such dimension, or truth values");
        }
        let r = self.push(Operation::Iota { dim }, vec![], element, slice_to_vec(shape));
        proof {
            if r is Ok && old(self).wf() {
                let v = r->Ok_0;
                assert(self.m(v) =~= means::iota(dim as int, (Ty { element, shape: shape@ })));
            }
        }
        r
    }

    /// The same numbers as `element`; `x` itself where it has them already.
    pub fn convert(&mut self, x: Val, element: Element) -> (r: Made)
        ensures
            old(self).wf() ==> final(self).grows(*old(self)),
            old(self).wf() && r is Ok ==> old(self).has(x),
            old(self).wf() ==> (r matches Ok(v) ==> if old(self).type_of(x).element == element {
                v == x
            } else {
                final(self).has_as(
                    v,
                    (Ty { element, shape: old(self).type_of(x).shape }),
                    means::convert(
                        old(self).m(x),
                        (Ty { element, shape: old(self).type_of(x).shape }),
                    ),
                )
            }),
    {
        proof {
            reveal(result);
            reveal(ModuleBuilder::keeps);
        }
        if !self.knows(x) {
            return refuse("value", "the module has no such value");
        }
        if same_element(self.element(x), element) {
            return Ok(x);
        }
        let shape = slice_to_vec(self.shape(x));
        let r = self.push(Operation::Convert, vec![x], element, shape);
        proof {
            if r is Ok && old(self).wf() {
                let v = r->Ok_0;
                assert(self.m(v) =~= means::convert(
                    old(self).m(x),
                    (Ty { element, shape: old(self).type_of(x).shape }),
                ));
            }
        }
        r
    }

    /// The same bits as `element`, a type of the same size. Not of a whole kept array, one that was
    /// given for good or that [`ModuleBuilder::never_cast`] names: the compiler would hold a second
    /// one.
    pub fn bits_as(&mut self, x: Val, element: Element) -> (r: Made)
        ensures
            old(self).wf() ==> final(self).grows(*old(self)),
            old(self).wf() && r is Ok ==> old(self).has(x),
            old(self).wf() ==> (r matches Ok(v) ==> final(self).has_as(
                v,
                (Ty { element, shape: old(self).type_of(x).shape }),
                means::bits_as(old(self).m(x), (Ty { element, shape: old(self).type_of(x).shape })),
            )),
    {
        proof {
            reveal(result);
            reveal(ModuleBuilder::keeps);
        }
        if !self.knows(x) {
            return refuse("value", "the module has no such value");
        }
        if width(self.element(x)) != width(element) {
            return refuse("bitcast_convert", "another size");
        }
        let from = self.element(x);
        if !same_element(from, element) && (same_element(from, Element::Bool) || same_element(
            element,
            Element::Bool,
        )) {
            return refuse("bitcast_convert", "a truth value is no byte");
        }
        if self.is_kept(x) {
            return refuse(
                "bitcast_convert",
                "a whole kept array, which makes a second one: cast the rows that are stored, or those that were taken",
            );
        }
        let shape = slice_to_vec(self.shape(x));
        let r = self.push(Operation::BitcastConvert, vec![x], element, shape);
        proof {
            if r is Ok && old(self).wf() {
                let v = r->Ok_0;
                assert(self.m(v) =~= means::bits_as(
                    old(self).m(x),
                    (Ty { element, shape: old(self).type_of(x).shape }),
                ));
            }
        }
        r
    }

    /// `op` of each element.
    pub fn unary(&mut self, op: UnaryOperation, x: Val) -> (r: Made)
        ensures
            old(self).wf() ==> final(self).grows(*old(self)),
            old(self).wf() && r is Ok ==> old(self).has(x),
            old(self).wf() ==> (r matches Ok(v) ==> final(self).has_as(
                v,
                old(self).type_of(x),
                means::unary(op, old(self).m(x), old(self).type_of(x)),
            )),
    {
        proof {
            reveal(result);
            reveal(ModuleBuilder::keeps);
        }
        if !self.knows(x) {
            return refuse("value", "the module has no such value");
        }
        let Type { element, shape } = copied(self.ty(x));
        let fits = match op {
            UnaryOperation::Not => !is_float(element),
            UnaryOperation::Negate => !same_element(element, Element::Bool),
            _ => is_float(element),
        };
        if !fits {
            return refuse("unary", "the element type has no such operation");
        }
        let r = self.push(Operation::Unary(op), vec![x], element, shape);
        proof {
            if r is Ok && old(self).wf() {
                let v = r->Ok_0;
                assert(self.m(v) =~= means::unary(op, old(self).m(x), old(self).type_of(x)));
            }
        }
        r
    }

    /// `op` of the elements at the same place of two values of one type.
    pub fn binary(&mut self, op: BinaryOperation, a: Val, b: Val) -> (r: Made)
        ensures
            old(self).wf() ==> final(self).grows(*old(self)),
            old(self).wf() && r is Ok ==> old(self).has(a) && old(self).has(b),
            old(self).wf() ==> (r matches Ok(v) ==> final(self).has_as(
                v,
                old(self).type_of(a),
                means::binary(op, old(self).m(a), old(self).m(b), old(self).type_of(a)),
            )),
            old(self).wf() ==> (r is Ok ==> old(self).type_of(b) == old(self).type_of(a)),
    {
        proof {
            reveal(result);
            reveal(ModuleBuilder::keeps);
        }
        if !self.knows(a) || !self.knows(b) {
            return refuse("value", "the module has no such value");
        }
        let Type { element, shape } = copied(self.ty(a));
        if !same_type(self.ty(b), self.ty(a)) {
            return refuse("binary", "the operands are of two types");
        }
        let of_bits =
            matches!(
            op,
            BinaryOperation::And | BinaryOperation::Or | BinaryOperation::Xor | BinaryOperation::ShiftRightLogical
        );
        if of_bits && is_float(element) {
            return refuse("binary", "an operation on bits of a float");
        }
        let of_truth =
            matches!(
            op,
            BinaryOperation::And | BinaryOperation::Or | BinaryOperation::Xor | BinaryOperation::Maximum | BinaryOperation::Minimum
        );
        if same_element(element, Element::Bool) && !of_truth {
            return refuse("binary", "arithmetic on truth values");
        }
        let r = self.push(Operation::Binary(op), vec![a, b], element, shape);
        proof {
            if r is Ok && old(self).wf() {
                let v = r->Ok_0;
                assert(self.m(v) =~= means::binary(
                    op,
                    old(self).m(a),
                    old(self).m(b),
                    old(self).type_of(a),
                ));
            }
        }
        r
    }

    /// Whether `a` stands so to `b`, at each place.
    pub fn compare(&mut self, order: Order, a: Val, b: Val) -> (r: Made)
        ensures
            old(self).wf() ==> final(self).grows(*old(self)),
            old(self).wf() && r is Ok ==> old(self).has(a) && old(self).has(b),
            old(self).wf() ==> (r matches Ok(v) ==> final(self).has_as(
                v,
                (Ty { element: Element::Bool, shape: old(self).type_of(a).shape }),
                means::compare(
                    order,
                    old(self).m(a),
                    old(self).m(b),
                    (Ty { element: Element::Bool, shape: old(self).type_of(a).shape }),
                ),
            )),
            old(self).wf() ==> (r is Ok ==> old(self).type_of(b) == old(self).type_of(a)),
    {
        proof {
            reveal(result);
            reveal(ModuleBuilder::keeps);
        }
        if !self.knows(a) || !self.knows(b) {
            return refuse("value", "the module has no such value");
        }
        if !same_type(self.ty(b), self.ty(a)) {
            return refuse("compare", "the operands are of two types");
        }
        let shape = slice_to_vec(self.shape(a));
        let r = self.push(Operation::Compare(order), vec![a, b], Element::Bool, shape);
        proof {
            if r is Ok && old(self).wf() {
                let v = r->Ok_0;
                assert(self.m(v) =~= means::compare(
                    order,
                    old(self).m(a),
                    old(self).m(b),
                    (Ty { element: Element::Bool, shape: old(self).type_of(a).shape }),
                ));
            }
        }
        r
    }

    /// `yes` where `on` is true, else `no`.
    pub fn select(&mut self, on: Val, yes: Val, no: Val) -> (r: Made)
        ensures
            old(self).wf() ==> final(self).grows(*old(self)),
            old(self).wf() && r is Ok ==> old(self).has(on) && old(self).has(yes) && old(self).has(
                no,
            ),
            old(self).wf() ==> (r matches Ok(v) ==> final(self).has_as(
                v,
                old(self).type_of(yes),
                means::select(
                    old(self).m(on),
                    old(self).m(yes),
                    old(self).m(no),
                    old(self).type_of(yes),
                ),
            )),
            old(self).wf() ==> (r is Ok ==> old(self).type_of(no) == old(self).type_of(yes)),
            old(self).wf() ==> (r is Ok ==> old(self).type_of(on) == (Ty {
                element: Element::Bool,
                shape: old(self).type_of(yes).shape,
            })),
    {
        proof {
            reveal(result);
            reveal(ModuleBuilder::keeps);
        }
        if !self.knows(on) || !self.knows(yes) || !self.knows(no) {
            return refuse("value", "the module has no such value");
        }
        let Type { element, shape } = copied(self.ty(yes));
        if !same_type(self.ty(no), self.ty(yes)) || !same_shape(self.shape(on), &shape)
            || !same_element(self.element(on), Element::Bool) {
            return refuse("select", "the operands do not fit");
        }
        let r = self.push(Operation::Select, vec![on, yes, no], element, shape);
        proof {
            if r is Ok && old(self).wf() {
                let v = r->Ok_0;
                assert(self.m(v) =~= means::select(
                    old(self).m(on),
                    old(self).m(yes),
                    old(self).m(no),
                    old(self).type_of(yes),
                ));
            }
        }
        r
    }

    /// `x`, made whole: the compiler moves nothing across it. A kept array is refused, since it
    /// would be copied.
    pub fn barrier(&mut self, x: Val) -> (r: Made)
        ensures
            old(self).wf() ==> final(self).grows(*old(self)),
            old(self).wf() && r is Ok ==> old(self).has(x),
            old(self).wf() ==> (r matches Ok(v) ==> {
                let to = old(self).type_of(x);
                final(self).has_as(v, to, means::barrier(old(self).m(x), to))
            }),
    {
        proof {
            reveal(result);
            reveal(ModuleBuilder::keeps);
        }
        if !self.knows(x) {
            return refuse("value", "the module has no such value");
        }
        if self.is_kept(x) {
            return refuse("barrier", "a kept array");
        }
        let Type { element, shape } = copied(self.ty(x));
        let r = self.push(Operation::Barrier, vec![x], element, shape);
        proof {
            if r is Ok && old(self).wf() {
                let v = r->Ok_0;
                assert(self.m(v) =~= means::barrier(old(self).m(x), old(self).type_of(x)));
            }
        }
        r
    }
}

} // verus!
