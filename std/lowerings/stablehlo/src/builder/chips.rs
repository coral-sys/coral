//! **The operations over the chips**: the sum of a value over the parts of a cut, the whole of a
//! value that lies cut, one cut another way, and which part a chip has. What each adds is a
//! function of what several chips have. The first chip's integers for all are not here: they are a
//! matter of which chips have the same ([`ModuleBuilder::given_by_the_first_chip`]).
use super::fits::{copied, same_element};
use super::{refuse, Made, ModuleBuilder};
use crate::ir::{BinaryOperation, Element, Number, Operation, Type, Val};
#[cfg(verus_keep_ghost)]
use crate::ir::Ty;
use crate::layout::Cut;
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, result, HloMeaning};
use vstd::prelude::*;

verus! {

/// One i32.
// verus-lint: allow(no-new-open-spec): what every call of the builder promises, which each operator's proof unfolds
pub open spec fn one_i32() -> Ty {
    Ty { element: Element::I32, shape: Seq::empty() }
}

/// The chip's own number, divided by how many copies of a part there are.
// verus-lint: allow(no-new-open-spec): what every call of the builder promises, which each operator's proof unfolds
pub open spec fn part_of(copies: i64) -> HloMeaning {
    let own = means::chip_index(Ty { element: Element::U32, shape: Seq::empty() });
    means::binary(
        BinaryOperation::Divide,
        means::convert(own, one_i32()),
        means::constant(Number::Int(copies), one_i32()),
        one_i32(),
    )
}

impl ModuleBuilder {
    /// The parts of a cut fill the mesh.
    fn fills(&self, parts: u64) -> (r: bool)
        ensures
            r == (parts > 0 && self.on() % parts == 0),
    {
        parts > 0 && self.mesh.chips.is_multiple_of(parts)
    }

    /// The sum of `x` over the `parts` of a cut, on each chip.
    pub fn all_reduce(&mut self, x: Val, parts: u64) -> (r: Made)
        ensures
            old(self).wf() ==> final(self).grows(*old(self)),
            old(self).wf() && r is Ok ==> old(self).has(x),
            old(self).wf() ==> (r matches Ok(v) ==> {
                let to = old(self).type_of(x);
                &&& parts > 0 && old(self).on() % parts == 0
                &&& if parts == 1 {
                    v == x
                } else {
                    final(self).has_as(v, to, means::all_reduce(parts as int, old(self).m(x), to))
                }
            }),
    {
        proof {
            reveal(result);
            reveal(ModuleBuilder::keeps);
        }
        if !self.knows(x) {
            return refuse("value", "the module has no such value");
        }
        let Type { element, shape } = copied(self.ty(x));
        if !self.fills(parts) || same_element(element, Element::Bool) {
            return refuse("all_reduce", "the parts do not fill the mesh, or truth values");
        }
        if parts == 1 {
            return Ok(x);
        }
        let ghost to = Ty { element, shape: shape@ };
        let r = self.push(Operation::AllReduce { parts }, vec![x], element, shape);
        proof {
            if r is Ok && old(self).wf() {
                let v = r->Ok_0;
                assert(self.m(v) =~= means::all_reduce(parts as int, old(self).m(x), to));
            }
        }
        r
    }

    /// The whole of a value that is cut so, on each chip.
    pub fn all_gather(&mut self, x: Val, cut: Cut) -> (r: Made)
        ensures
            old(self).wf() ==> final(self).grows(*old(self)),
            old(self).wf() && r is Ok ==> old(self).has(x),
            old(self).wf() ==> (r matches Ok(v) ==> {
                let tx = old(self).type_of(x);
                let axis = cut.axis as int;
                let to = Ty {
                    element: tx.element,
                    shape: tx.shape.update(axis, (tx.shape[axis] * cut.parts) as u64),
                };
                &&& axis < tx.shape.len() && cut.parts > 0 && old(self).on() % cut.parts == 0
                &&& if cut.parts == 1 {
                    v == x
                } else {
                    &&& tx.shape[axis] * cut.parts <= u64::MAX
                    &&& final(self).has_as(v, to, means::all_gather(cut, old(self).m(x), to))
                }
            }),
    {
        proof {
            reveal(result);
            reveal(ModuleBuilder::keeps);
        }
        if !self.knows(x) {
            return refuse("value", "the module has no such value");
        }
        let Type { element, mut shape } = copied(self.ty(x));
        if cut.axis >= shape.len() || !self.fills(cut.parts) {
            return refuse("all_gather", "the value is not cut so");
        }
        if cut.parts == 1 {
            return Ok(x);
        }
        let all = match shape[cut.axis].checked_mul(cut.parts) {
            Some(n) => n,
            None => return refuse("all_gather", "too many elements"),
        };
        shape.set(cut.axis, all);
        let ghost to = Ty { element, shape: shape@ };
        let r = self.push(Operation::AllGather(cut), vec![x], element, shape);
        proof {
            if r is Ok && old(self).wf() {
                let v = r->Ok_0;
                assert(self.m(v) =~= means::all_gather(cut, old(self).m(x), to));
            }
        }
        r
    }

    /// The value that lies cut as `from`, cut along dimension `along` into as many parts. Each chip
    /// receives one part of the whole, where a gather gives it all.
    pub fn all_to_all(&mut self, x: Val, from: Cut, along: usize) -> (r: Made)
        ensures
            old(self).wf() ==> final(self).grows(*old(self)),
            old(self).wf() && r is Ok ==> old(self).has(x),
            old(self).wf() ==> (r matches Ok(v) ==> {
                let tx = old(self).type_of(x);
                let (axis, by) = (from.axis as int, along as int);
                let own = tx.shape.update(by, tx.shape[by] / from.parts);
                let to = Ty {
                    element: tx.element,
                    shape: own.update(axis, (tx.shape[axis] * from.parts) as u64),
                };
                &&& axis < tx.shape.len() && by < tx.shape.len() && axis != by
                &&& from.parts > 0 && old(self).on() % from.parts == 0
                &&& tx.shape[by] % from.parts == 0
                &&& if from.parts == 1 {
                    v == x
                } else {
                    &&& tx.shape[axis] * from.parts <= u64::MAX
                    &&& final(self).has_as(v, to, means::all_to_all(from, by, old(self).m(x), to))
                }
            }),
    {
        proof {
            reveal(result);
            reveal(ModuleBuilder::keeps);
        }
        if !self.knows(x) {
            return refuse("value", "the module has no such value");
        }
        let Type { element, mut shape } = copied(self.ty(x));
        if from.axis >= shape.len() || along >= shape.len() || from.axis == along || !self.fills(
            from.parts,
        ) || shape[along] % from.parts != 0 {
            return refuse(
                "all_to_all",
                "the value is not cut so, or the other dimension has no such parts",
            );
        }
        if from.parts == 1 {
            return Ok(x);
        }
        let all = match shape[from.axis].checked_mul(from.parts) {
            Some(n) => n,
            None => return refuse("all_to_all", "too many elements"),
        };
        let own = shape[along] / from.parts;
        shape.set(along, own);
        shape.set(from.axis, all);
        let ghost to = Ty { element, shape: shape@ };
        let r = self.push(Operation::AllToAll { from, to: along }, vec![x], element, shape);
        proof {
            if r is Ok && old(self).wf() {
                let v = r->Ok_0;
                assert(self.m(v) =~= means::all_to_all(from, along as int, old(self).m(x), to));
            }
        }
        r
    }

    /// Which of `parts` parts the chip has, an i32.
    pub fn part_index(&mut self, parts: u64) -> (r: Made)
        ensures
            old(self).wf() ==> final(self).grows(*old(self)),
            old(self).wf() ==> (r matches Ok(v) ==> parts > 0 && old(self).on() % parts == 0
                && final(self).has_as(v, one_i32(), part_of((old(self).on() / parts) as i64))),
    {
        proof {
            reveal(result);
            reveal(ModuleBuilder::keeps);
        }
        if !self.fills(parts) {
            return refuse("replica_id", "the parts do not fill the mesh");
        }
        let ghost was = *self;
        let ghost one = Ty { element: Element::U32, shape: Seq::empty() };
        let own = match self.push(Operation::ChipIndex, vec![], Element::U32, vec![]) {
            Ok(own) => own,
            Err(why) => return Err(why),
        };
        proof {
            if old(self).wf() {
                assert(self.type_of(own).shape =~= one.shape);
                assert(self.m(own) =~= means::chip_index(one));
            }
        }
        let own = match self.convert(own, Element::I32) {
            Ok(own) => own,
            Err(why) => return Err(why),
        };
        let copies = (self.mesh.chips / parts) as i64;
        let empty: [u64; 0] = [];
        proof {
            assert(empty@ =~= Seq::<u64>::empty());
        }
        let copies = match self.constant(Number::Int(copies), Element::I32, &empty) {
            Ok(copies) => copies,
            Err(why) => return Err(why),
        };
        self.binary(BinaryOperation::Divide, own, copies)
    }
}

} // verus!
