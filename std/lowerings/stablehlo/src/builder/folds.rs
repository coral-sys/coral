//! **The operations that make one number out of many**, or look at many for each: products of
//! matrices, sums and largest numbers along dimensions, and an order by size.
use super::{Made, ModuleBuilder, refuse};
#[cfg(verus_keep_ghost)]
use super::{nth, stepped};
use super::fits::{
    add_left, add_lengths, apart, ascending, copied, joined, paired, same_element, same_shape,
    sums_in,
};
#[cfg(verus_keep_ghost)]
use super::fits::{are_apart, are_ascending, are_paired, lengths_left};
use crate::ir::{DimensionLists, Element, Fold, Operation, Type, Val};
#[cfg(verus_keep_ghost)]
use crate::ir::Ty;
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, result};
#[cfg(verus_keep_ghost)]
use crate::meaning::ops::lengths;
use crate::why::EmitError;
use vstd::slice::slice_to_vec;
use vstd::prelude::*;

verus! {

impl ModuleBuilder {
    /// Sums of products over `contract`, for each index of `batch`, in `element`
    /// ([`Operation::DotGeneral`]).
    pub fn dot(
        &mut self,
        a: Val,
        b: Val,
        batch: (&[usize], &[usize]),
        contract: (&[usize], &[usize]),
        element: Element,
    ) -> (r: Made)
        ensures
            old(self).wf() ==> final(self).grows(*old(self)),
            old(self).wf() && r is Ok ==> old(self).has(a) && old(self).has(b),
            old(self).wf() ==> (r matches Ok(v) ==> {
                let (ta, tb) = (old(self).type_of(a), old(self).type_of(b));
                let (da, db) = (batch.0@ + contract.0@, batch.1@ + contract.1@);
                let to = Ty {
                    element,
                    shape: lengths(ta.shape, batch.0@) + lengths_left(ta.shape, da) + lengths_left(
                        tb.shape,
                        db,
                    ),
                };
                &&& ta.element == tb.element
                &&& are_paired(ta.shape, tb.shape, batch.0@, batch.1@)
                &&& are_paired(ta.shape, tb.shape, contract.0@, contract.1@)
                &&& are_apart(da, ta.shape.len() as int) && are_apart(db, tb.shape.len() as int)
                &&& final(self).has_as(
                    v,
                    to,
                    means::dot(
                        (batch.0@, batch.1@),
                        (contract.0@, contract.1@),
                        old(self).m(a),
                        old(self).m(b),
                        to,
                    ),
                )
            }),
    {
        proof {
            reveal(ModuleBuilder::keeps);
        }
        if !self.knows(a) || !self.knows(b) {
            return refuse("value", "the module has no such value");
        }
        let (sa, sb) = (slice_to_vec(self.shape(a)), slice_to_vec(self.shape(b)));
        if !same_element(self.element(a), self.element(b)) {
            return refuse("dot_general", "the operands are of two element types");
        }
        if !sums_in(self.element(a), element) {
            return refuse(
                "dot_general",
                "a sum in a type that is not the operands' nor a wider one",
            );
        }
        if !paired(&sa, &sb, batch.0, batch.1) || !paired(&sa, &sb, contract.0, contract.1) {
            return refuse("dot_general", "the dimensions do not fit");
        }
        let (da, db) = (joined(batch.0, contract.0), joined(batch.1, contract.1));
        if !apart(&da, sa.len()) || !apart(&db, sb.len()) {
            return refuse("dot_general", "a dimension is named twice");
        }
        let mut shape: Vec<u64> = Vec::new();
        proof {
            reveal(are_paired);
        }
        add_lengths(&mut shape, &sa, batch.0);
        add_left(&mut shape, &sa, &da);
        add_left(&mut shape, &sb, &db);
        let ghost to = Ty {
            element,
            shape: lengths(sa@, batch.0@) + lengths_left(sa@, da@) + lengths_left(sb@, db@),
        };
        proof {
            assert(shape@ =~= to.shape);
        }
        let op = Operation::DotGeneral {
            batch: DimensionLists { first: slice_to_vec(batch.0), second: slice_to_vec(batch.1) },
            contract: DimensionLists {
                first: slice_to_vec(contract.0),
                second: slice_to_vec(contract.1),
            },
        };
        let r = self.push(op, vec![a, b], element, shape);
        proof {
            if r is Ok && old(self).wf() {
                let v = r->Ok_0;
                assert(self.m(v) =~= means::dot(
                    (batch.0@, batch.1@),
                    (contract.0@, contract.1@),
                    old(self).m(a),
                    old(self).m(b),
                    to,
                )) by {
                    reveal(result);
                }
            }
        }
        r
    }

    /// `x` folded over `dims`.
    pub fn reduce(&mut self, fold: Fold, x: Val, dims: &[usize]) -> (r: Made)
        ensures
            old(self).wf() ==> final(self).grows(*old(self)),
            old(self).wf() && r is Ok ==> old(self).has(x),
            old(self).wf() ==> (r matches Ok(v) ==> {
                let tx = old(self).type_of(x);
                let to = Ty { element: tx.element, shape: lengths_left(tx.shape, dims@) };
                &&& are_ascending(dims@, tx.shape.len() as int)
                &&& final(self).has_as(v, to, means::reduce(fold, dims@, old(self).m(x), to))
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
        if !ascending(dims, shape.len()) {
            return refuse("reduce", "no such dimensions");
        }
        if same_element(element, Element::Bool) && matches!(fold, Fold::Add) {
            return refuse("reduce", "a sum of truth values");
        }
        let mut left: Vec<u64> = Vec::new();
        add_left(&mut left, &shape, dims);
        let ghost to = Ty { element, shape: lengths_left(shape@, dims@) };
        proof {
            assert(left@ =~= to.shape);
        }
        let op = Operation::Reduce { fold, dims: slice_to_vec(dims) };
        let r = self.push(op, vec![x], element, left);
        proof {
            if r is Ok && old(self).wf() {
                let v = r->Ok_0;
                assert(self.m(v) =~= means::reduce(fold, dims@, old(self).m(x), to));
            }
        }
        r
    }

    /// The operands of a sort, `keys` and behind it `more`, and their types, if all have one shape.
    fn sorted_operands(&self, keys: Val, more: &[Val]) -> (r: Result<
        (Vec<Val>, Vec<Type>),
        EmitError,
    >)
        ensures
            r matches Ok((operands, results)) ==> {
                let xs = seq![keys] + more@;
                &&& operands@ == xs && results@.len() == xs.len() && self.has(keys)
                &&& self.type_of(keys).shape.len() > 0
                &&& forall|k: int|
                    0 <= k < xs.len() ==> self.has(#[trigger] operands@[k]) && self.type_of(
                        operands@[k],
                    ).shape == self.type_of(keys).shape
                &&& forall|k: int|
                    0 <= k < xs.len() ==> (#[trigger] results@[k]).spec() == self.type_of(xs[k])
            },
    {
        if !self.knows(keys) || !self.knows_all(more) {
            return refuse("value", "the module has no such value");
        }
        let shape = slice_to_vec(self.shape(keys));
        if shape.is_empty() {
            return refuse("sort", "the operands do not fit");
        }
        let ghost xs = seq![keys] + more@;
        let mut operands: Vec<Val> = vec![keys];
        let mut results: Vec<Type> = vec![copied(self.ty(keys))];
        let mut j: usize = 0;
        while j < more.len()
            invariant
                self.has(keys),
                shape@ == self.type_of(keys).shape,
                xs == seq![keys] + more@,
                j <= more@.len(),
                forall|j: int| 0 <= j < more@.len() ==> self.has(#[trigger] more@[j]),
                operands@ =~= xs.take(j + 1),
                results@.len() == j + 1,
                forall|k: int|
                    0 <= k <= j ==> (#[trigger] results@[k]).spec() == self.type_of(xs[k])
                        && self.type_of(xs[k]).shape == shape@,
            decreases more@.len() - j,
        {
            proof {
                assert(xs[j + 1] == more@[j as int]);
            }
            if !same_shape(self.shape(more[j]), &shape) {
                return refuse("sort", "the operands do not fit");
            }
            operands.push(more[j]);
            results.push(copied(self.ty(more[j])));
            j += 1;
        }
        proof {
            assert(operands@ =~= xs);
            assert forall|k: int| 0 <= k < xs.len() implies self.has(#[trigger] operands@[k]) by {
                if k > 0 {
                    assert(xs[k] == more@[k - 1]);
                }
            }
            assert forall|k: int| 0 <= k < xs.len() implies self.type_of(#[trigger] xs[k]).shape
                == shape@ by {
                assert(results@[k].spec() == self.type_of(xs[k]));
            }
        }
        Ok((operands, results))
    }

    /// `keys` in descending order along the last dimension, and `more` in the order that this gives
    /// them.
    pub fn sort_descending(&mut self, keys: Val, more: &[Val]) -> (r: Result<Vec<Val>, EmitError>)
        ensures
            old(self).wf() ==> final(self).grows(*old(self)),
            old(self).wf() && r is Ok ==> old(self).has(keys) && (forall|j: int|
                0 <= j < more@.len() ==> old(self).has(#[trigger] more@[j])),
            r matches Ok(vs) ==> vs@.len() == 1 + more@.len(),
            old(self).wf() ==> (r matches Ok(vs) ==> {
                let xs = seq![keys] + more@;
                &&& vs@.len() == xs.len() && old(self).type_of(keys).shape.len() > 0
                &&& forall|k: int|
                    0 <= k < xs.len() ==> old(self).type_of(#[trigger] xs[k]).shape == old(
                        self,
                    ).type_of(keys).shape
                &&& forall|k: int|
                    0 <= k < xs.len() ==> final(self).has_as(
                        #[trigger] vs@[k],
                        old(self).type_of(xs[k]),
                        means::sorted(
                            vs@[0].0 as int,
                            old(self).m(keys),
                            old(self).m(xs[k]),
                            old(self).type_of(xs[k]),
                        ),
                    )
            }),
    {
        proof {
            reveal(result);
            reveal(ModuleBuilder::keeps);
        }
        let (operands, results) = self.sorted_operands(keys, more)?;
        let ghost xs = seq![keys] + more@;
        proof {
            assert forall|j: int| 0 <= j < more@.len() implies self.has(#[trigger] more@[j]) by {
                assert(operands@[j + 1] == more@[j]);
            }
        }
        let n = results.len();
        let first = match self.push_all(Operation::SortDescending, operands, results) {
            Ok(first) => first,
            Err(why) => return Err(why),
        };
        let vs = Self::from(first, n);
        proof {
            if old(self).wf() {
                let ms = xs.map_values(|v: Val| old(self).m(v));
                assert forall|k: int| 0 <= k < xs.len() implies self.has_as(
                    #[trigger] vs@[k],
                    old(self).type_of(xs[k]),
                    means::sorted(
                        vs@[0].0 as int,
                        old(self).m(keys),
                        old(self).m(xs[k]),
                        old(self).type_of(xs[k]),
                    ),
                ) by {
                    let to = old(self).type_of(xs[k]);
                    assert(results@[k].spec() == to);
                    assert(vs@[k] == nth(first, k) && vs@[0] == nth(first, 0));
                    assert(self.m(vs@[k]) == stepped(
                        Operation::SortDescending,
                        old(self).calls@,
                        ms,
                        (first.0 as int, k),
                        to,
                    ));
                    assert(self.m(vs@[k]) =~= means::sorted(
                        vs@[0].0 as int,
                        old(self).m(keys),
                        old(self).m(xs[k]),
                        to,
                    )) by {
                        reveal(result);
                    }
                }
            }
        }
        Ok(vs)
    }
}

} // verus!
