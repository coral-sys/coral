//! **The operations that move numbers and compute none**: another shape or order, copies along a
//! dimension, parts and joins, and rows that are taken out of a value or put into one.
use super::{Made, ModuleBuilder, refuse};
use super::fits::{add_lengths, apart, ascending, copied, count, same_element, same_shape};
#[cfg(verus_keep_ghost)]
use super::fits::{alike, are_apart, are_ascending, sliced_from, together};
use crate::ir::{Element, Operation, Type, Val};
#[cfg(verus_keep_ghost)]
use crate::ir::Ty;
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, result};
#[cfg(verus_keep_ghost)]
use crate::meaning::ops::{lengths, volume};
use vstd::slice::slice_to_vec;
use vstd::prelude::*;

verus! {

impl ModuleBuilder {
    /// The same elements in the same order, under `shape`; `x` itself where it has it.
    pub fn reshape(&mut self, x: Val, shape: &[u64]) -> (r: Made)
        ensures
            old(self).wf() ==> final(self).grows(*old(self)),
            old(self).wf() && r is Ok ==> old(self).has(x),
            old(self).wf() ==> (r matches Ok(v) ==> if old(self).type_of(x).shape == shape@ {
                v == x
            } else {
                final(self).has_as(
                    v,
                    (Ty { element: old(self).type_of(x).element, shape: shape@ }),
                    means::reshape(
                        old(self).m(x),
                        (Ty { element: old(self).type_of(x).element, shape: shape@ }),
                    ),
                )
            }),
            old(self).wf() ==> (r is Ok ==> volume(shape@) == volume(old(self).type_of(x).shape)),
    {
        proof {
            reveal(result);
            reveal(ModuleBuilder::keeps);
        }
        if !self.knows(x) {
            return refuse("value", "the module has no such value");
        }
        if same_shape(self.shape(x), shape) {
            return Ok(x);
        }
        let same = match (count(shape), count(self.shape(x))) {
            (Some(n), Some(m)) => n == m,
            _ => false,
        };
        if !same {
            return refuse("reshape", "another number of elements");
        }
        let element = self.element(x);
        let r = self.push(Operation::Reshape, vec![x], element, slice_to_vec(shape));
        proof {
            if r is Ok && old(self).wf() {
                let v = r->Ok_0;
                assert(self.m(v) =~= means::reshape(
                    old(self).m(x),
                    (Ty { element: old(self).type_of(x).element, shape: shape@ }),
                ));
            }
        }
        r
    }

    /// Dimension `i` of the result is dimension `perm[i]` of `x`.
    pub fn transpose(&mut self, x: Val, perm: &[usize]) -> (r: Made)
        ensures
            old(self).wf() ==> final(self).grows(*old(self)),
            old(self).wf() && r is Ok ==> old(self).has(x),
            old(self).wf() ==> (r matches Ok(v) ==> final(self).has_as(
                v,
                (Ty {
                    element: old(self).type_of(x).element,
                    shape: lengths(old(self).type_of(x).shape, perm@),
                }),
                means::transpose(
                    perm@,
                    old(self).m(x),
                    (Ty {
                        element: old(self).type_of(x).element,
                        shape: lengths(old(self).type_of(x).shape, perm@),
                    }),
                ),
            )),
            old(self).wf() ==> (r is Ok ==> perm@.len() == old(self).type_of(x).shape.len()),
            old(self).wf() ==> (r is Ok ==> are_apart(perm@, perm@.len() as int)),
    {
        proof {
            reveal(ModuleBuilder::keeps);
        }
        if !self.knows(x) {
            return refuse("value", "the module has no such value");
        }
        let Type { element, shape } = copied(self.ty(x));
        if perm.len() != shape.len() || !apart(perm, shape.len()) {
            return refuse("transpose", "no permutation of the dimensions");
        }
        let mut to: Vec<u64> = Vec::new();
        proof {
            reveal(are_apart);
        }
        add_lengths(&mut to, &shape, perm);
        let ghost lens = to@;
        proof {
            assert(lens =~= lengths(shape@, perm@));
        }
        let op = Operation::Transpose { perm: slice_to_vec(perm) };
        let r = self.push(op, vec![x], element, to);
        proof {
            if r is Ok && old(self).wf() {
                let v = r->Ok_0;
                assert(self.m(v) =~= means::transpose(
                    perm@,
                    old(self).m(x),
                    (Ty {
                        element: old(self).type_of(x).element,
                        shape: lengths(old(self).type_of(x).shape, perm@),
                    }),
                )) by {
                    reveal(result);
                }
            }
        }
        r
    }

    /// `x` repeated to `shape`: its dimension `i` is dimension `dims[i]` there.
    pub fn broadcast(&mut self, x: Val, shape: &[u64], dims: &[usize]) -> (r: Made)
        ensures
            old(self).wf() ==> final(self).grows(*old(self)),
            old(self).wf() && r is Ok ==> old(self).has(x),
            old(self).wf() ==> (r matches Ok(v) ==> final(self).has_as(
                v,
                (Ty { element: old(self).type_of(x).element, shape: shape@ }),
                means::broadcast(
                    dims@,
                    old(self).m(x),
                    (Ty { element: old(self).type_of(x).element, shape: shape@ }),
                ),
            )),
            old(self).wf() ==> (r is Ok ==> are_ascending(dims@, shape@.len() as int)),
            old(self).wf() ==> (r is Ok ==> old(self).type_of(x).shape == lengths(shape@, dims@)),
    {
        proof {
            reveal(result);
            reveal(ModuleBuilder::keeps);
        }
        if !self.knows(x) {
            return refuse("value", "the module has no such value");
        }
        let Type { element, shape: from } = copied(self.ty(x));
        if !ascending(dims, shape.len()) {
            return refuse("broadcast_in_dim", "the dimensions do not fit");
        }
        proof {
            reveal(are_ascending);
        }
        let mut there: Vec<u64> = Vec::new();
        add_lengths(&mut there, shape, dims);
        proof {
            assert(there@ =~= lengths(shape@, dims@));
        }
        if !same_shape(&there, &from) {
            return refuse("broadcast_in_dim", "the dimensions do not fit");
        }
        let op = Operation::BroadcastInDim { dims: slice_to_vec(dims) };
        let r = self.push(op, vec![x], element, slice_to_vec(shape));
        proof {
            if r is Ok && old(self).wf() {
                let v = r->Ok_0;
                assert(self.m(v) =~= means::broadcast(
                    dims@,
                    old(self).m(x),
                    (Ty { element: old(self).type_of(x).element, shape: shape@ }),
                ));
            }
        }
        r
    }

    /// The indices `from .. to` along `dim`, and all along the others.
    pub fn slice(&mut self, x: Val, dim: usize, from: u64, to: u64) -> (r: Made)
        ensures
            old(self).wf() ==> final(self).grows(*old(self)),
            old(self).wf() && r is Ok ==> old(self).has(x),
            old(self).wf() ==> (r matches Ok(v) ==> final(self).has_as(
                v,
                (Ty {
                    element: old(self).type_of(x).element,
                    shape: old(self).type_of(x).shape.update(dim as int, (to - from) as u64),
                }),
                means::slice(
                    sliced_from(old(self).type_of(x).shape.len(), dim as int, from),
                    old(self).m(x),
                    (Ty {
                        element: old(self).type_of(x).element,
                        shape: old(self).type_of(x).shape.update(dim as int, (to - from) as u64),
                    }),
                ),
            )),
            old(self).wf() ==> (r is Ok ==> dim < old(self).type_of(x).shape.len() && from <= to
                <= old(self).type_of(x).shape[dim as int]),
    {
        proof {
            reveal(result);
            reveal(ModuleBuilder::keeps);
        }
        if !self.knows(x) {
            return refuse("value", "the module has no such value");
        }
        let Type { element, mut shape } = copied(self.ty(x));
        if dim >= shape.len() || from > to || to > shape[dim] {
            return refuse("slice", "outside the operand");
        }
        let mut first: Vec<u64> = Vec::new();
        while first.len() < shape.len()
            invariant
                first@.len() <= shape@.len(),
                forall|d: int| 0 <= d < first@.len() ==> first@[d] == 0,
            decreases shape@.len() - first@.len(),
        {
            first.push(0);
        }
        let mut end = slice_to_vec(&shape);
        first.set(dim, from);
        end.set(dim, to);
        shape.set(dim, to - from);
        proof {
            assert(first@ =~= sliced_from(shape@.len(), dim as int, from));
        }
        let op = Operation::Slice { from: first, to: end };
        let r = self.push(op, vec![x], element, shape);
        proof {
            if r is Ok && old(self).wf() {
                let v = r->Ok_0;
                assert(self.m(v) =~= means::slice(
                    sliced_from(old(self).type_of(x).shape.len(), dim as int, from),
                    old(self).m(x),
                    (Ty {
                        element: old(self).type_of(x).element,
                        shape: old(self).type_of(x).shape.update(dim as int, (to - from) as u64),
                    }),
                ));
            }
        }
        r
    }

    /// `parts` one behind the other along `dim`.
    pub fn concatenate(&mut self, parts: &[Val], dim: usize) -> (r: Made)
        ensures
            old(self).wf() ==> final(self).grows(*old(self)),
            old(self).wf() && r is Ok ==> (forall|j: int|
                0 <= j < parts@.len() ==> old(self).has(#[trigger] parts@[j])),
            old(self).wf() ==> (r matches Ok(v) ==> {
                let tys = parts@.map_values(|p: Val| old(self).type_of(p));
                let to = Ty {
                    element: tys[0].element,
                    shape: tys[0].shape.update(dim as int, together(tys, dim as int) as u64),
                };
                &&& parts@.len() > 0 && dim < tys[0].shape.len() && together(tys, dim as int)
                    <= u64::MAX
                &&& forall|j: int|
                    0 <= j < parts@.len() ==> #[trigger] alike(tys[0], tys[j], dim as int)
                &&& final(self).has_as(
                    v,
                    to,
                    means::concatenate(dim as int, parts@.map_values(|p: Val| old(self).m(p)), to),
                )
            }),
    {
        proof {
            reveal(result);
            reveal(ModuleBuilder::keeps);
        }
        if !self.knows_all(parts) {
            return refuse("value", "the module has no such value");
        }
        if parts.is_empty() {
            return refuse("concatenate", "no operand");
        }
        let ghost tys = parts@.map_values(|p: Val| self.type_of(p));
        let Type { element, mut shape } = copied(self.ty(parts[0]));
        if dim >= shape.len() {
            return refuse("concatenate", "no such dimension");
        }
        let mut along: u64 = 0;
        let mut j: usize = 0;
        while j < parts.len()
            invariant
                *self == *old(self),
                old(self).keeps(*old(self)),
                j <= parts@.len(),
                forall|j: int| 0 <= j < parts@.len() ==> self.has(#[trigger] parts@[j]),
                tys == parts@.map_values(|p: Val| self.type_of(p)),
                tys.len() == parts@.len() > 0,
                tys[0] == (Ty { element, shape: shape@ }),
                dim < shape@.len(),
                along == together(tys.take(j as int), dim as int),
                forall|i: int| 0 <= i < j ==> #[trigger] alike(tys[0], tys[i], dim as int),
            decreases parts@.len() - j,
        {
            let t = self.ty(parts[j]);
            proof {
                assert(t.spec() == tys[j as int]);
                assert(tys.take(j + 1).drop_last() =~= tys.take(j as int));
            }
            if !same_element(t.element, element) || t.shape.len() != shape.len() {
                return refuse("concatenate", "the operands do not fit");
            }
            let mut d: usize = 0;
            while d < shape.len()
                invariant
                    *self == *old(self),
                    old(self).keeps(*old(self)),
                    d <= shape@.len() == t.shape@.len(),
                    forall|i: int| 0 <= i < d && i != dim ==> t.shape@[i] == shape@[i],
                decreases shape@.len() - d,
            {
                if d != dim && t.shape[d] != shape[d] {
                    return refuse("concatenate", "the operands do not fit");
                }
                d += 1;
            }
            proof {
                reveal(alike);
            }
            along =
            match along.checked_add(t.shape[dim]) {
                Some(n) => n,
                None => return refuse("concatenate", "too many elements"),
            };
            j += 1;
        }
        proof {
            assert(tys.take(j as int) =~= tys);
        }
        shape.set(dim, along);
        let r = self.push(Operation::Concatenate { dim }, slice_to_vec(parts), element, shape);
        proof {
            if r is Ok && old(self).wf() {
                let v = r->Ok_0;
                let xs = parts@.map_values(|p: Val| old(self).m(p));
                let to = Ty { element, shape: shape@ };
                assert(self.m(v) =~= means::concatenate(dim as int, xs, to));
            }
        }
        r
    }

    /// The entries `at` of the first dimension of `x` ([`Operation::TakeRows`]).
    pub fn take_rows(&mut self, x: Val, at: Val) -> (r: Made)
        ensures
            old(self).wf() ==> final(self).grows(*old(self)),
            old(self).wf() && r is Ok ==> old(self).has(x) && old(self).has(at),
            old(self).wf() ==> (r matches Ok(v) ==> {
                let (tx, ta) = (old(self).type_of(x), old(self).type_of(at));
                let to = Ty { element: tx.element, shape: ta.shape + tx.shape.skip(1) };
                &&& tx.shape.len() > 0 && tx.shape[0] > 0 && ta.element == Element::I32
                &&& final(self).has_as(v, to, means::take_rows(old(self).m(x), old(self).m(at), to))
            }),
    {
        proof {
            reveal(result);
            reveal(ModuleBuilder::keeps);
        }
        if !self.knows(x) || !self.knows(at) {
            return refuse("value", "the module has no such value");
        }
        let Type { element, shape } = copied(self.ty(x));
        if shape.is_empty() || shape[0] == 0 || !same_element(self.element(at), Element::I32) {
            return refuse("gather", "no rows, or indices that are no i32");
        }
        let mut to = slice_to_vec(self.shape(at));
        let ghost first = to@;
        let mut d: usize = 1;
        while d < shape.len()
            invariant
                1 <= d <= shape@.len(),
                to@ =~= first + shape@.subrange(1, d as int),
            decreases shape@.len() - d,
        {
            to.push(shape[d]);
            d += 1;
        }
        let ghost ty = Ty { element, shape: first + shape@.skip(1) };
        proof {
            assert(to@ =~= ty.shape);
        }
        let r = self.push(Operation::TakeRows, vec![x, at], element, to);
        proof {
            if r is Ok && old(self).wf() {
                let v = r->Ok_0;
                assert(self.m(v) =~= means::take_rows(old(self).m(x), old(self).m(at), ty));
            }
        }
        r
    }

    /// The elements `at` of each row of `x` ([`Operation::TakeAlong`]).
    pub fn take_along(&mut self, x: Val, at: Val) -> (r: Made)
        ensures
            old(self).wf() ==> final(self).grows(*old(self)),
            old(self).wf() && r is Ok ==> old(self).has(x) && old(self).has(at),
            old(self).wf() ==> (r matches Ok(v) ==> {
                let (tx, ta) = (old(self).type_of(x), old(self).type_of(at));
                let to = Ty { element: tx.element, shape: ta.shape };
                &&& tx.shape.len() == ta.shape.len() > 0 && tx.shape.last() > 0
                &&& ta.shape.drop_last() == tx.shape.drop_last() && ta.element == Element::I32
                &&& final(self).has_as(
                    v,
                    to,
                    means::take_along(old(self).m(x), old(self).m(at), to),
                )
            }),
    {
        proof {
            reveal(result);
            reveal(ModuleBuilder::keeps);
        }
        if !self.knows(x) || !self.knows(at) {
            return refuse("value", "the module has no such value");
        }
        let (tx, ta) = (copied(self.ty(x)), copied(self.ty(at)));
        if tx.shape.is_empty() || ta.shape.len() != tx.shape.len() || !same_element(
            ta.element,
            Element::I32,
        ) || tx.shape[tx.shape.len() - 1] == 0 {
            return refuse("gather", "the indices do not fit the rows");
        }
        let mut d: usize = 0;
        while d < tx.shape.len() - 1
            invariant
                *self == *old(self),
                old(self).keeps(*old(self)),
                d < tx.shape@.len() == ta.shape@.len(),
                forall|i: int| 0 <= i < d ==> ta.shape@[i] == tx.shape@[i],
            decreases tx.shape@.len() - d,
        {
            if ta.shape[d] != tx.shape[d] {
                return refuse("gather", "the indices do not fit the rows");
            }
            d += 1;
        }
        let ghost to = Ty { element: tx.element, shape: ta.shape@ };
        proof {
            assert(ta.shape@.drop_last() =~= tx.shape@.drop_last());
        }
        let r = self.push(Operation::TakeAlong, vec![x, at], tx.element, ta.shape);
        proof {
            if r is Ok && old(self).wf() {
                let v = r->Ok_0;
                assert(self.m(v) =~= means::take_along(old(self).m(x), old(self).m(at), to));
            }
        }
        r
    }

    /// `x` with the entries `at` of its first dimension replaced by `rows`
    /// ([`Operation::PutRows`]).
    pub fn put_rows(&mut self, x: Val, at: Val, rows: Val) -> (r: Made)
        ensures
            old(self).wf() ==> final(self).grows(*old(self)),
            old(self).wf() && r is Ok ==> old(self).has(x) && old(self).has(at) && old(self).has(
                rows,
            ),
            old(self).wf() ==> (r matches Ok(v) ==> {
                let (tx, ta) = (old(self).type_of(x), old(self).type_of(at));
                &&& tx.shape.len() > 0 && ta.element == Element::I32 && ta.shape.len() == 1
                &&& old(self).type_of(rows) == (Ty {
                    element: tx.element,
                    shape: tx.shape.update(0, ta.shape[0]),
                })
                &&& final(self).has_as(
                    v,
                    tx,
                    means::put_rows(old(self).m(x), old(self).m(at), old(self).m(rows), tx),
                )
            }),
    {
        self.put_rows_as(Operation::PutRows, x, at, rows)
    }

    /// The same with the promise to the compiler that no two entries of `at` are equal, those that
    /// name no entry of `x` too ([`Operation::PutRowsAllDiffer`]). Nothing here can see it: where
    /// it is false nothing is known of what is made.
    pub fn put_rows_all_differ(&mut self, x: Val, at: Val, rows: Val) -> (r: Made)
        ensures
            old(self).wf() ==> final(self).grows(*old(self)),
            old(self).wf() && r is Ok ==> old(self).has(x) && old(self).has(at) && old(self).has(
                rows,
            ),
            old(self).wf() ==> (r matches Ok(v) ==> {
                let (tx, ta) = (old(self).type_of(x), old(self).type_of(at));
                &&& tx.shape.len() > 0 && ta.element == Element::I32 && ta.shape.len() == 1
                &&& old(self).type_of(rows) == (Ty {
                    element: tx.element,
                    shape: tx.shape.update(0, ta.shape[0]),
                })
                &&& final(self).has_as(
                    v,
                    tx,
                    means::put_rows_all_differ(
                        old(self).m(x),
                        old(self).m(at),
                        old(self).m(rows),
                        tx,
                    ),
                )
            }),
    {
        self.put_rows_as(Operation::PutRowsAllDiffer, x, at, rows)
    }

    /// Either of the two, whose checks are the same.
    fn put_rows_as(&mut self, op: Operation, x: Val, at: Val, rows: Val) -> (r: Made)
        requires
            op is PutRows || op is PutRowsAllDiffer,
        ensures
            old(self).wf() ==> final(self).grows(*old(self)),
            old(self).wf() && r is Ok ==> old(self).has(x) && old(self).has(at) && old(self).has(
                rows,
            ),
            old(self).wf() ==> (r matches Ok(v) ==> {
                let (tx, ta) = (old(self).type_of(x), old(self).type_of(at));
                &&& tx.shape.len() > 0 && ta.element == Element::I32 && ta.shape.len() == 1
                &&& old(self).type_of(rows) == (Ty {
                    element: tx.element,
                    shape: tx.shape.update(0, ta.shape[0]),
                })
                &&& final(self).has_as(
                    v,
                    tx,
                    if op is PutRows {
                        means::put_rows(old(self).m(x), old(self).m(at), old(self).m(rows), tx)
                    } else {
                        means::put_rows_all_differ(
                            old(self).m(x),
                            old(self).m(at),
                            old(self).m(rows),
                            tx,
                        )
                    },
                )
            }),
    {
        proof {
            reveal(result);
            reveal(ModuleBuilder::keeps);
        }
        if !self.knows(x) || !self.knows(at) || !self.knows(rows) {
            return refuse("value", "the module has no such value");
        }
        let Type { element, shape } = copied(self.ty(x));
        let (ta, tr) = (self.ty(at), self.ty(rows));
        if shape.is_empty() || !same_element(ta.element, Element::I32) || ta.shape.len() != 1
            || !same_element(tr.element, element) || tr.shape.len() != shape.len() || tr.shape[0]
            != ta.shape[0] {
            return refuse("scatter", "the rows do not fit");
        }
        let mut d: usize = 1;
        while d < shape.len()
            invariant
                *self == *old(self),
                old(self).keeps(*old(self)),
                1 <= d <= shape@.len() == tr.shape@.len(),
                forall|i: int| 1 <= i < d ==> tr.shape@[i] == shape@[i],
            decreases shape@.len() - d,
        {
            if tr.shape[d] != shape[d] {
                return refuse("scatter", "the rows do not fit");
            }
            d += 1;
        }
        let ghost to = Ty { element, shape: shape@ };
        proof {
            assert(tr.shape@ =~= shape@.update(0, ta.shape@[0]));
        }
        let r = self.push(op, vec![x, at, rows], element, shape);
        proof {
            if r is Ok && old(self).wf() {
                let v = r->Ok_0;
                let (mx, ma, mr) = (old(self).m(x), old(self).m(at), old(self).m(rows));
                if op is PutRows {
                    assert(self.m(v) =~= means::put_rows(mx, ma, mr, to));
                } else {
                    assert(self.m(v) =~= means::put_rows_all_differ(mx, ma, mr, to));
                }
            }
        }
        r
    }
}

} // verus!
