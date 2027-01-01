//! What the operators and the operations of many lines have in common: a number for every place, a
//! row's number for each of its places, and an empty module for lines alone.
use super::{refuse, Copies, ModuleBuilder};
use crate::ir::{BinaryOperation, Number, Order, Type, Val};
#[cfg(verus_keep_ghost)]
use crate::ir::{Element, Ty};
use crate::layout::MeshShape;
#[cfg(verus_keep_ghost)]
use crate::meaning::means;
#[cfg(verus_keep_ghost)]
use crate::proofs::module::{specs, types_on_all};
use crate::why::EmitError;
use vstd::prelude::*;
use vstd::slice::slice_to_vec;

verus! {

/// The largest vocabulary here, a quarter of the operator's: the cuts count runs of 256 tokens by a
/// square of as many numbers as there are runs.
pub(crate) const MOST_TOKENS: u64 = 0x10_0000;

/// `op` of `x` and the same number at every place.
pub(crate) fn with(b: &mut ModuleBuilder, op: BinaryOperation, x: Val, number: i64) -> (r: Result<
    Val,
    EmitError,
>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(v) ==> {
            let to = old(b).type_of(x);
            old(b).has(x) && final(b).has_as(
                v,
                to,
                means::binary(op, old(b).m(x), means::constant(Number::Int(number), to), to),
            )
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    if !b.knows(x) {
        return refuse("sample", "no value of the module");
    }
    let shape = slice_to_vec(b.shape(x));
    let element = b.element(x);
    let number = b.constant(Number::Int(number), element, &shape)?;
    b.binary(op, x, number)
}

/// Whether `x` stands so to the same number, at each place.
pub(crate) fn is(b: &mut ModuleBuilder, x: Val, order: Order, number: i64) -> (r: Result<
    Val,
    EmitError,
>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(v) ==> {
            let (of, to) = (
                old(b).type_of(x),
                Ty { element: Element::Bool, shape: old(b).type_of(x).shape },
            );
            old(b).has(x) && final(b).has_as(
                v,
                to,
                means::compare(order, old(b).m(x), means::constant(Number::Int(number), of), to),
            )
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    if !b.knows(x) {
        return refuse("sample", "no value of the module");
    }
    let shape = slice_to_vec(b.shape(x));
    let element = b.element(x);
    let number = b.constant(Number::Int(number), element, &shape)?;
    b.compare(order, x, number)
}

/// `number` where `on` is true, else `x`.
pub(crate) fn put(b: &mut ModuleBuilder, on: Val, number: i64, x: Val) -> (r: Result<
    Val,
    EmitError,
>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(v) ==> {
            let to = old(b).type_of(x);
            old(b).has(x) && old(b).has(on) && final(b).has_as(
                v,
                to,
                means::select(
                    old(b).m(on),
                    means::constant(Number::Int(number), to),
                    old(b).m(x),
                    to,
                ),
            )
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    if !b.knows(on) || !b.knows(x) {
        return refuse("sample", "no value of the module");
    }
    let shape = slice_to_vec(b.shape(x));
    let element = b.element(x);
    let number = b.constant(Number::Int(number), element, &shape)?;
    b.select(on, number, x)
}

/// `x`, `[rows]`, for each of a row's `n` places.
pub(crate) fn each(b: &mut ModuleBuilder, x: Val, n: u64) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(v) ==> {
            let of = old(b).type_of(x);
            let to = Ty { element: of.element, shape: seq![of.shape[0], n] };
            old(b).has(x) && of.shape.len() == 1 && final(b).has_as(
                v,
                to,
                means::broadcast(seq![0usize], old(b).m(x), to),
            )
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let shape = b.shape(x);
    if shape.len() != 1 {
        return refuse("sample", "no number for each row");
    }
    let rows = shape[0];
    let ghost (had, of) = (b.has(x), b.type_of(x).shape);
    let r = b.broadcast(x, &[rows, n], &[0]);
    proof {
        if had {
            assert([rows, n]@ =~= seq![of[0], n]);
        }
        assert([0usize]@ =~= seq![0usize]);
    }
    r
}

/// A module that takes values of these types and is never run, so it is for no chip: what is built
/// in it are the lines of one operation.
pub(crate) fn lines_on(of: &[Type]) -> (r: ModuleBuilder)
    ensures
        r.wf(),
        r.is_empty(),
        r.input_types() == specs(of@),
{
    let types = super::fits::all_copied(of);
    let mut kept: Vec<bool> = Vec::new();
    let mut copies: Vec<Copies> = Vec::new();
    let mut j: usize = 0;
    while j < of.len()
        decreases of.len() - j,
    {
        kept.push(false);
        copies.push(Copies::unknown());
        j += 1;
    }
    proof {
        reveal(types_on_all);
        assert(specs(types@) =~= specs(of@));
    }
    ModuleBuilder::begun(MeshShape { chips: 0 }, vec![], types, kept, copies)
}

} // verus!
