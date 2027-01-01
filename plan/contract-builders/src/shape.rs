//! What each contract has the form of: its items are one count, an input and an output are found by
//! item, member and element, what an item goes on from is an operation's to take, and an operation
//! has the name `owner/name`. [`crate::contract::Builder::finish`] asks here. A check can only
//! refuse, so no reader has to believe it.
#![allow(
    clippy::needless_range_loop,
    clippy::manual_range_contains,
    clippy::collapsible_match,
    reason = "a loop by a counter of which its invariant speaks; `contains` of a range has no specification; an assert stands in the inner condition"
)]
use crate::contract::{OpDoes, OpSaid};
use crate::num::WhyNot;
use coral_plan_ir::data::*;
use coral_plan_ir::terms::linear_eq;
use vstd::prelude::*;

verus! {

/// `l` is one parameter.
pub closed spec fn is_param(l: LinearData) -> bool {
    l.constant == 0 && l.stride_terms@.len() == 0 && l.terms@.len() == 1 && l.terms@[0].0 == 1
        && l.terms@[0].1 is Param
}

/// The number of items is one live count, or a size.
pub closed spec fn counts_items(a: AffineData) -> bool {
    a.words@.len() == 0 && (is_param(a.linear) || a.linear.terms@.len() == 0
        && a.linear.stride_terms@.len() == 0)
}

/// Whether the number of items is one live count, or a size.
fn is_count(a: &AffineData) -> (r: bool)
    ensures
        r == counts_items(*a),
{
    if a.words.len() != 0 || a.linear.stride_terms.len() != 0 {
        return false;
    }
    if a.linear.terms.len() == 0 {
        return true;
    }
    a.linear.terms.len() == 1 && a.linear.constant == 0 && a.linear.terms[0].0 == 1
        && matches!(
        a.linear.terms[0].1,
        VarData::Param(_)
    )
}

/// An output is found by `[item < n, member < m, element < W, ..]`, `n` the contract's items.
pub closed spec fn is_boxed(v: ViewData, items: AffineData) -> bool {
    &&& v.bounds@.len() >= 3
    &&& v.bounds@[0].den() == items.linear.den()
}

/// Why the output `v` is not found by item and element.
fn unboxed(v: &ViewData, items: &AffineData) -> (r: Option<WhyNot>)
    ensures
        r is None ==> is_boxed(*v, *items),
{
    if v.bounds.len() < 3 {
        return Some("the box of an output is `[item < n, member < m, element < W, ..]`");
    }
    if !linear_eq(&v.bounds[0], &items.linear) {
        return Some("an output has another number of items than the contract");
    }
    None
}

/// `c` may stand in one of the two parts of an operation's name. An owner outside this repository
/// has a point in his, `acme.models/square`.
spec fn is_small(c: u8) -> bool {
    97 <= c <= 122 || 48 <= c <= 57 || c == 45 || c == 46
}

/// `x` is `owner/name` in small letters, digits, `-` and `.`, the slash at `cut`.
// verus-lint: allow(bytes): the letters of an operation's name, which the code reads one by one
spec fn is_named_at(x: Seq<u8>, cut: int) -> bool {
    0 < cut < x.len() - 1 && x[cut] == 47 && forall|i: int|
        0 <= i < x.len() && i != cut ==> is_small(#[trigger] x[i])
}

/// The operation has the name `owner/name` in small letters.
pub closed spec fn is_named(name: &'static str) -> bool {
    exists|cut: int| is_named_at(vstd::utf8::encode_utf8(name@), cut)
}

/// Whether the operation has the name `owner/name` in small letters.
fn is_family(name: &'static str) -> (r: bool)
    ensures
        r ==> is_named(name),
{
    let x = name.as_bytes();
    let mut cut: Option<usize> = None;
    for i in 0..x.len()
        invariant
            x@ == vstd::utf8::encode_utf8(name@),
            match cut {
                Some(c) => c < i && x@[c as int] == 47 && forall|j: int|
                    0 <= j < i && j != c ==> is_small(#[trigger] x@[j]),
                None => forall|j: int| 0 <= j < i ==> is_small(#[trigger] x@[j]),
            },
    {
        let c = x[i];
        if c == 47 && cut.is_none() {
            cut = Some(i);
        } else if !(97 <= c && c <= 122 || 48 <= c && c <= 57 || c == 45 || c == 46) {
            return false;
        }
    }
    match cut {
        Some(c) => {
            if 0 < c && c < x.len() - 1 {
                assert(is_named_at(x@, c as int));
                true
            } else {
                false
            }
        },
        None => false,
    }
}

/// Each input of `c` is found by item, member and element.
closed spec fn ports_boxed(c: ContractData) -> bool {
    forall|i: int| 0 <= i < c.inputs@.len() ==> (#[trigger] c.inputs@[i]).view.bounds@.len() >= 3
}

/// Whether each input of `c` is found by item, member and element.
fn are_ports_boxed(c: &ContractData) -> (r: bool)
    ensures
        r ==> ports_boxed(*c),
{
    for i in 0..c.inputs.len()
        invariant
            forall|j: int| 0 <= j < i ==> (#[trigger] c.inputs@[j]).view.bounds@.len() >= 3,
    {
        if c.inputs[i].view.bounds.len() < 3 {
            return false;
        }
    }
    true
}

/// Why an output of `c` is not found by item and element.
fn unboxed_output(c: &ContractData) -> (r: Option<WhyNot>)
    ensures
        r is None ==> forall|o: int|
            0 <= o < c.outputs@.len() ==> is_boxed((#[trigger] c.outputs@[o]).view, c.items),
{
    for o in 0..c.outputs.len()
        invariant
            forall|j: int| 0 <= j < o ==> is_boxed((#[trigger] c.outputs@[j]).view, c.items),
    {
        let why = unboxed(&c.outputs[o].view, &c.items);
        if why.is_some() {
            return why;
        }
    }
    None
}

/// Whether each of the operations `ops` has the name `owner/name`.
fn are_named(ops: &Vec<OpSaid>) -> (r: bool)
    ensures
        r ==> forall|n: int| 0 <= n < ops@.len() ==> is_named((#[trigger] ops@[n]).name),
{
    for n in 0..ops.len()
        invariant
            forall|j: int| 0 <= j < n ==> is_named((#[trigger] ops@[j]).name),
    {
        if !is_family(ops[n].name) {
            return false;
        }
    }
    true
}

/// The operand takes a value of another item: one that an item goes on from, or members after those
/// of a port.
spec fn goes_on(o: OperandData) -> bool {
    o is Carry || o is Extended
}

/// None of `all` takes a value of another item.
spec fn none_goes_on(all: Seq<OperandData>) -> bool {
    forall|a: int| 0 <= a < all.len() ==> !goes_on(#[trigger] all[a])
}

/// The node `b` takes a value of another item only if it computes: a store and a copy keep what the
/// contract has made.
spec fn keeps_made(b: BodyNodeData, ops: Seq<OpSaid>) -> bool {
    b.op < ops.len() && !(ops[b.op as int].does is Compute) ==> none_goes_on(b.args@)
}

/// A value of another item goes into an operation alone: into no output, no store and no copy.
closed spec fn goes_on_in_ops(c: ContractData, ops: Seq<OpSaid>) -> bool {
    &&& forall|o: int| 0 <= o < c.outputs@.len() ==> !goes_on((#[trigger] c.outputs@[o]).source)
    &&& forall|n: int| 0 <= n < c.body@.len() ==> keeps_made(#[trigger] c.body@[n], ops)
}

/// Whether one of `all` takes a value of another item.
fn one_goes_on(all: &Vec<OperandData>) -> (r: bool)
    ensures
        !r ==> none_goes_on(all@),
{
    for a in 0..all.len()
        invariant
            forall|j: int| 0 <= j < a ==> !goes_on(#[trigger] all@[j]),
    {
        if matches!(all[a], OperandData::Carry { .. } | OperandData::Extended { .. }) {
            return true;
        }
    }
    false
}

/// Whether a value of another item goes into an operation alone.
fn is_only_taken_by_ops(c: &ContractData, ops: &Vec<OpSaid>) -> (r: bool)
    ensures
        r ==> goes_on_in_ops(*c, ops@),
{
    for o in 0..c.outputs.len()
        invariant
            forall|j: int| 0 <= j < o ==> !goes_on((#[trigger] c.outputs@[j]).source),
    {
        if matches!(
            c.outputs[o].source,
            OperandData::Carry { .. } | OperandData::Extended { .. }
        ) {
            return false;
        }
    }
    for n in 0..c.body.len()
        invariant
            forall|j: int| 0 <= j < n ==> keeps_made(#[trigger] c.body@[j], ops@),
    {
        let b = &c.body[n];
        if b.op < ops.len() as u64 && !matches!(ops[b.op as usize].does, OpDoes::Compute)
            && one_goes_on(&b.args) {
            return false;
        }
    }
    true
}

/// The contract `c` with the operations `ops` has the form of one.
pub closed spec fn is_formed(c: ContractData, ops: Seq<OpSaid>) -> bool {
    &&& counts_items(c.items)
    &&& ports_boxed(c)
    &&& goes_on_in_ops(c, ops)
    &&& forall|o: int|
        0 <= o < c.outputs@.len() ==> is_boxed((#[trigger] c.outputs@[o]).view, c.items)
    &&& forall|n: int| 0 <= n < ops.len() ==> is_named((#[trigger] ops[n]).name)
}

/// Why `c` with the operations `ops` has not the form of a contract.
pub(crate) fn refuses(c: &ContractData, ops: &Vec<OpSaid>) -> (r: Option<WhyNot>)
    ensures
        r is None ==> is_formed(*c, ops@),
{
    if !is_count(&c.items) {
        return Some("the items are one live count, or a size without one");
    }
    if !are_ports_boxed(c) {
        return Some("the box of a port is `[item < n, member < m, element < W, ..]`");
    }
    let why = unboxed_output(c);
    if why.is_some() {
        return why;
    }
    if !is_only_taken_by_ops(c, ops) {
        return Some("the value that an item goes on from is given away: an operation takes that");
    }
    if !are_named(ops) {
        return Some("the name of an operation is `owner/name`, in small letters");
    }
    None
}

} // verus!
