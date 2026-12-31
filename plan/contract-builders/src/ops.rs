//! The operations of a contract, each counted once: a text that says the same operation over the
//! same values again means the one that it said.
use crate::alike::is_operand;
use crate::contract::*;
use crate::num::*;
use crate::said::*;
use coral_graph_ir::plugin::text::same_text;
use coral_plan_ir::data::*;
use vstd::prelude::*;
use vstd::view::View as _;

verus! {

/// The two say the same operation.
// verus-lint: allow(no-new-open-spec): open to this crate alone, whose words build on it
pub open(crate) spec fn is_same(a: OpSaid, b: OpSaid) -> bool {
    a.does == b.does && a.name@ == b.name@ && a.words@ == b.words@ && a.len == b.len
}

/// What is the same operation has the same name and words.
pub(crate) proof fn lemma_is_op(
    a: OpSaid,
    b: OpSaid,
    does: OpDoes,
    name: &'static str,
    words: Seq<Option<Num>>,
)
    requires
        is_same(a, b),
        is_op(a, does, name, words),
    ensures
        is_op(b, does, name, words),
{
    reveal(is_op);
}

/// Whether the two say the same operation.
fn same_op(a: &OpSaid, b: &OpSaid) -> (r: bool)
    ensures
        r ==> is_same(*a, *b),
{
    let does = match (a.does, b.does) {
        (OpDoes::Compute, OpDoes::Compute) | (OpDoes::Gather, OpDoes::Gather) => true,
        (OpDoes::Store(m), OpDoes::Store(n)) => m == n,
        _ => false,
    };
    if !does || a.len != b.len || a.words.len() != b.words.len() || !same_text(a.name, b.name) {
        return false;
    }
    let mut i = 0;
    while i < a.words.len()
        invariant
            i <= a.words@.len() == b.words@.len(),
            forall|k: int| 0 <= k < i ==> a.words@[k] == b.words@[k],
        decreases a.words.len() - i,
    {
        if a.words[i] != b.words[i] {
            return false;
        }
        i += 1;
    }
    assert(a.words@ =~= b.words@);
    true
}

/// Whether the two work on the same.
fn same_operands(a: &Vec<OperandData>, b: &Vec<OperandData>) -> bool {
    if a.len() != b.len() {
        return false;
    }
    for i in 0..a.len() {
        if i >= b.len() || !is_operand(&a[i], &b[i]) {
            return false;
        }
    }
    true
}

/// The operation of a node that is `one` over `args`, if a text says it again. Two operations that
/// differ in what they work on alone are two.
pub(crate) fn twin_node(
    body: &Vec<BodyNodeData>,
    args: &Vec<OperandData>,
    ops: &Vec<OpSaid>,
    one: &OpSaid,
) -> Option<usize> {
    for k in 0..body.len() {
        let op = body[k].op;
        if op < ops.len() as u64 && same_op(one, &ops[op as usize]) && same_operands(
            &body[k].args,
            args,
        ) {
            return Some(op as usize);
        }
    }
    None
}

/// The operation of an earlier output that is a copy, as `one` says, of what the last one holds.
pub(crate) fn twin_copy(
    outputs: &Vec<OutputData>,
    copies: &Vec<Option<u64>>,
    ops: &Vec<OpSaid>,
    one: &OpSaid,
) -> Option<usize> {
    if outputs.len() == 0 {
        return None;
    }
    let last = &outputs[outputs.len() - 1].source;
    for k in 0..copies.len() {
        if let Some(op) = copies[k] {
            if k < outputs.len() && op < ops.len() as u64 && same_op(one, &ops[op as usize])
                && is_operand(&outputs[k].source, last) {
                return Some(op as usize);
            }
        }
    }
    None
}

/// The place of the operation `one`: `near`, if it stands there, or behind the others.
pub(crate) fn place_of_op(ops: &mut Vec<OpSaid>, one: OpSaid, near: Option<usize>) -> (at: usize)
    ensures
        at < final(ops)@.len(),
        is_same(one, final(ops)@[at as int]),
        stands_at(old(ops)@, at as nat, final(ops)@[at as int]),
        final(ops)@ == with_op(old(ops)@, at as nat, final(ops)@[at as int]),
{
    if let Some(at) = near {
        if at < ops.len() && same_op(&one, &ops[at]) {
            return at;
        }
    }
    let at = ops.len();
    ops.push(one);
    at
}

} // verus!
