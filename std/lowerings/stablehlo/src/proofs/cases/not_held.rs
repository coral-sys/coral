//! **A list that has the name has it, whatever operator stands behind it**
//! ([`crate::proofs::not_held`]): the lemma for names that a list has not cannot be used of such a
//! list, and what it would say of the rows is false there.
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    not_held::{name_mark, Marked},
    operators::{rows_are, stands_for},
};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::data::RegisteredSpec;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::{
    list::{Cons, Named},
    op::{attr_words, OpSpec},
};
#[cfg(verus_keep_ghost)]
use coral_op_shaped::{
    rms_scale::RmsScale,
    shaped::{one_tensor_each, Meaning, ShapedOp},
};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::{OperatorSemantics, Tensor};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::OpId;
use vstd::prelude::*;

verus! {

/// **An entry of that name, first in the list**: the list does not lack the name.
proof fn a_name_that_stands_first_is_not_lacking<A: Named, T: Marked>(id: Seq<char>)
    requires
        A::id() == id,
    ensures
        !Cons::<A, T>::lacks(name_mark(id)),
{
}

/// Nor does it with an entry of that name further on.
proof fn a_name_that_stands_later_is_not_lacking<A: Named, T: Marked>(id: Seq<char>)
    requires
        !T::lacks(name_mark(id)),
    ensures
        !Cons::<A, T>::lacks(name_mark(id)),
{
}

/// **A row of that name which is another operator is not the known one**: here one that has no
/// value on any input.
proof fn a_row_that_is_another_operator_is_refused(p: OperatorSemantics, ops: Seq<RegisteredSpec>)
    requires
        ops.len() == 1 && ops[0].id@ == "coral/rms-scale"@,
        attr_words(ops[0].attributes@) == seq![1nat, 1, 1, 1, 0],
        forall|op: OpId, ins: Seq<Seq<Tensor>>| #[trigger] (p.exact)(op, ins) is None,
    ensures
        !rows_are::<ShapedOp<RmsScale>>(p, ops),
{
    let words = seq![1nat, 1, 1, 1, 0];
    let ins = seq![seq![seq![1real]]];
    reveal(rows_are);
    reveal(stands_for);
    assert(one_tensor_each(ins)) by {
        reveal(one_tensor_each);
    }
    let takes = RmsScale::takes(words);
    assert(words[0] == 1 && words[1] == 1);
    assert(words[0] * words[1] == 1) by {
        vstd::arithmetic::mul::lemma_mul_basics(words[0] as int);
    }
    assert(takes =~= seq![1nat]);
    assert forall|i: int, m: int| 0 <= i < ins.len() && 0 <= m < ins[i].len() implies (
    #[trigger] ins[i][m]).len() == takes[i] by {
        assert(i == 0 && m == 0 && ins[0][0] == seq![1real]);
    }
    assert(<ShapedOp<RmsScale> as OpSpec>::exact(words, ins) is Some);
    let n: int = 0;
    let op = OpId(n as nat);
    assert((p.exact)(op, ins) is None);
    if rows_are::<ShapedOp<RmsScale>>(p, ops) {
        assert(ops[n].id@ == <ShapedOp<RmsScale> as Named>::id());
        assert(stands_for::<ShapedOp<RmsScale>>(p, op, attr_words(ops[n].attributes@)));
    }
}

} // verus!
