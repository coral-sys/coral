//! **What is asked behind a node that is left out** (`crate::meaning::requests::none_left_out`),
//! for every contract and every run: nothing, in any row of its request. And where a plan's table
//! leaves out a drawn token alone, everything is asked behind nodes that are all right, just as
//! before that was said: such a token is left out only where it is not right. Which tables do is
//! shown where something else is left out, as in [`super::rounding`].
#[cfg(verus_keep_ghost)]
use super::requests::lemma_right_was_allowed;
#[cfg(verus_keep_ghost)]
use crate::meaning::{requests::*, unit::*};
#[cfg(verus_keep_ghost)]
use coral_plan_schema::data::RegisteredSpecWire;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Sem;
use vstd::prelude::*;

verus! {

/// **Behind a node that is left out nothing is said**, in any row of its request, also where the
/// program has the right value there by chance.
proof fn nothing_is_said_behind_a_node_that_is_left_out(
    sem: Sem,
    ops: Seq<RegisteredSpecWire>,
    k: KernelContract,
    ev: UnitEvent,
    (i, j): (int, int),
    (a, b): (int, int),
)
    requires
        rows_with(k, ev, i, j) && 0 <= a < b,
        !may_be_asked(sem, ops, k, ev, j, a),
    ensures
        !request_right(sem, ops, k, ev, i, b),
{
    if request_right(sem, ops, k, ev, i, b) {
        assert(none_left_out(sem, ops, k, ev, j, b)) by {
            reveal(request_right);
        }
        reveal(none_left_out);
    }
}

/// A node that is right and was asked is all of the first one.
pub(crate) proof fn lemma_one_node(
    sem: Sem,
    ops: Seq<RegisteredSpecWire>,
    k: KernelContract,
    ev: UnitEvent,
    i: int,
)
    requires
        node_right(sem, k, ev, i, 0) && may_be_asked(sem, ops, k, ev, i, 0),
    ensures
        nodes_right(sem, k, ev, i, 1) && none_left_out(sem, ops, k, ev, i, 1),
{
    reveal(nodes_right);
    reveal(none_left_out);
    assert forall|b: int| 0 <= b < 1 implies #[trigger] node_right(sem, k, ev, i, b) by {
        assert(b == 0);
    }
    assert forall|b: int| 0 <= b < 1 implies #[trigger] may_be_asked(sem, ops, k, ev, i, b) by {
        assert(b == 0);
    }
}

/// Of a request of one row it is enough that the row is right and nothing of it was left out.
pub(crate) proof fn lemma_one_row(
    sem: Sem,
    ops: Seq<RegisteredSpecWire>,
    k: KernelContract,
    ev: UnitEvent,
    i: int,
    n: int,
)
    requires
        nodes_right(sem, k, ev, i, n) && none_left_out(sem, ops, k, ev, i, n),
        forall|j: int| #[trigger] rows_with(k, ev, i, j) ==> j == i,
    ensures
        request_right(sem, ops, k, ev, i, n),
{
    reveal(request_right);
}

/// The table leaves out a drawn token alone, and only where the operator does not accept it: each
/// node is asked as the statement about that token asks it.
pub(crate) open spec fn leaves_out_draws_alone(
    sem: Sem,
    ops: Seq<RegisteredSpecWire>,
    k: KernelContract,
    ev: UnitEvent,
) -> bool {
    forall|i: int, b: int| #[trigger]
        may_be_asked(sem, ops, k, ev, i, b) == (token_draws(ops).contains(k.body[b].op)
            ==> choice_allowed(sem, k, ev, i, b))
}

/// **Behind right nodes all is asked as before**, with such a table: "the first `n` nodes of the
/// request are right and none was left out" is the same as "they are right".
pub(crate) proof fn behind_right_nodes_all_is_asked_as_before(
    sem: Sem,
    ops: Seq<RegisteredSpecWire>,
    k: KernelContract,
    ev: UnitEvent,
    i: int,
    n: int,
)
    requires
        leaves_out_draws_alone(sem, ops, k, ev),
    ensures
        request_right(sem, ops, k, ev, i, n) == (forall|j: int| #[trigger]
            rows_with(k, ev, i, j) ==> nodes_right(sem, k, ev, j, n)),
{
    reveal(request_right);
    assert forall|j: int| #[trigger] nodes_right(sem, k, ev, j, n) implies none_left_out(
        sem,
        ops,
        k,
        ev,
        j,
        n,
    ) by {
        reveal(none_left_out);
        assert forall|b: int| 0 <= b < n implies #[trigger] may_be_asked(sem, ops, k, ev, j, b) by {
            assert(node_right(sem, k, ev, j, b)) by {
                reveal(nodes_right);
            }
            lemma_right_was_allowed(sem, k, ev, j, b);
        }
    }
}

/// And so for the rows of the request before `i`, at the same node.
pub(crate) proof fn behind_right_rows_all_is_asked_as_before(
    sem: Sem,
    ops: Seq<RegisteredSpecWire>,
    k: KernelContract,
    ev: UnitEvent,
    i: int,
    b: int,
)
    requires
        leaves_out_draws_alone(sem, ops, k, ev),
    ensures
        earlier_right(sem, ops, k, ev, i, b) == (forall|h: int| #[trigger]
            rows_with(k, ev, i, h) && h < i ==> node_right(sem, k, ev, h, b)),
{
    reveal(earlier_right);
    assert forall|h: int| #[trigger] node_right(sem, k, ev, h, b) implies may_be_asked(
        sem,
        ops,
        k,
        ev,
        h,
        b,
    ) by {
        lemma_right_was_allowed(sem, k, ev, h, b);
    }
}

} // verus!
