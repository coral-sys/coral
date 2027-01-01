//! **What a rounding in groups is excused of** (`crate::meaning::requests::rounding_asked`), for
//! every contract and every run: a row with a number of 2^128 is not asked, one whose largest is
//! 2^127 is, and a wrong rounding there is refused. The row is the operand that the operator
//! rounds: a number of 2^128 in a weight of V4's experts excuses nothing. A program that makes the
//! large number by a fault of its own is refused at the fault. A large number of one request
//! excuses nothing of another. And where the plan's table has none of the four operators, the
//! statement asks what it asked before they were named.
#[cfg(verus_keep_ghost)]
use super::{left_out::leaves_out_draws_alone, requests::a_wrong_node_is_refused};
#[cfg(verus_keep_ghost)]
use crate::meaning::{requests::*, unit::*};
#[cfg(verus_keep_ghost)]
use coral_plan_schema::data::RegisteredSpecWire;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::{Sem, Tensor};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::OpId;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::power2::{lemma2_to64, lemma2_to64_rest, lemma_pow2_adds, pow2};
use vstd::prelude::*;

verus! {

/// The limit is 2^128, and 2^127 is inside.
proof fn the_limit_is_two_to_the_128()
    ensures
        pow2(128) == 340282366920938463463374607431768211456,
        past_all_floats(pow2(128) as real) && past_all_floats(-(pow2(128) as real)),
        !past_all_floats(pow2(127) as real) && !past_all_floats(-(pow2(127) as real)),
{
    lemma2_to64();
    lemma2_to64_rest();
    lemma_pow2_adds(64, 64);
    lemma_pow2_adds(63, 64);
}

/// What the node takes, by the values of the nodes before it.
spec fn taken(sem: Sem, k: KernelContract, ev: UnitEvent, i: int, b: int) -> Seq<Seq<Tensor>> {
    body_ins(k, ev, item_inputs(sem.codecs, entry(ev), ev.args, k, i)->0, i, b)
}

/// The first operand of the node is one row, and `x` is it.
spec fn takes_row(
    sem: Sem,
    k: KernelContract,
    ev: UnitEvent,
    (i, b): (int, int),
    x: Tensor,
) -> bool {
    taken(sem, k, ev, i, b).len() >= 1 && taken(sem, k, ev, i, b)[0] == seq![x]
}

/// The four operators, and that each rounds its first operand. No other id has one, a draw's among
/// them.
proof fn each_rounds_its_first_operand(id: Seq<char>)
    ensures
        rounded_operand("coral/quant-mx"@) == Some(0int),
        rounded_operand("coral/mx-codes"@) == Some(0int),
        rounded_operand("coral/mx-scales"@) == Some(0int),
        rounded_operand("coral/rounded-experts-and-product"@) == Some(0int),
        rounded_operand("coral/sample"@) is None,
        rounded_operand(id) is Some ==> rounded_operand(id) == Some(0int),
{
    reveal_strlit("coral/sample");
    reveal_strlit("coral/quant-mx");
    reveal_strlit("coral/mx-codes");
    reveal_strlit("coral/mx-scales");
    reveal_strlit("coral/rounded-experts-and-product");
    assert("coral/sample"@.len() == 12 && "coral/quant-mx"@.len() == 14);
    assert("coral/mx-codes"@.len() == 14 && "coral/mx-scales"@.len() == 15);
    assert("coral/rounded-experts-and-product"@.len() == 33);
}

/// No row of the table is both a draw and a rounding.
proof fn no_operator_is_both(ops: Seq<RegisteredSpecWire>, op: OpId)
    ensures
        !(token_draws(ops).contains(op) && rounds_in_groups(ops).contains(op)),
{
    each_rounds_its_first_operand("coral/sample"@);
}

/// **A row with 2^128 in it, or its negative, is not asked.**
proof fn a_row_with_two_to_the_128_is_not_asked(
    sem: Sem,
    ops: Seq<RegisteredSpecWire>,
    k: KernelContract,
    ev: UnitEvent,
    (i, b): (int, int),
    x: Tensor,
    e: int,
)
    requires
        rounds_in_groups(ops).contains(k.body[b].op) && takes_row(sem, k, ev, (i, b), x),
        0 <= e < x.len() && (x[e] == pow2(128) as real || x[e] == -(pow2(128) as real)),
    ensures
        !may_be_asked(sem, ops, k, ev, i, b),
{
    the_limit_is_two_to_the_128();
    each_rounds_its_first_operand(ops[k.body[b].op.0 as int].id@);
    let row = taken(sem, k, ev, i, b)[0];
    assert(row[0] == x && past_all_floats(row[0][e]));
    reveal(rounding_asked);
}

/// **A row whose numbers go to 2^127 is asked**, whatever the others are.
proof fn a_row_with_two_to_the_127_is_asked(
    sem: Sem,
    ops: Seq<RegisteredSpecWire>,
    k: KernelContract,
    ev: UnitEvent,
    (i, b): (int, int),
    x: Tensor,
)
    requires
        rounds_in_groups(ops).contains(k.body[b].op) && takes_row(sem, k, ev, (i, b), x),
        forall|e: int|
            0 <= e < x.len() ==> -(pow2(127) as real) <= #[trigger] x[e] <= pow2(127) as real,
    ensures
        may_be_asked(sem, ops, k, ev, i, b),
{
    the_limit_is_two_to_the_128();
    no_operator_is_both(ops, k.body[b].op);
    each_rounds_its_first_operand(ops[k.body[b].op.0 as int].id@);
    let row = taken(sem, k, ev, i, b)[0];
    assert(row[0] == x);
    assert forall|e: int| 0 <= e < row[0].len() implies !#[trigger] past_all_floats(row[0][e]) by {
        assert(-(pow2(127) as real) <= x[e] <= pow2(127) as real);
    }
    reveal(rounding_asked);
}

/// **2^128 in another operand excuses nothing**: a weight, a share or the shared expert's row of
/// V4's experts, whose first operand has no such number. So a wrong sum of the experts is refused.
proof fn a_large_number_in_another_operand_is_no_excuse(
    sem: Sem,
    ops: Seq<RegisteredSpecWire>,
    k: KernelContract,
    ev: UnitEvent,
    (i, b): (int, int),
    x: Tensor,
    a: int,
)
    requires
        0 <= i < item_count(entry(ev), ev.args, k) && rows_of_request_whole(sem, k, ev, i),
        0 <= b < k.body.len() && request_right(sem, ops, k, ev, i, b),
        earlier_right(sem, ops, k, ev, i, b) && node_defined(sem, k, ev, i, b),
        k.body[b].op.0 < ops.len(),
        ops[k.body[b].op.0 as int].id@ == "coral/rounded-experts-and-product"@,
        taken(sem, k, ev, i, b).len() == 9 && takes_row(sem, k, ev, (i, b), x),
        1 <= a < 9 && has_number_past_all_floats(taken(sem, k, ev, i, b)[a]),
        forall|e: int|
            0 <= e < x.len() ==> -(pow2(127) as real) <= #[trigger] x[e] <= pow2(127) as real,
        !node_right(sem, k, ev, i, b),
    ensures
        may_be_asked(sem, ops, k, ev, i, b) && !items_right(sem, ops, k, ev),
{
    each_rounds_its_first_operand(ops[k.body[b].op.0 as int].id@);
    a_row_with_two_to_the_127_is_asked(sem, ops, k, ev, (i, b), x);
    a_wrong_node_is_refused(sem, ops, k, ev, i, b);
}

/// **And a wrong rounding there is refused.**
proof fn a_wrong_rounding_is_refused(
    sem: Sem,
    ops: Seq<RegisteredSpecWire>,
    k: KernelContract,
    ev: UnitEvent,
    (i, b): (int, int),
    x: Tensor,
)
    requires
        0 <= i < item_count(entry(ev), ev.args, k) && rows_of_request_whole(sem, k, ev, i),
        0 <= b < k.body.len() && request_right(sem, ops, k, ev, i, b),
        earlier_right(sem, ops, k, ev, i, b) && node_defined(sem, k, ev, i, b),
        rounds_in_groups(ops).contains(k.body[b].op) && takes_row(sem, k, ev, (i, b), x),
        forall|e: int|
            0 <= e < x.len() ==> -(pow2(127) as real) <= #[trigger] x[e] <= pow2(127) as real,
        !node_right(sem, k, ev, i, b),
    ensures
        !items_right(sem, ops, k, ev),
{
    a_row_with_two_to_the_127_is_asked(sem, ops, k, ev, (i, b), x);
    a_wrong_node_is_refused(sem, ops, k, ev, i, b);
}

/// **A fault before it is no excuse**: node `a` is wrong and makes the number that node `b` then
/// rounds. The run is refused at `a`, though `b` would not be asked.
proof fn a_large_number_made_by_a_fault_is_refused(
    sem: Sem,
    ops: Seq<RegisteredSpecWire>,
    k: KernelContract,
    ev: UnitEvent,
    i: int,
    (a, b): (int, int),
)
    requires
        0 <= i < item_count(entry(ev), ev.args, k) && rows_of_request_whole(sem, k, ev, i),
        0 <= a < b < k.body.len() && request_right(sem, ops, k, ev, i, a),
        earlier_right(sem, ops, k, ev, i, a) && node_defined(sem, k, ev, i, a),
        may_be_asked(sem, ops, k, ev, i, a) && !node_right(sem, k, ev, i, a),
        !may_be_asked(sem, ops, k, ev, i, b),
    ensures
        !items_right(sem, ops, k, ev),
{
    a_wrong_node_is_refused(sem, ops, k, ev, i, a);
}

/// **A large number of another request excuses nothing**: row `h` is of no request of `i`'s, and
/// its rounding at node `b` is not asked. Node `d` behind it is wrong for `i`, and the run is
/// refused. What `h` has stands in the premises to be seen; the proof takes nothing from it.
proof fn a_large_number_of_another_request_is_no_excuse(
    sem: Sem,
    ops: Seq<RegisteredSpecWire>,
    k: KernelContract,
    ev: UnitEvent,
    (i, h): (int, int),
    (b, d): (int, int),
)
    requires
        0 <= i < item_count(entry(ev), ev.args, k) && rows_of_request_whole(sem, k, ev, i),
        !rows_with(k, ev, i, h) && !may_be_asked(sem, ops, k, ev, h, b),
        0 <= b < d < k.body.len(),
        forall|j: int| #[trigger]
            rows_with(k, ev, i, j) ==> nodes_right(sem, k, ev, j, d) && none_left_out(
                sem,
                ops,
                k,
                ev,
                j,
                d,
            ),
        earlier_right(sem, ops, k, ev, i, d) && node_defined(sem, k, ev, i, d),
        may_be_asked(sem, ops, k, ev, i, d) && !node_right(sem, k, ev, i, d),
    ensures
        !items_right(sem, ops, k, ev),
{
    assert(request_right(sem, ops, k, ev, i, d)) by {
        reveal(request_right);
    }
    a_wrong_node_is_refused(sem, ops, k, ev, i, d);
}

/// **What excuses is the exact number.** `item_right` asks or excuses node `b` only where the nodes
/// before it are right over the exact numbers (its line `request_right`), and there each node `a`
/// before it has the one value that its operator has.
proof fn the_excuse_is_of_exact_values(
    sem: Sem,
    ops: Seq<RegisteredSpecWire>,
    k: KernelContract,
    ev: UnitEvent,
    i: int,
    (a, b): (int, int),
    t: Tensor,
)
    requires
        request_right(exactly(sem), ops, k, ev, i, b) && 0 <= a < b,
        (sem.policy.exact)(k.body[a].op, taken(exactly(sem), k, ev, i, a)) == Some(t),
    ensures
        ev.body_values[(i, a)] == t,
{
    assert(rows_with(k, ev, i, i)) by {
        reveal(rows_with);
    }
    assert(nodes_right(exactly(sem), k, ev, i, b)) by {
        reveal(request_right);
    }
    reveal(nodes_right);
    assert(node_right(exactly(sem), k, ev, i, a));
    reveal(node_right);
}

/// The reading of `sem` over the exact numbers, as `numbers_right` takes it.
spec fn exactly(sem: Sem) -> Sem {
    Sem { policy: exact_policy(sem.policy), codecs: sem.codecs }
}

/// **Where the table has none of the four, nothing changes**: a drawn token alone is left out, and
/// so all that stands behind right nodes is asked as before too
/// (`behind_right_nodes_all_is_asked_as_before`). `names_no_rounding` of
/// `crate::checked::roundings` reads it off a table, and a test asks it of the tables that Llama's,
/// Qwen's and Gemma's plans have.
proof fn a_table_without_them_leaves_out_draws_alone(
    sem: Sem,
    ops: Seq<RegisteredSpecWire>,
    k: KernelContract,
    ev: UnitEvent,
)
    requires
        forall|n: int| 0 <= n < ops.len() ==> rounded_operand((#[trigger] ops[n]).id@) is None,
    ensures
        leaves_out_draws_alone(sem, ops, k, ev),
{
    assert forall|i: int, b: int| #[trigger]
        may_be_asked(sem, ops, k, ev, i, b) == (token_draws(ops).contains(k.body[b].op)
            ==> choice_allowed(sem, k, ev, i, b)) by {
        assert(!rounds_in_groups(ops).contains(k.body[b].op));
    }
}

} // verus!
