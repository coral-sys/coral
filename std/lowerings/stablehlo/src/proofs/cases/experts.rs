//! **A choice that draws no token has no excuse** (`crate::meaning::requests::may_be_asked`): what
//! the statement by requests refuses of a row's choice of experts, for every contract and every
//! run. A choice that the operator does not accept is refused at its node, whoever reads it; two
//! readers that follow two choices are refused, and so are two outputs that store two. And what the
//! operator does not accept: an expert twice, one past the last, a worse one for a better one.
#[cfg(verus_keep_ghost)]
use super::requests::a_wrong_node_is_refused;
#[cfg(verus_keep_ghost)]
use crate::meaning::{requests::*, unit::*};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::list::Named;
#[cfg(verus_keep_ghost)]
use coral_op_dense::experts::choice::*;
#[cfg(verus_keep_ghost)]
use coral_plan_schema::data::RegisteredSpecWire;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::{Sem, Tensor};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::OpId;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- What the statement refuses
/// **A choice that the operator does not accept is refused**, once what it chose from is right. No
/// reader is named and no output: it is so where the next unit alone reads the stored numbers.
/// With a guard at every node that chooses, such a choice would be an excuse for all that comes
/// after it.
proof fn a_choice_that_is_not_accepted_is_refused(
    sem: Sem,
    ops: Seq<RegisteredSpecWire>,
    k: KernelContract,
    ev: UnitEvent,
    i: int,
    b: int,
)
    requires
        0 <= i < item_count(entry(ev), ev.args, k) && rows_of_request_whole(sem, k, ev, i),
        0 <= b < k.body.len() && request_right(sem, ops, k, ev, i, b),
        earlier_right(sem, ops, k, ev, i, b) && node_defined(sem, k, ev, i, b),
        !token_draws(ops).contains(k.body[b].op) && !choice_allowed(sem, k, ev, i, b),
        !rounds_in_groups(ops).contains(k.body[b].op),
    ensures
        !items_right(sem, ops, k, ev),
{
    assert(!node_right(sem, k, ev, i, b)) by {
        reveal(choice_allowed);
    }
    a_wrong_node_is_refused(sem, ops, k, ev, i, b);
}

/// The same choice at an operator that draws a token is left out: the guard asks for the token.
proof fn a_token_that_is_not_accepted_is_left_out(
    sem: Sem,
    ops: Seq<RegisteredSpecWire>,
    k: KernelContract,
    ev: UnitEvent,
    i: int,
    b: int,
)
    requires
        token_draws(ops).contains(k.body[b].op) && !choice_allowed(sem, k, ev, i, b),
    ensures
        !may_be_asked(sem, ops, k, ev, i, b),
{
}

/// Each of the first `n` nodes has a value for the item, once those before it are right.
#[verifier::opaque]
spec fn each_has_a_value(sem: Sem, k: KernelContract, ev: UnitEvent, i: int, n: int) -> bool {
    forall|b: int|
        0 <= b < n && nodes_right(sem, k, ev, i, b) ==> #[trigger] node_defined(sem, k, ev, i, b)
}

/// The first `n` nodes draw no token and round in no groups.
#[verifier::opaque]
spec fn none_has_an_excuse(ops: Seq<RegisteredSpecWire>, k: KernelContract, n: int) -> bool {
    forall|b: int|
        0 <= b < n ==> !token_draws(ops).contains((#[trigger] k.body[b]).op) && !rounds_in_groups(
            ops,
        ).contains(k.body[b].op)
}

/// Node `b` is right where those before it are, if it draws no token, rounds in no groups
/// and has a value.
proof fn lemma_the_next_is_right(
    sem: Sem,
    ops: Seq<RegisteredSpecWire>,
    k: KernelContract,
    ev: UnitEvent,
    i: int,
    b: int,
)
    requires
        item_right(sem, ops, k, ev, i) && 0 <= b < k.body.len(),
        forall|j: int| #[trigger] rows_with(k, ev, i, j) ==> j == i,
        request_right(sem, ops, k, ev, i, b) && node_defined(sem, k, ev, i, b),
        !token_draws(ops).contains(k.body[b].op) && !rounds_in_groups(ops).contains(k.body[b].op),
    ensures
        node_right(sem, k, ev, i, b),
{
    assert(earlier_right(sem, ops, k, ev, i, b)) by {
        reveal(earlier_right);
    }
    assert(may_be_asked(sem, ops, k, ev, i, b));
    reveal(item_right);
}

/// Where a row is a request of its own, the request's nodes are right where the row's are.
proof fn lemma_one_more_right(
    sem: Sem,
    ops: Seq<RegisteredSpecWire>,
    k: KernelContract,
    ev: UnitEvent,
    i: int,
    n: int,
)
    requires
        forall|j: int| #[trigger] rows_with(k, ev, i, j) ==> j == i,
        0 < n ==> nodes_right(sem, k, ev, i, n - 1) && node_right(sem, k, ev, i, n - 1),
        none_left_out(sem, ops, k, ev, i, n),
    ensures
        nodes_right(sem, k, ev, i, n) && request_right(sem, ops, k, ev, i, n),
{
    reveal(nodes_right);
    reveal(request_right);
}

/// **Where no token is drawn and nothing is rounded so, nothing is left out**: every node of a row
/// that is a request of its own is right, those that choose and all that read them.
proof fn lemma_nothing_is_left_out(
    sem: Sem,
    ops: Seq<RegisteredSpecWire>,
    k: KernelContract,
    ev: UnitEvent,
    i: int,
    n: int,
)
    requires
        item_right(sem, ops, k, ev, i),
        forall|j: int| #[trigger] rows_with(k, ev, i, j) ==> j == i,
        0 <= n <= k.body.len(),
        none_has_an_excuse(ops, k, n) && each_has_a_value(sem, k, ev, i, n),
    ensures
        nodes_right(sem, k, ev, i, n) && none_left_out(sem, ops, k, ev, i, n),
        request_right(sem, ops, k, ev, i, n),
    decreases n,
{
    if n > 0 {
        let b = n - 1;
        assert(none_has_an_excuse(ops, k, b)) by {
            reveal(none_has_an_excuse);
        }
        assert(each_has_a_value(sem, k, ev, i, b)) by {
            reveal(each_has_a_value);
        }
        lemma_nothing_is_left_out(sem, ops, k, ev, i, b);
        assert(node_defined(sem, k, ev, i, b)) by {
            reveal(each_has_a_value);
        }
        assert(!token_draws(ops).contains(k.body[b].op) && !rounds_in_groups(ops).contains(
            k.body[b].op,
        )) by {
            reveal(none_has_an_excuse);
        }
        lemma_the_next_is_right(sem, ops, k, ev, i, b);
    }
    reveal(none_left_out);
    lemma_one_more_right(sem, ops, k, ev, i, n);
}

/// **The shares from one sort and the products from another are refused**: node `d` is right for
/// the choice `s` alone and node `e` for the choice `t` alone, and node `c` has one value. So
/// nobody can name one that serves both.
proof fn two_readers_of_two_choices_are_refused(
    (sem, ops): (Sem, Seq<RegisteredSpecWire>),
    k: KernelContract,
    ev: UnitEvent,
    i: int,
    (c, d, e): (int, int, int),
    (s, t): (Tensor, Tensor),
)
    requires
        forall|j: int| #[trigger] rows_with(k, ev, i, j) ==> j == i,
        none_has_an_excuse(ops, k, k.body.len() as int),
        each_has_a_value(sem, k, ev, i, k.body.len() as int),
        0 <= c < d < k.body.len() && c < e < k.body.len(),
        node_right(sem, k, ev, i, d) ==> ev.body_values[(i, c)] == s,
        node_right(sem, k, ev, i, e) ==> ev.body_values[(i, c)] == t,
        s != t,
    ensures
        !item_right(sem, ops, k, ev, i),
{
    if item_right(sem, ops, k, ev, i) {
        lemma_nothing_is_left_out(sem, ops, k, ev, i, k.body.len() as int);
        reveal(nodes_right);
        assert(node_right(sem, k, ev, i, d) && node_right(sem, k, ev, i, e));
    }
}

/// Output `o` holds no other value than `s` for the item.
#[verifier::opaque]
spec fn holds_only(
    sem: Sem,
    k: KernelContract,
    ev: UnitEvent,
    (i, o): (int, int),
    s: Tensor,
) -> bool {
    forall|vals: Seq<Tensor>| #[trigger]
        output_stored(sem.codecs, exit(ev), ev.args, k.outputs[o], i, vals) && vals.len() == 1
            ==> vals[0] == s
}

/// What the output holds is that value.
proof fn lemma_holds_that(
    sem: Sem,
    k: KernelContract,
    ev: UnitEvent,
    (i, o): (int, int),
    s: Tensor,
    vals: Seq<Tensor>,
)
    requires
        holds_only(sem, k, ev, (i, o), s) && vals.len() == 1,
        output_stored(sem.codecs, exit(ev), ev.args, k.outputs[o], i, vals),
    ensures
        vals[0] == s,
{
    reveal(holds_only);
}

/// An output that stores node `c` and holds one value alone has that node's.
proof fn lemma_only_value(
    sem: Sem,
    ops: Seq<RegisteredSpecWire>,
    k: KernelContract,
    ev: UnitEvent,
    i: int,
    (c, o): (nat, int),
    s: Tensor,
)
    requires
        forall|j: int| #[trigger] rows_with(k, ev, i, j) ==> j == i,
        none_has_an_excuse(ops, k, c as int + 1) && each_has_a_value(sem, k, ev, i, c as int + 1),
        c < k.body.len() && 0 <= o < k.outputs.len(),
        k.outputs[o].source == Operand::Body(c),
        holds_only(sem, k, ev, (i, o), s),
        item_right(sem, ops, k, ev, i),
    ensures
        ev.body_values[(i, c as int)] == s,
{
    let v = ev.body_values[(i, c as int)];
    let ins = item_inputs(sem.codecs, entry(ev), ev.args, k, i)->0;
    lemma_nothing_is_left_out(sem, ops, k, ev, i, c as int + 1);
    assert(output_asked(sem, ops, k, ev, i, o)) by {
        reveal(nodes_up_to);
        reveal(output_asked);
    }
    assert(operand_vals(k, ev, ins, i, k.outputs[o].source) =~= seq![v]);
    assert(output_stored(sem.codecs, exit(ev), ev.args, k.outputs[o], i, seq![v])) by {
        reveal(item_right);
        assert(k.outputs[o].source == Operand::Body(c));
    }
    lemma_holds_that(sem, k, ev, (i, o), s, seq![v]);
}

/// **Each chip its own choice is refused**: two outputs store node `c`, as two chips do, and hold
/// two values.
proof fn two_chips_with_two_choices_are_refused(
    (sem, ops): (Sem, Seq<RegisteredSpecWire>),
    k: KernelContract,
    ev: UnitEvent,
    i: int,
    (c, o, p): (nat, int, int),
    (s, t): (Tensor, Tensor),
)
    requires
        forall|j: int| #[trigger] rows_with(k, ev, i, j) ==> j == i,
        none_has_an_excuse(ops, k, c as int + 1) && each_has_a_value(sem, k, ev, i, c as int + 1),
        c < k.body.len() && 0 <= o < k.outputs.len() && 0 <= p < k.outputs.len(),
        k.outputs[o].source == Operand::Body(c) && k.outputs[p].source == Operand::Body(c),
        holds_only(sem, k, ev, (i, o), s) && holds_only(sem, k, ev, (i, p), t),
        s != t,
    ensures
        !item_right(sem, ops, k, ev, i),
{
    if item_right(sem, ops, k, ev, i) {
        lemma_only_value(sem, ops, k, ev, i, (c, o), s);
        lemma_only_value(sem, ops, k, ev, i, (c, p), t);
    }
}

// ---------------------------------------------------------------- What draws no token
/// **No table makes a choice of experts a drawn token.** The statement takes the table and no set
/// of operators, so nobody can hand it one that has this operator in it.
proof fn no_table_lets_a_choice_of_experts_draw(ops: Seq<RegisteredSpecWire>, n: nat)
    requires
        n < ops.len() && ops[n as int].id@ == <ExpertChoice as Named>::id(),
    ensures
        !token_draws(ops).contains(OpId(n)) && !rounds_in_groups(ops).contains(OpId(n)),
{
    reveal_strlit("coral/expert-choice");
    reveal_strlit("coral/sample");
    reveal_strlit("coral/quant-mx");
    reveal_strlit("coral/mx-codes");
    reveal_strlit("coral/mx-scales");
    reveal_strlit("coral/rounded-experts-and-product");
    assert("coral/expert-choice"@.len() == 19 && "coral/sample"@.len() == 12);
    assert("coral/quant-mx"@.len() == 14 && "coral/mx-codes"@.len() == 14);
    assert("coral/mx-scales"@.len() == 15 && "coral/rounded-experts-and-product"@.len() == 33);
}

/// Nor is an operator that the table does not have one that draws.
proof fn an_operator_past_the_table_draws_nothing(ops: Seq<RegisteredSpecWire>, n: nat)
    requires
        n >= ops.len(),
    ensures
        !token_draws(ops).contains(OpId(n)) && !rounds_in_groups(ops).contains(OpId(n)),
{
}

// ---------------------------------------------------------------- What the operator refuses
/// The scores, the groups and the numbers behind a choice that is accepted.
proof fn lemma_accepted(w: Seq<nat>, ins: Seq<Seq<Tensor>>, out: Tensor) -> (r: (
    Tensor,
    Seq<int>,
    Seq<int>,
))
    requires
        choice_accepts(w, ins, out),
    ensures
        best_experts(w, r.0, r.1, r.2) && close_scores(ranking(w, ins), r.0) && out == held(r.2),
{
    reveal(choice_accepts);
    choose|t: Tensor, kept: Seq<int>, ids: Seq<int>| #[trigger]
        best_experts(w, t, kept, ids) && close_scores(ranking(w, ins), t) && out == held(ids)
}

/// **An expert twice** is no choice.
proof fn an_expert_twice_is_not_accepted(
    w: Seq<nat>,
    ins: Seq<Seq<Tensor>>,
    out: Tensor,
    (a, b): (int, int),
)
    requires
        0 <= a < b < out.len() && out[a] == out[b],
    ensures
        !choice_accepts(w, ins, out),
{
    if choice_accepts(w, ins, out) {
        let (t, kept, ids) = lemma_accepted(w, ins, out);
        reveal(best_experts);
        reveal(distinct_below);
        assert(out[a] == ids[a] as real && out[b] == ids[b] as real);
        assert(ids[a] == ids[b]);
    }
}

/// **A number past the last expert** is no choice, and no more is one below 0.
proof fn an_expert_past_the_last_is_not_accepted(
    w: Seq<nat>,
    ins: Seq<Seq<Tensor>>,
    out: Tensor,
    a: int,
)
    requires
        0 <= a < out.len() && (out[a] >= w[0] as real || out[a] < 0real),
    ensures
        !choice_accepts(w, ins, out),
{
    if choice_accepts(w, ins, out) {
        let (t, kept, ids) = lemma_accepted(w, ins, out);
        reveal(best_experts);
        reveal(distinct_below);
        assert(out[a] == ids[a] as real && 0 <= ids[a] < w[0]);
    }
}

/// **A worse expert for a better one** is no choice, where the exact scores differ by more than
/// twice the slack and there are no groups: expert `e` is left out and scores more than the one
/// that was taken at place `a`.
proof fn a_worse_expert_is_not_accepted(
    w: Seq<nat>,
    ins: Seq<Seq<Tensor>>,
    out: Tensor,
    (a, taken, e): (int, int, int),
)
    requires
        w.len() == 5 && w[3] == 1 && w[4] == 1,
        0 <= a < out.len() && out[a] == taken as real,
        0 <= e < w[0] && forall|j: int| 0 <= j < out.len() ==> #[trigger] out[j] != e as real,
        ranking(w, ins).len() == w[0] && 0 <= taken < w[0],
        ranking(w, ins)[e] > ranking(w, ins)[taken] + 2real * choice_slack(),
    ensures
        !choice_accepts(w, ins, out),
{
    if choice_accepts(w, ins, out) {
        let (t, kept, ids) = lemma_accepted(w, ins, out);
        let size = group_size(w);
        reveal(best_experts);
        reveal(distinct_below);
        reveal(close_scores);
        assert(size == w[0]) by {
            assert(w[0] as int / 1 == w[0] as int);
        }
        assert(out[a] == ids[a] as real && ids[a] == taken);
        assert(kept[0] == 0 && kept.contains(0));
        assert(e / size as int == 0) by {
            vstd::arithmetic::div_mod::lemma_basic_div(e, size as int);
        }
        assert(!ids.contains(e)) by {
            if ids.contains(e) {
                let j = choose|j: int| 0 <= j < ids.len() && ids[j] == e;
                assert(out[j] == e as real);
            }
        }
        assert(t[ids[a]] >= t[e]);
        assert(ranking(w, ins)[e] - choice_slack() <= t[e]);
        assert(t[taken] <= ranking(w, ins)[taken] + choice_slack());
    }
}

} // verus!
