//! **What the statement by requests takes and what it refuses** ([`crate::meaning::requests`]), for
//! every contract and every run: a wrong node is refused whatever the other rows of the request
//! have, a row without a number is no one's fault, and where every row was given numbers nothing is
//! left out.
#[cfg(verus_keep_ghost)]
use crate::meaning::{requests::*, unit::*};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::item_isolation::item_takes_from;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Sem;
#[cfg(verus_keep_ghost)]
use coral_plan_schema::data::RegisteredSpecWire;
use vstd::prelude::*;

verus! {

/// **A text that is wrong is refused at the first node that is wrong**, whatever the other rows of
/// the request have there: also one that is wrong for all of them, and one whose mask lets a later
/// row in, where that row has numbers.
pub(crate) proof fn a_wrong_node_is_refused(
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
        // The rows before it are right there; the first of a request has none.
        earlier_right(sem, ops, k, ev, i, b),
        node_defined(sem, k, ev, i, b) && may_be_asked(sem, ops, k, ev, i, b),
        !node_right(sem, k, ev, i, b),
    ensures
        !items_right(sem, ops, k, ev),
{
    if items_right(sem, ops, k, ev) {
        assert(item_right(sem, ops, k, ev, i)) by {
            reveal(items_right);
        }
        reveal(item_right);
        assert(node_right(sem, k, ev, i, b));
    }
}

/// A node that is right is no draw that the guard leaves out: the operator accepts what it has.
pub(crate) proof fn lemma_right_was_allowed(
    sem: Sem,
    k: KernelContract,
    ev: UnitEvent,
    i: int,
    b: int,
)
    requires
        node_right(sem, k, ev, i, b),
    ensures
        choice_allowed(sem, k, ev, i, b),
{
    reveal(choice_allowed);
}

/// **A token that is drawn and that the operator does not accept is refused**, unless its row has a
/// temperature above 0 and below 2^-126.
proof fn a_wrong_draw_is_refused(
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
        earlier_right(sem, ops, k, ev, i, b) && chooses(sem, k, ev, i, b),
        !rounds_in_groups(ops).contains(k.body[b].op),
        ({
            let ins = body_ins(k, ev, item_inputs(sem.codecs, entry(ev), ev.args, k, i)->0, i, b);
            &&& !has_tiny_temperature(ins)
            &&& !(sem.policy.rel)(k.body[b].op, ins, ev.body_values[(i, b)])
        }),
    ensures
        !items_right(sem, ops, k, ev),
{
    assert(node_defined(sem, k, ev, i, b)) by {
        reveal(chooses);
    }
    assert(choice_allowed(sem, k, ev, i, b)) by {
        reveal(choice_allowed);
    }
    assert(!node_right(sem, k, ev, i, b)) by {
        reveal(node_right);
    }
    a_wrong_node_is_refused(sem, ops, k, ev, i, b);
}

/// **An output that is wrong is refused once its own source is right**, whatever the item does
/// later: a key stored wrong, in a row whose draw is not allowed at a later node `d`.
proof fn a_wrong_output_is_refused_whatever_is_drawn(
    sem: Sem,
    ops: Seq<RegisteredSpecWire>,
    k: KernelContract,
    ev: UnitEvent,
    i: int,
    o: int,
    d: int,
)
    requires
        0 <= i < item_count(entry(ev), ev.args, k) && rows_of_request_whole(sem, k, ev, i),
        0 <= o < k.outputs.len() && request_right(
            sem,
            ops,
            k,
            ev,
            i,
            nodes_up_to(k.outputs[o].source),
        ),
        nodes_up_to(k.outputs[o].source) <= d < k.body.len() && !choice_allowed(sem, k, ev, i, d),
        !output_stored(
            sem.codecs,
            exit(ev),
            ev.args,
            k.outputs[o],
            i,
            operand_vals(
                k,
                ev,
                item_inputs(sem.codecs, entry(ev), ev.args, k, i)->0,
                i,
                k.outputs[o].source,
            ),
        ),
    ensures
        !items_right(sem, ops, k, ev),
{
    if items_right(sem, ops, k, ev) {
        assert(item_right(sem, ops, k, ev, i)) by {
            reveal(items_right);
        }
        assert(output_asked(sem, ops, k, ev, i, o)) by {
            reveal(output_asked);
        }
        reveal(item_right);
        assert(k.outputs[o] == k.outputs[o]);
    }
}

/// **Nobody can name another token than the run stored**: where node `b` chooses and an output
/// stores it, values that have another number there are refused, also where the operator refuses
/// the token that they name.
proof fn another_token_than_the_stored_one_is_refused(
    sem: Sem,
    ops: Seq<RegisteredSpecWire>,
    k: KernelContract,
    ev: UnitEvent,
    i: int,
    (o, b): (int, nat),
)
    requires
        0 <= i < item_count(entry(ev), ev.args, k) && rows_of_request_whole(sem, k, ev, i),
        0 <= o < k.outputs.len() && k.outputs[o].source == Operand::Body(b) && b < k.body.len(),
        request_right(sem, ops, k, ev, i, b as int) && chooses(sem, k, ev, i, b as int),
        !choice_allowed(sem, k, ev, i, b as int),
        !output_stored(
            sem.codecs,
            exit(ev),
            ev.args,
            k.outputs[o],
            i,
            seq![ev.body_values[(i, b as int)]],
        ),
    ensures
        !items_right(sem, ops, k, ev),
{
    if items_right(sem, ops, k, ev) {
        assert(item_right(sem, ops, k, ev, i)) by {
            reveal(items_right);
        }
        assert(output_asked(sem, ops, k, ev, i, o)) by {
            reveal(output_asked);
        }
        reveal(item_right);
        assert(k.outputs[o] == k.outputs[o]);
    }
}

/// **Nor the token with more behind it**, which the operator would refuse for its length alone.
proof fn a_longer_value_than_the_contracts_is_refused(
    sem: Sem,
    ops: Seq<RegisteredSpecWire>,
    k: KernelContract,
    ev: UnitEvent,
    i: int,
    b: int,
)
    requires
        0 <= i < item_count(entry(ev), ev.args, k) && rows_of_request_whole(sem, k, ev, i),
        0 <= b < k.body.len() && request_right(sem, ops, k, ev, i, b) && chooses(sem, k, ev, i, b),
        body_len(entry(ev), ev.args, k, i, b) != Some(ev.body_values[(i, b)].len() as int),
    ensures
        !items_right(sem, ops, k, ev),
{
    if items_right(sem, ops, k, ev) {
        assert(item_right(sem, ops, k, ev, i)) by {
            reveal(items_right);
        }
        reveal(item_right);
        assert(has_its_length(k, ev, i, b));
        reveal(has_its_length);
    }
}

/// **Where a row of the request was given something that is no number, nothing is said** of the
/// others, so also not of a mask that lets that row in: the corner that a pinned attention leaves.
///
/// What a chip gave such a row in tests stands at the head of [`crate::meaning::requests`].
proof fn a_request_with_a_row_without_numbers_is_left_out(
    sem: Sem,
    k: KernelContract,
    ev: UnitEvent,
    i: int,
    j: int,
)
    requires
        rows_with(k, ev, i, j),
        item_inputs(sem.codecs, entry(ev), ev.args, k, j) is None,
    ensures
        !rows_of_request_whole(sem, k, ev, i),
{
    reveal(rows_of_request_whole);
}

/// **It is no empty statement**: where every item of the step has numbers for its inputs, and for
/// the places that it still lists before a window, it speaks of every item.
proof fn a_run_with_numbers_leaves_nothing_out(sem: Sem, k: KernelContract, ev: UnitEvent, i: int)
    requires
        0 <= i < item_count(entry(ev), ev.args, k),
        forall|j: int|
            0 <= j < item_count(entry(ev), ev.args, k) ==> #[trigger] mirrors_agree(
                sem.codecs,
                k,
                ev,
                j,
            ) && item_inputs(sem.codecs, entry(ev), ev.args, k, j) is Some && numbers_before_first(
                sem.codecs,
                k,
                ev,
                j,
            ),
    ensures
        rows_of_request_whole(sem, k, ev, i),
{
    reveal(rows_of_request_whole);
    assert forall|j: int| #[trigger] rows_with(k, ev, i, j) implies item_inputs(
        sem.codecs,
        entry(ev),
        ev.args,
        k,
        j,
    ) is Some && mirrors_agree(sem.codecs, k, ev, j) && numbers_before_first(
        sem.codecs,
        k,
        ev,
        j,
    ) by {
        lemma_rows_are_of_the_step(k, ev, i, j);
        assert(mirrors_agree(sem.codecs, k, ev, j));
    }
}

/// **The rows of a request are items of the step**, so no row that is not there can take a request
/// out of the statement.
pub(crate) proof fn lemma_rows_are_of_the_step(k: KernelContract, ev: UnitEvent, i: int, j: int)
    requires
        0 <= i < item_count(entry(ev), ev.args, k) && rows_with(k, ev, i, j),
    ensures
        0 <= j < item_count(entry(ev), ev.args, k),
{
    let all = ISet::new(|x: int| 0 <= x < item_count(entry(ev), ev.args, k));
    assert(holds_together(k, ev, all)) by {
        reveal(holds_together);
        reveal(takes_from);
        reveal(item_takes_from);
    }
    reveal(rows_with);
    assert(all.contains(i));
}

/// **An item alone is its own request**, so of a unit whose items take nothing from each other the
/// statement asks of each item what `items_right` asks.
pub(crate) proof fn an_item_alone_is_its_request(k: KernelContract, ev: UnitEvent, i: int, j: int)
    requires
        forall|a: int, h: int| !#[trigger] takes_from(k, ev, a, h),
    ensures
        rows_with(k, ev, i, j) <==> i == j,
{
    reveal(rows_with);
    let own = ISet::new(|x: int| x == i);
    assert(holds_together(k, ev, own)) by {
        reveal(holds_together);
    }
    assert(own.contains(i));
}

/// **Two rows of one request have the same request**: it is no matter which of them is asked.
pub(crate) proof fn two_rows_have_one_request(
    k: KernelContract,
    ev: UnitEvent,
    i: int,
    j: int,
    x: int,
)
    requires
        rows_with(k, ev, i, j),
    ensures
        rows_with(k, ev, j, x) <==> rows_with(k, ev, i, x),
        rows_with(k, ev, j, i),
{
    reveal(rows_with);
    assert forall|s: ISet<int>| #[trigger] holds_together(k, ev, s) implies (s.contains(i)
        <==> s.contains(j)) by {
        // The rest holds together too, so a set with `j` and without `i` cannot be.
        let rest = ISet::new(|y: int| !s.contains(y));
        assert(holds_together(k, ev, rest)) by {
            reveal(holds_together);
        }
        if !s.contains(i) {
            assert(rest.contains(i));
        }
    }
}

} // verus!
