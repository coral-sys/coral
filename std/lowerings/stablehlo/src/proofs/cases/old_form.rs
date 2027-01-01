//! **The statement by requests gives the simpler one, item by item** (`numbers_before`), for a unit
//! whose items take nothing from each other and in which no node chooses or rounds in groups. What
//! is said of a program by the simpler one is true of each such unit. Of a unit that draws a token
//! it is another promise: the simpler one asks that the drawn token is one that the operator
//! accepts, and the statement by requests has a guard in that place (`choice_allowed`).
//!
//! The statement by requests asks more: it speaks also of an item that stored something that is no
//! number, and asks each output by its own source. So the simpler one does not give it.
#[cfg(verus_keep_ghost)]
use super::requests::{an_item_alone_is_its_request, lemma_right_was_allowed};
#[cfg(verus_keep_ghost)]
use crate::meaning::{border::*, requests::*, unit::*};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::item_isolation::item_takes_from;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::{Sem, Tensor};
#[cfg(verus_keep_ghost)]
use coral_plan_schema::data::RegisteredSpecWire;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The simpler form
/// Item `i` had numbers for inputs and is right in each node, and so is each item that it takes
/// from.
#[verifier::opaque]
spec fn chain_right(sem: Sem, k: KernelContract, ev: UnitEvent, i: int) -> bool
    decreases i,
{
    &&& i >= 0 && item_inputs(sem.codecs, entry(ev), ev.args, k, i) is Some
    &&& nodes_right(sem, k, ev, i, k.body.len() as int)
    &&& forall|h: int| #[trigger]
        takes_from(k, ev, i, h) ==> 0 <= h < i && (h < i && h >= 0 ==> chain_right(sem, k, ev, h))
}

/// Every item that item `i` takes from is right.
#[verifier::opaque]
spec fn sources_right(sem: Sem, k: KernelContract, ev: UnitEvent, i: int) -> bool {
    forall|h: int| #[trigger] takes_from(k, ev, i, h) ==> chain_right(sem, k, ev, h)
}

/// Item `i` is right as far as its operators have values: each node is, whose operator has a value
/// and before which all are; and if all are, the outputs hold their sources.
#[verifier::opaque]
spec fn item_before(sem: Sem, k: KernelContract, ev: UnitEvent, i: int) -> bool {
    let ins = item_inputs(sem.codecs, entry(ev), ev.args, k, i)->0;
    &&& forall|b: int|
        0 <= b < k.body.len() && nodes_right(sem, k, ev, i, b) && node_defined(sem, k, ev, i, b)
            ==> #[trigger] node_right(sem, k, ev, i, b)
    &&& nodes_right(sem, k, ev, i, k.body.len() as int) ==> forall|o: int|
        0 <= o < k.outputs.len() ==> output_stored(
            sem.codecs,
            exit(ev),
            ev.args,
            #[trigger] k.outputs[o],
            i,
            operand_vals(k, ev, ins, i, k.outputs[o].source),
        )
}

/// Each item of the unit that did not fault is right.
#[verifier::opaque]
spec fn items_before(sem: Sem, k: KernelContract, ev: UnitEvent) -> bool {
    forall|i: int|
        0 <= i < item_count(entry(ev), ev.args, k) && !item_faulted(sem.codecs, k, ev, i)
            && mirrors_agree(sem.codecs, k, ev, i) && sources_right(sem, k, ev, i)
            ==> #[trigger] item_before(sem, k, ev, i)
}

/// **The numbers, by the simpler form**: if they came out as the exact reals, there are values
/// of the body nodes for which each item that did not fault is right.
#[verifier::opaque]
spec fn numbers_before(p: Program, k: KernelContract, sem: Sem, rd: ByteReading) -> bool {
    let exact = Sem { policy: exact_policy(sem.policy), codecs: sem.codecs };
    forall|args: Args, m0: Mem, m1: Mem|
        launched(p, k, args, m0) && #[trigger] ran(p, rd, launch_of(k), args, m0, m1, true) && ran(
            p,
            rd,
            launch_of(k),
            args,
            m0,
            m1,
            false,
        ) ==> exists|values: IMap<(int, int), Tensor>| #[trigger]
            items_before(exact, k, unit_of(p, k, args, m0, m1, values))
}

// ---------------------------------------------------------------- What such a unit is
/// Its operands are ports and nodes of the item itself, and its outputs name nodes that it has.
spec fn items_stand_alone(k: KernelContract) -> bool {
    &&& forall|b: int, a: int|
        0 <= b < k.body.len() && 0 <= a < k.body[b].args.len() ==> (
        #[trigger] k.body[b].args[a]) is Input || k.body[b].args[a] is Body
    &&& forall|o: int|
        0 <= o < k.outputs.len() ==> nodes_up_to((#[trigger] k.outputs[o]).source) <= k.body.len()
}

/// No operator of it accepts a value where it has no exact one.
spec fn nothing_is_chosen(sem: Sem, k: KernelContract) -> bool {
    forall|b: int, ins: Seq<Seq<Tensor>>, t: Tensor|
        0 <= b < k.body.len() && #[trigger] (sem.policy.rel)(k.body[b].op, ins, t) ==> (
        sem.policy.exact)(k.body[b].op, ins) is Some
}

/// None of its nodes rounds in groups.
spec fn nothing_is_rounded_so(ops: Seq<RegisteredSpecWire>, k: KernelContract) -> bool {
    forall|b: int|
        0 <= b < k.body.len() ==> !rounds_in_groups(ops).contains((#[trigger] k.body[b]).op)
}

/// Such an item takes from no other, so it is its own request.
proof fn lemma_alone(k: KernelContract, ev: UnitEvent, i: int)
    requires
        items_stand_alone(k),
    ensures
        forall|j: int| #[trigger] rows_with(k, ev, i, j) ==> j == i,
{
    assert forall|a: int, h: int| !#[trigger] takes_from(k, ev, a, h) by {
        reveal(takes_from);
        reveal(item_takes_from);
    }
    assert forall|j: int| #[trigger] rows_with(k, ev, i, j) implies j == i by {
        an_item_alone_is_its_request(k, ev, i, j);
    }
}

/// One item: what the statement by requests says of it is all that the simpler one says.
proof fn lemma_item(
    sem: Sem,
    ops: Seq<RegisteredSpecWire>,
    k: KernelContract,
    ev: UnitEvent,
    i: int,
)
    requires
        items_stand_alone(k),
        0 <= i < item_count(entry(ev), ev.args, k) && items_right(sem, ops, k, ev),
        !item_faulted(sem.codecs, k, ev, i) && mirrors_agree(sem.codecs, k, ev, i),
        forall|b: int|
            0 <= b < k.body.len() && node_defined(sem, k, ev, i, b) ==> #[trigger] choice_allowed(
                sem,
                k,
                ev,
                i,
                b,
            ),
        nothing_is_rounded_so(ops, k),
    ensures
        item_before(sem, k, ev, i),
{
    lemma_alone(k, ev, i);
    assert(item_right(sem, ops, k, ev, i)) by {
        reveal(items_right);
        assert(rows_of_request_whole(sem, k, ev, i)) by {
            reveal(rows_of_request_whole);
            lemma_nothing_asked_where_none_goes_on(sem.codecs, k, ev, i);
        }
    }
    assert forall|n: int| #[trigger]
        nodes_right(sem, k, ev, i, n) && n <= k.body.len() implies request_right(
        sem,
        ops,
        k,
        ev,
        i,
        n,
    ) by {
        assert(none_left_out(sem, ops, k, ev, i, n)) by {
            reveal(none_left_out);
            assert forall|b: int| 0 <= b < n implies #[trigger] may_be_asked(
                sem,
                ops,
                k,
                ev,
                i,
                b,
            ) by {
                assert(node_right(sem, k, ev, i, b)) by {
                    reveal(nodes_right);
                }
                lemma_right_was_allowed(sem, k, ev, i, b);
            }
        }
        reveal(request_right);
    }
    assert forall|b: int| #[trigger] earlier_right(sem, ops, k, ev, i, b) by {
        reveal(earlier_right);
    }
    reveal(item_right);
    let ins = item_inputs(sem.codecs, entry(ev), ev.args, k, i)->0;
    assert forall|b: int|
        0 <= b < k.body.len() && nodes_right(sem, k, ev, i, b) && node_defined(
            sem,
            k,
            ev,
            i,
            b,
        ) implies #[trigger] node_right(sem, k, ev, i, b) by {
        assert(earlier_right(sem, ops, k, ev, i, b) && choice_allowed(sem, k, ev, i, b));
    }
    if nodes_right(sem, k, ev, i, k.body.len() as int) {
        assert forall|o: int| 0 <= o < k.outputs.len() implies output_stored(
            sem.codecs,
            exit(ev),
            ev.args,
            #[trigger] k.outputs[o],
            i,
            operand_vals(k, ev, ins, i, k.outputs[o].source),
        ) by {
            let n = nodes_up_to(k.outputs[o].source);
            assert(nodes_right(sem, k, ev, i, n)) by {
                reveal(nodes_right);
            }
            assert(output_asked(sem, ops, k, ev, i, o)) by {
                reveal(output_asked);
            }
        }
    }
    reveal(item_before);
}

/// **The statement by requests gives the simpler one**, where items stand alone and nothing is
/// chosen or rounded in groups.
proof fn the_numbers_as_they_were_said_before(
    p: Program,
    k: KernelContract,
    sem: Sem,
    rd: ByteReading,
    ops: Seq<RegisteredSpecWire>,
)
    requires
        items_stand_alone(k) && nothing_is_chosen(sem, k) && nothing_is_rounded_so(ops, k),
        numbers_right(p, k, sem, rd, ops),
    ensures
        numbers_before(p, k, sem, rd),
{
    let exact = Sem { policy: exact_policy(sem.policy), codecs: sem.codecs };
    reveal(numbers_right);
    reveal(numbers_before);
    assert forall|args: Args, m0: Mem, m1: Mem|
        launched(p, k, args, m0) && #[trigger] ran(p, rd, launch_of(k), args, m0, m1, true) && ran(
            p,
            rd,
            launch_of(k),
            args,
            m0,
            m1,
            false,
        ) implies exists|values: IMap<(int, int), Tensor>| #[trigger]
        items_before(exact, k, unit_of(p, k, args, m0, m1, values)) by {
        let values = choose|values: IMap<(int, int), Tensor>| #[trigger]
            items_right(exact, ops, k, unit_of(p, k, args, m0, m1, values));
        let ev = unit_of(p, k, args, m0, m1, values);
        assert(items_before(exact, k, ev)) by {
            reveal(items_before);
            assert forall|i: int|
                0 <= i < item_count(entry(ev), ev.args, k) && !item_faulted(exact.codecs, k, ev, i)
                    && mirrors_agree(exact.codecs, k, ev, i) && sources_right(
                    exact,
                    k,
                    ev,
                    i,
                ) implies #[trigger] item_before(exact, k, ev, i) by {
                assert forall|b: int|
                    0 <= b < k.body.len() && node_defined(
                        exact,
                        k,
                        ev,
                        i,
                        b,
                    ) implies #[trigger] choice_allowed(exact, k, ev, i, b) by {
                    lemma_exact_there(sem, k, ev, i, b);
                }
                lemma_item(exact, ops, k, ev, i);
            }
        }
    }
}

/// A node that has a value has an exact one, so its guard is true by itself.
proof fn lemma_exact_there(sem: Sem, k: KernelContract, ev: UnitEvent, i: int, b: int)
    requires
        nothing_is_chosen(sem, k) && 0 <= b < k.body.len(),
        node_defined(Sem { policy: exact_policy(sem.policy), codecs: sem.codecs }, k, ev, i, b),
    ensures
        choice_allowed(Sem { policy: exact_policy(sem.policy), codecs: sem.codecs }, k, ev, i, b),
{
    let exact = Sem { policy: exact_policy(sem.policy), codecs: sem.codecs };
    reveal(node_defined);
    reveal(choice_allowed);
    let ins = body_ins(k, ev, item_inputs(sem.codecs, entry(ev), ev.args, k, i)->0, i, b);
    let t = choose|t: Tensor| #[trigger] (exact.policy.rel)(k.body[b].op, ins, t);
    if (sem.policy.exact)(k.body[b].op, ins) is None {
        assert((sem.policy.rel)(k.body[b].op, ins, t));
    }
}

} // verus!
