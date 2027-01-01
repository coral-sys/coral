//! **The half of the promise about numbers says something**
//! (`module_is_right`): with the conditions of the promise a small
//! program that computes `x - y` where the contract asks for `x + y` has an exact run, each number
//! of which has bytes, and that run refuses it. If exact runs were asked of a reading in which most
//! numbers have no bytes, there would be none, and the wrong program would pass.
#[cfg(verus_keep_ghost)]
use crate::checked::{
    tables::*,
    unit::text::{calls_keep, draws_tokens, module_is_right},
};
#[cfg(verus_keep_ghost)]
use crate::ir::{BinaryOperation, Module};
#[cfg(verus_keep_ghost)]
use crate::meaning::{border::*, means, requests::*, unit::*, wire::read_contract};
#[cfg(verus_keep_ghost)]
use crate::proofs::cases::{promise::*, wrong::*, *};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::{attr_words, OpSpec};
#[cfg(verus_keep_ghost)]
use coral_math::sum::sum_range;
#[cfg(verus_keep_ghost)]
use coral_op_dense::{linear::*, places::lemma_each_is_one};
#[cfg(verus_keep_ghost)]
use coral_plan_schema::data::{ContractWire, RegisteredSpecWire};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::{Sem, Tensor};
use vstd::prelude::*;

verus! {

/// The words of a sum of two addends of one number.
spec fn of_two() -> Seq<nat> {
    seq![1nat, 2nat, 0nat]
}

/// The program that takes the second number from the first, on one chip.
spec fn differing() -> Program {
    let one = ChipPlace::On(0);
    small_program(
        1,
        one,
        one,
        means::binary(BinaryOperation::Subtract, input(0), input(1), one_float()),
        one,
    )
}

/// The model whose one operator is the sum, as the exact half reads it.
spec fn exact_sum() -> Sem {
    let sem = adds(of_two());
    Sem { policy: exact_policy(sem.policy), codecs: sem.codecs }
}

/// The operator's value of two numbers is their sum.
proof fn lemma_sum_of_two(a: real, b: real)
    ensures
        Add::exact(of_two(), two_numbers(a, b)) == Some(seq![a + b]),
{
    let ins = two_numbers(a, b);
    reveal(add_exact);
    reveal(two_numbers);
    assert(ins.len() == 2 && ins[0] == seq![seq![a]] && ins[1] == seq![seq![b]]);
    assert forall|k: int| 0 <= k < 2 implies (#[trigger] ins[k]).len() == 1 && ins[k][0].len()
        == 1 by {
        if k == 0 {
            assert(ins[k] == seq![seq![a]]);
        } else {
            assert(ins[k] == seq![seq![b]]);
        }
    }
    lemma_each_is_one(ins, 2);
    assert(added(ins, 2, 0) == a + b) by {
        reveal_with_fuel(sum_range, 3);
        assert(ins[0][0][0] == a && ins[1][0][0] == b);
    }
    assert(Seq::new(1, |i: int| added(ins, 2, i)) =~= seq![a + b]);
}

/// The one item is asked, since both of its numbers were given.
proof fn lemma_the_item_is_asked(ev: UnitEvent, ops: Seq<RegisteredSpecWire>, x: u8, y: u8)
    requires
        ev.args == here() && entry(ev) == holding(x, y, 0),
        items_right(exact_sum(), ops, small_unit(), ev),
    ensures
        item_right(exact_sum(), ops, small_unit(), ev, 0),
{
    let (k, sem) = (small_unit(), exact_sum());
    lemma_small_counts(holding(x, y, 0), here());
    lemma_alone(sem, ev);
    assert(rows_of_request_whole(sem, k, ev, 0)) by {
        lemma_numbers(x, y);
        reveal(rows_of_request_whole);
        assert forall|j: int| #[trigger] rows_with(k, ev, 0, j) implies item_inputs(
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
            assert(j == 0);
        }
    }
    reveal(items_right);
}

/// Its node has the sum.
proof fn lemma_the_node_is_the_sum(ev: UnitEvent, ops: Seq<RegisteredSpecWire>, x: u8, y: u8)
    requires
        ev.args == here() && entry(ev) == holding(x, y, 0),
        item_right(exact_sum(), ops, small_unit(), ev, 0),
    ensures
        request_right(exact_sum(), ops, small_unit(), ev, 0, 1),
        ev.body_values[(0int, 0int)] == seq![number_of(x) + number_of(y)],
{
    let (k, sem) = (small_unit(), exact_sum());
    let (a, b) = (number_of(x), number_of(y));
    lemma_numbers(x, y);
    lemma_operands(ev, a, b);
    lemma_sum_of_two(a, b);
    let ins = item_inputs(sem.codecs, entry(ev), ev.args, k, 0)->0;
    let t = seq![a + b];
    assert(k.body.len() == 1) by {
        lemma_small_unit();
    }
    assert(forall|u: Tensor| #[trigger]
        (sem.policy.rel)(k.body[0].op, body_ins(k, ev, ins, 0, 0), u) <==> u == t);
    assert(node_defined(sem, k, ev, 0, 0)) by {
        assert((sem.policy.rel)(k.body[0].op, body_ins(k, ev, ins, 0, 0), t));
        reveal(node_defined);
    }
    assert(choice_allowed(sem, k, ev, 0, 0)) by {
        reveal(choice_allowed);
    }
    lemma_alone(sem, ev);
    lemma_small_is_asked(sem, ops, ev, x, y);
    lemma_first_node(sem, ops, k, ev);
    lemma_first_alone(sem, ops, k, ev);
}

/// So the byte that the run left is the sum's.
proof fn lemma_the_sum_is_left(ev: UnitEvent, ops: Seq<RegisteredSpecWire>, x: u8, y: u8, z: u8)
    requires
        ev.args == here() && entry(ev) == holding(x, y, 0) && exit(ev) == holding(x, y, z),
        items_right(exact_sum(), ops, small_unit(), ev),
    ensures
        number_of(z) == number_of(x) + number_of(y),
{
    let (k, sem) = (small_unit(), exact_sum());
    let m1 = holding(x, y, z);
    lemma_the_item_is_asked(ev, ops, x, y);
    lemma_the_node_is_the_sum(ev, ops, x, y);
    lemma_byte(x, y, z, 2);
    assert(k.outputs[0] == left_at(2, Operand::Body(0)) && k.outputs.len() == 1 && k.body.len()
        == 1) by {
        lemma_small_unit();
    }
    let ins = item_inputs(sem.codecs, entry(ev), ev.args, k, 0)->0;
    let vals = operand_vals(k, ev, ins, 0, Operand::Body(0));
    assert(output_stored(sem.codecs, m1, here(), k.outputs[0], 0, vals)) by {
        assert(output_asked(sem, ops, k, ev, 0, 0)) by {
            reveal(nodes_up_to);
            reveal(output_asked);
        }
        reveal(item_right);
    }
    let q = number_of(x) + number_of(y);
    assert(vals.len() == 1 && vals[0] == seq![q]);
    lemma_stored_number(sem.codecs, m1, here(), 2, Operand::Body(0), q, vals);
}

/// **The half about numbers refuses a wrong program under the conditions of the promise**: the
/// tables stand for the model and the reading, the kernels of a module that calls none keep to
/// their statements, and there is an exact run. The numbers 3 and 1 go
/// in and 2 comes out, each of which has a byte in this reading; the contract asks for 4.
proof fn the_numbers_half_says_something(
    ops: Seq<RegisteredSpecWire>,
    codecs: Seq<RegisteredSpecWire>,
)
    requires
        ops.len() == 1 && ops[0].id@ == "coral/add"@ && attr_words(ops[0].attributes@) == of_two(),
        codecs.len() == 1 && codecs[0].id@ == "coral/f32"@,
    ensures
        ({
            let (p, k, sem, rd) = (differing(), small_unit(), adds(of_two()), small_reading());
            let (m0, m1) = (holding(131, 129, 0), holding(131, 129, 130));
            &&& reads_the_tables(sem, rd, ops, codecs)
            &&& forall|m: Module| m.calls@.len() == 0 ==> #[trigger] calls_keep(m, rd)
            &&& launched(p, k, here(), m0) && ran(p, rd, launch_of(k), here(), m0, m1, true)
            &&& number_of(131) == 3real && number_of(129) == 1real && number_of(130) == 2real
            &&& !numbers_right(p, k, sem, rd, ops)
        }),
{
    let (p, k, sem, rd) = (differing(), small_unit(), adds(of_two()), small_reading());
    let (x, y, z) = (131u8, 129u8, 130u8);
    let (m0, m1) = (holding(x, y, 0), holding(x, y, z));
    lemma_tables_read(ops, codecs);
    assert forall|m: Module| m.calls@.len() == 0 implies #[trigger] calls_keep(m, rd) by {
        reveal(calls_keep);
    }
    assert(launched(p, k, here(), m0) && ran(p, rd, launch_of(k), here(), m0, m1, true)) by {
        lemma_who(p);
        lemma_taken(p, x, y, true, 0, 0, 0);
        lemma_taken(p, x, y, true, 1, 0, 1);
        reveal(world);
        reveal(crate::meaning::num::two);
        reveal(crate::meaning::num::two_reals);
        lemma_left(p, x, y, z, true, 0);
        lemma_placed(p, m0);
    }
    if numbers_right(p, k, sem, rd, ops) {
        reveal(numbers_right);
        let values = choose|values: IMap<(int, int), Tensor>| #[trigger]
            items_right(exact_sum(), ops, k, unit_of(p, k, here(), m0, m1, values));
        lemma_the_sum_is_left(unit_of(p, k, here(), m0, m1, values), ops, x, y, z);
    }
}

/// **So a module that is this program is not right**, whatever else is true of it.
proof fn a_wrong_module_is_not_right(
    m: Module,
    c: ContractWire,
    ops: Seq<RegisteredSpecWire>,
    codecs: Seq<RegisteredSpecWire>,
)
    requires
        ops.len() == 1 && ops[0].id@ == "coral/add"@ && attr_words(ops[0].attributes@) == of_two(),
        codecs.len() == 1 && codecs[0].id@ == "coral/f32"@,
        m.calls@.len() == 0 && m.program() == differing() && read_contract(c) == small_unit(),
        !draws_tokens(m),
    ensures
        !module_is_right(m, c, ops, codecs),
{
    the_numbers_half_says_something(ops, codecs);
    let (sem, rd) = (adds(of_two()), small_reading());
    assert(calls_keep(m, rd));
    if module_is_right(m, c, ops, codecs) {
        reveal(module_is_right);
        assert(reads_the_tables(sem, rd, ops, codecs));
        assert(meets_unit(m.program(), read_contract(c), sem, rd, ops));
        reveal(meets_unit);
    }
}

} // verus!
