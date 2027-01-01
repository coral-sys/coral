//! **A right program meets the statement**: the difference of two numbers, for all arguments and
//! memories, by the skeleton's own theorem.
#[cfg(verus_keep_ghost)]
use super::wrong::{here_with, holding, input, lemma_one_element, lemma_placed_for};
#[cfg(verus_keep_ghost)]
use super::*;
#[cfg(verus_keep_ghost)]
use crate::ir::BinaryOperation;
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, requests::chooses};
#[cfg(verus_keep_ghost)]
use crate::proofs::{compose::*, outputs::*, rows::*};
use vstd::prelude::*;

verus! {

/// The first number less the second, on one chip.
spec fn difference() -> Lowered {
    let out = means::binary(BinaryOperation::Subtract, input(0), input(1), one_float());
    Lowered {
        p: small_program(1, ChipPlace::On(0), ChipPlace::On(0), out, ChipPlace::On(0)),
        k: small_unit(),
        sem: small_sem(|x: real, y: real| x - y),
        rd: small_reading(),
        ops: Seq::empty(),
        nodes: seq![NodePlace { chip: 0, m: out }],
    }
}

/// Where the three arrays lie, for any arguments that place them.
proof fn lemma_where(args: Args, m: Mem)
    requires
        launched(difference().p, small_unit(), args, m),
    ensures
        args.base.contains_key(BufferId(0)),
        args.base.contains_key(BufferId(1)),
        args.base.contains_key(BufferId(2)),
        taken_at(difference().p, launch_of(small_unit()), args, m, 0) == Some(
            args.base[BufferId(0)],
        ),
        taken_at(difference().p, launch_of(small_unit()), args, m, 1) == Some(
            args.base[BufferId(1)],
        ),
        given_at(difference().p, launch_of(small_unit()), args, m, 0) == Some(
            args.base[BufferId(2)],
        ),
{
    let (p, l) = (difference().p, launch_of(small_unit()));
    lemma_small_unit();
    assert(taken_at(p, l, args, m, 0) is Some && taken_at(p, l, args, m, 1) is Some && given_at(
        p,
        l,
        args,
        m,
        0,
    ) is Some) by {
        reveal(placed);
    }
    lemma_pointers(m, args, 0);
    lemma_pointers(m, args, 1);
    lemma_pointers(m, args, 2);
}

/// Which arrays the one chip has.
proof fn lemma_whose()
    ensures
        those_on(taken_arrays(difference().p), 0) == seq![0int, 1int],
        those_on(given_arrays(difference().p), 0) == seq![0int],
{
    let p = difference().p;
    let (all, left) = (taken_arrays(p), given_arrays(p));
    reveal_with_fuel(those_on, 3);
    assert(all.drop_last().drop_last() =~= Seq::<Array>::empty());
    assert(all.drop_last().last() == all[0]);
    assert(left.drop_last() =~= Seq::<Array>::empty());
    assert(those_on(all, 0) =~= seq![0int, 1int]);
    assert(those_on(left, 0) =~= seq![0int]);
}

/// Every byte that the program leaves is one that the unit may write, and it copies none.
proof fn lemma_bytes()
    ensures
        bytes_right(difference().p, small_unit(), small_reading()),
{
    let (p, k, rd) = (difference().p, small_unit(), small_reading());
    let l = launch_of(k);
    reveal(bytes_right);
    assert forall|args: Args, m0: Mem, m1: Mem|
        launched(p, k, args, m0) && #[trigger] ran(
            p,
            rd,
            l,
            args,
            m0,
            m1,
            false,
        ) implies meets_frame(k, rd.codecs, unit_of(p, k, args, m0, m1, IMap::empty())) by {
        lemma_small_unit();
        lemma_where(args, m0);
        lemma_one_element();
        lemma_may_store(m0, args, 2);
        let se = execution_of(p, k, args, m0, m1);
        let base = args.base[BufferId(2)];
        assert(given_bytes(p, l, args, m0) =~= byte_range(base, 1)) by {
            reveal(given_bytes);
            assert(given_at(p, l, args, m0, 0) is Some);
        }
        assert(se.stores =~= byte_range(base, 1));
        reveal(ran);
        reveal(ran_by);
        assert(event_ok(k.events[0], args, se));
        reveal(meets_frame);
    }
}

/// The number of input `v`, by the byte of buffer `v`.
spec fn given(r: ProgramLaunch, v: int) -> real {
    number_of(read_bytes(r.m0, r.args.base[buffer(v)], 1)->0[0])
}

/// The run is of the unit's launch, and its two inputs are numbers.
spec fn has_numbers(r: ProgramLaunch) -> bool {
    launched(difference().p, small_unit(), r.args, r.m0) && item_inputs(
        small_codecs(),
        r.m0,
        r.args,
        small_unit(),
        0,
    ) is Some
}

/// Input `v` of the program, as the program has it.
proof fn lemma_input(r: ProgramLaunch, v: int)
    requires
        launched(difference().p, small_unit(), r.args, r.m0),
        0 <= v < 2,
        read_bytes(r.m0, r.args.base[buffer(v)], 1) is Some,
    ensures
        (difference().start(r).inputs[v])(0, seq![0int, 0int]) == HloNum::Real(given(r, v)),
{
    lemma_where(r.args, r.m0);
    lemma_whose();
    lemma_one_element();
    reveal(world);
    let a = r.args.base[buffer(v)];
    assert(addr_plus(a, 0int) == a);
    assert(taken_arrays(difference().p)[v].ty == one_float());
}

/// The inputs as the contract has them.
proof fn lemma_inputs(r: ProgramLaunch)
    requires
        has_numbers(r),
    ensures
        item_inputs(small_codecs(), r.m0, r.args, small_unit(), 0) == Some(
            two_numbers(given(r, 0), given(r, 1)),
        ),
        read_bytes(r.m0, r.args.base[buffer(0)], 1) is Some,
        read_bytes(r.m0, r.args.base[buffer(1)], 1) is Some,
{
    lemma_where(r.args, r.m0);
    lemma_small_inputs(r.m0, r.args);
    assert(buffer(0) == BufferId(0nat) && buffer(1) == BufferId(1nat));
}

/// What the node is, for a run whose inputs are numbers.
proof fn lemma_node_value(r: ProgramLaunch)
    requires
        has_numbers(r),
    ensures
        ({
            let v = (difference().nodes[0].m)(difference().start(r));
            &&& is_row(v, 0, 0)
            &&& row_of(v, 0, 0) == seq![given(r, 0) - given(r, 1)]
            &&& cell(v, 0, 0, 0) == HloNum::Real(given(r, 0) - given(r, 1))
        }),
{
    lemma_inputs(r);
    lemma_input(r, 0);
    lemma_input(r, 1);
    let (w, at) = (difference().start(r), seq![0int, 0int]);
    let v = (difference().nodes[0].m)(w);
    assert(w.exact) by {
        reveal(world);
    }
    let (x, y) = (input(0)(w), input(1)(w));
    assert((x.at)(0, at) == HloNum::Real(given(r, 0)) && (y.at)(0, at) == HloNum::Real(
        given(r, 1),
    ));
    assert(cell(v, 0, 0, 0) == HloNum::Real(given(r, 0) - given(r, 1))) by {
        reveal(two);
        reveal(two_reals);
    }
    assert(v.ty == one_float());
    assert(is_row(v, 0, 0)) by {
        reveal(is_row);
    }
    assert(row_of(v, 0, 0) =~= seq![given(r, 0) - given(r, 1)]) by {
        reveal(row_of);
    }
}

/// The one node of the one item.
proof fn lemma_known(r: ProgramLaunch)
    requires
        has_numbers(r),
    ensures
        difference().node_known(r, 0, 0),
{
    let u = difference();
    let ev = u.unit(r);
    lemma_small_counts(r.m0, r.args);
    lemma_node_value(r);
    lemma_inputs(r);
    let (a, b) = (given(r, 0), given(r, 1));
    assert(u.k.body.len() == 1) by {
        lemma_small_unit();
    }
    assert(ev.body_values[(0int, 0int)] == seq![a - b] && ev.body_values.contains_key((0, 0)));
    lemma_operands(ev, a, b);
    lemma_exact(|x: real, y: real| x - y, u.k.body[0].op, a, b);
}

/// The one node is the difference.
proof fn lemma_difference()
    ensures
        difference().node_owed(0),
{
    let u = difference();
    reveal(Lowered::node_owed);
    assert forall|r: ProgramLaunch, i: int|
        u.happened(r) && u.item(r, i) && u.sources_known(r, i, 0) && #[trigger] u.nodes_known(
            r,
            i,
            0,
        ) && node_defined(u.exact(), u.k, u.unit(r), i, 0) implies u.node_known(r, i, 0) by {
        reveal(Lowered::happened);
        lemma_small_counts(r.m0, r.args);
        lemma_small_facts(r.m0, r.args);
        assert(i == 0);
        lemma_known(r);
    }
}

/// The output's place is in the result.
proof fn lemma_place_there(r: ProgramLaunch)
    requires
        has_numbers(r),
    ensures
        lies_in(difference(), r, 0, spot_run(2), 0),
{
    lemma_where(r.args, r.m0);
    lemma_one_element();
    let at = spot_run(2);
    assert(at.array.begins(r.args) == r.args.base[BufferId(2)]);
    assert forall|e: int| 0 <= e < at.count implies 0 <= #[trigger] number_at(at, 0, e) < volume(
        one_float().shape,
    ) by {
        assert(e == 0 && number_at(at, 0, e) == 0);
    }
    assert(difference().p.gives[0].array.ty == one_float());
    reveal(lies_in);
}

/// The program leaves the node's number at the place that the output's view reads.
proof fn lemma_left_there(r: ProgramLaunch)
    requires
        has_numbers(r),
    ensures
        leaves(difference(), r, 0, spot_run(2), 0, seq![given(r, 0) - given(r, 1)]),
{
    let u = difference();
    lemma_whose();
    lemma_one_element();
    lemma_node_value(r);
    let array = u.p.gives[0].array;
    assert(array.ty == one_float() && own_type(array) == one_float());
    reveal(leaves);
}

/// The output holds the node's value: it stands at the first byte of buffer 2.
proof fn lemma_output()
    ensures
        difference().outputs_owed(),
{
    let u = difference();
    let place = OutputPlace { at: spot_run(2), result: 0 };
    assert(u.k.outputs == seq![left_at(2, Operand::Body(0))] && u.k.body.len() == 1) by {
        lemma_small_unit();
    }
    lemma_spot_stands(2);
    assert(output_stands(u, 0, place)) by {
        reveal(output_stands);
        assert forall|r: ProgramLaunch, i: int| #[trigger]
            u.node_known(r, i, 0) && u.happened(r) && u.item(r, i) implies {
            let v = (u.nodes[0].m)(u.start(r));
            &&& v.ty.shape[1] == 1 && lies_in(u, r, 0, place.at, i)
            &&& leaves(u, r, 0, place.at, i, row_of(v, u.nodes[0].chip, i))
        } by {
            reveal(Lowered::happened);
            lemma_small_counts(r.m0, r.args);
            lemma_small_facts(r.m0, r.args);
            assert(i == 0);
            lemma_node_value(r);
            lemma_place_there(r);
            lemma_left_there(r);
        }
    }
    lemma_output_stands(u, 0, place);
    reveal(Lowered::outputs_owed);
}

/// **A launch may have no live row, or one; a second is refused by the unit's own facts alone**:
/// its arrays have their places and their bytes as before. The arrays have one row.
proof fn one_live_row_too_many_is_refused(live: int)
    ensures
        ({
            let (p, args, m) = (difference().p, here_with(live), holding(1, 2, 0));
            &&& placed(p, small_unit(), args, m) && filled(p, small_unit(), args, m)
            &&& launched(p, small_unit(), args, m) <==> 0 <= live <= 1
        }),
{
    let out = means::binary(BinaryOperation::Subtract, input(0), input(1), one_float());
    let one = ChipPlace::On(0);
    assert(difference().p == small_program(1, one, one, out, one));
    lemma_placed_for(difference().p, holding(1, 2, 0), live);
}

/// The unit's operator has an exact value for whatever it is given.
proof fn lemma_nothing_is_chosen()
    ensures
        difference().draws_owed(),
{
    let u = difference();
    reveal(Lowered::draws_owed);
    assert forall|b: int| 0 <= b < u.k.body.len() implies #[trigger] u.draw_settled(b) by {
        assert(u.never_chooses(b)) by {
            reveal(Lowered::never_chooses);
            reveal(chooses);
        }
        lemma_no_choice(u, b);
    }
}

/// **The program meets the unit**: for every memory and all arguments, with each number of live
/// rows that the unit allows, none included, both halves of the statement.
proof fn a_right_program_meets_the_unit()
    ensures
        meets_unit(
            difference().p,
            small_unit(),
            small_sem(|x: real, y: real| x - y),
            small_reading(),
            Seq::empty(),
        ),
{
    lemma_small_unit();
    lemma_bytes();
    lemma_difference();
    lemma_output();
    lemma_nothing_is_chosen();
    theorem_unit(difference());
}

} // verus!
