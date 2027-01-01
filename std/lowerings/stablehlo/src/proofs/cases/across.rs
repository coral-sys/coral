//! **Two ranks on two chips** (`proofs::across`): each rank's part is its own node on its own chip,
//! the join takes both, and a node of rank 1 on chip 1 takes the join, whose node is on chip 0.
//! Every node is right, for every memory; `the_ranks_have_unequal_numbers` is a launch of it.
//!
//! The two ranks have two projections of the same shape, `twice` and `thrice`: a join that takes
//! rank 1's `thrice` for its `twice` is refused where its operands are (`lemma_the_parts`), as is
//! one that takes a part twice, and a list with its parts exchanged (`config/planted-faults`).
#[cfg(verus_keep_ghost)]
use super::wrong::{
    here, holding, input, lemma_byte, lemma_left, lemma_numbers, lemma_one_element,
    lemma_placed_for, lemma_who,
};
#[cfg(verus_keep_ghost)]
use super::*;
#[cfg(verus_keep_ghost)]
use crate::ir::BinaryOperation;
#[cfg(verus_keep_ghost)]
use crate::layout::Cut;
#[cfg(verus_keep_ghost)]
use crate::meaning::means;
#[cfg(verus_keep_ghost)]
use crate::proofs::{across::*, add::*, compose::*, elements::*, joins::*, rows::*};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::{acceptable, OpSpec};
#[cfg(verus_keep_ghost)]
use coral_math::sum::{lemma_sum_range_empty, lemma_sum_range_last};
#[cfg(verus_keep_ghost)]
use coral_op_dense::{copy::Concat, linear::Add};
use vstd::prelude::*;

verus! {

/// The words of a sum of `count` rows of one number.
spec fn sum_of(count: nat) -> Seq<nat> {
    seq![1, count, 1]
}

/// The words of a list of two rows of one number.
spec fn list_words() -> Seq<nat> {
    seq![1, 1, 1]
}

/// Operator 0 adds two rows, 1 adds three, and any other lists two.
spec fn ranks_sem() -> Sem {
    let exact = |op: OpId, ins: Seq<Seq<Tensor>>|
        if op == OpId(0) {
            Add::exact(sum_of(2), ins)
        } else if op == OpId(1) {
            Add::exact(sum_of(3), ins)
        } else {
            Concat::exact(list_words(), ins)
        };
    let rel = |op: OpId, ins: Seq<Seq<Tensor>>, t: Tensor|
        if op == OpId(0) {
            acceptable::<Add>(sum_of(2), ins, t)
        } else if op == OpId(1) {
            acceptable::<Add>(sum_of(3), ins, t)
        } else {
            acceptable::<Concat>(list_words(), ins, t)
        };
    Sem { policy: OperatorSemantics { rel, exact }, codecs: small_codecs() }
}

/// A node of `len` numbers.
spec fn node_of(op: nat, args: Seq<Operand>, len: int) -> BodyNode {
    BodyNode { op: OpId(op), args, len: just_term(len) }
}

/// Rank `r`'s number is input `r`. Nodes 0 and 1 are the ranks' `twice`, 2 and 3 their `thrice`, 4
/// is the sum over the ranks of `twice`, 5 the list of it, 6 is rank 1's and takes the sum.
#[verifier::opaque]
spec fn ranks_body() -> Seq<BodyNode> {
    let (first, second) = (Operand::Input(0), Operand::Input(1));
    seq![
        node_of(0, seq![first, first], 1),
        node_of(0, seq![second, second], 1),
        node_of(1, seq![first, first, first], 1),
        node_of(1, seq![second, second, second], 1),
        node_of(0, seq![Operand::Body(0), Operand::Body(1)], 1),
        node_of(2, seq![Operand::Body(0), Operand::Body(1)], 2),
        node_of(0, seq![Operand::Body(4), Operand::Body(4)], 1),
    ]
}

/// The unit of these nodes, with the small unit's launch, inputs and items.
spec fn ranks_unit() -> KernelContract {
    KernelContract { body: ranks_body(), outputs: Seq::empty(), ..small_unit() }
}

/// `x` and `x`.
spec fn twice(x: HloMeaning) -> HloMeaning {
    means::binary(BinaryOperation::Add, x, x, one_float())
}

/// `x` three times.
spec fn thrice(x: HloMeaning) -> HloMeaning {
    means::binary(BinaryOperation::Add, twice(x), x, one_float())
}

/// The type of a list of two.
spec fn two_floats() -> Ty {
    Ty { element: Element::F8E4M3Fn, shape: seq![1u64, 2u64] }
}

/// The text's sum over the chips.
spec fn total() -> HloMeaning {
    means::all_reduce(2, twice(input(0)), one_float())
}

/// The text's list over the chips.
spec fn list() -> HloMeaning {
    means::all_gather(Cut { axis: 1, parts: 2 }, twice(input(0)), two_floats())
}

/// The program: chip 0 has rank 0's number, chip 1 rank 1's, and what rank 1 has at last is left.
#[verifier::opaque]
spec fn ranks_program() -> Program {
    small_program(2, ChipPlace::On(0), ChipPlace::On(1), twice(total()), ChipPlace::Everywhere)
}

/// Where the nodes are. Each value is one text for both chips, and both joins are said to be on
/// chip 0.
#[verifier::opaque]
spec fn ranks_places() -> Seq<NodePlace> {
    let (one, three) = (twice(input(0)), thrice(input(0)));
    seq![
        NodePlace { chip: 0, m: one },
        NodePlace { chip: 1, m: one },
        NodePlace { chip: 0, m: three },
        NodePlace { chip: 1, m: three },
        NodePlace { chip: 0, m: total() },
        NodePlace { chip: 0, m: list() },
        NodePlace { chip: 1, m: twice(total()) },
    ]
}

/// The two ranks on their two chips.
spec fn ranks() -> Lowered {
    Lowered {
        p: ranks_program(),
        k: ranks_unit(),
        sem: ranks_sem(),
        rd: small_reading(),
        ops: Seq::empty(),
        nodes: ranks_places(),
    }
}

/// How many numbers node `b` has.
spec fn numbers_of_node(b: int) -> int {
    if b == 5 {
        2
    } else {
        1
    }
}

/// The nodes but for their operands.
proof fn lemma_body()
    ensures
        ranks_body().len() == 7,
        forall|b: int|
            0 <= b < 7 ==> (#[trigger] ranks_body()[b]).len == just_term(numbers_of_node(b)),
        ranks_body()[4].op == OpId(0) && ranks_body()[5].op == OpId(2) && ranks_body()[6].op
            == OpId(0),
        ranks_program().chips == 2,
{
    reveal(ranks_body);
    reveal(ranks_program);
}

// ---------------------------------------------------------------- What a launch gives
/// The launch is the small unit's.
proof fn lemma_same_launch(args: Args, m: Mem)
    ensures
        launch_of(ranks_unit()) == small_launch(),
        launched(ranks_program(), ranks_unit(), args, m) == launched(
            ranks_program(),
            small_unit(),
            args,
            m,
        ),
{
    lemma_small_unit();
    reveal(placed);
    reveal(filled);
}

/// Its items and its inputs are too.
proof fn lemma_same_items(args: Args, m: Mem, i: int)
    ensures
        item_count(m, args, ranks_unit()) == item_count(m, args, small_unit()),
        item_inputs(small_codecs(), m, args, ranks_unit(), i) == item_inputs(
            small_codecs(),
            m,
            args,
            small_unit(),
            i,
        ),
{
}

/// The run is of such a launch.
proof fn lemma_was_launched(r: ProgramLaunch)
    requires
        ranks().happened(r),
    ensures
        launched(ranks_program(), small_unit(), r.args, r.m0),
{
    reveal(Lowered::happened);
    lemma_same_launch(r.args, r.m0);
}

/// Every launch has item 0 alone.
proof fn lemma_one_item(r: ProgramLaunch, i: int)
    requires
        ranks().happened(r),
        ranks().item(r, i),
    ensures
        i == 0,
{
    lemma_was_launched(r);
    lemma_same_items(r.args, r.m0, i);
    lemma_small_counts(r.m0, r.args);
    lemma_small_facts(r.m0, r.args);
}

/// Input `p` begins buffer `p`.
proof fn lemma_input_place(args: Args, m: Mem, p: int)
    requires
        launched(ranks_program(), small_unit(), args, m),
        0 <= p < 2,
    ensures
        args.base.contains_key(buffer(p)),
        taken_at(ranks_program(), small_launch(), args, m, p) == Some(args.base[buffer(p)]),
{
    lemma_small_unit();
    reveal(ranks_program);
    assert(taken_at(ranks_program(), small_launch(), args, m, p) is Some) by {
        reveal(placed);
    }
    lemma_pointers(m, args, p);
}

/// Rank `p`'s number.
spec fn rank_number(args: Args, m: Mem, p: int) -> real {
    number_of(read_bytes(m, args.base[buffer(p)], 1)->0[0])
}

/// The small unit has it as input `p`.
proof fn lemma_small_has(args: Args, m: Mem, p: int)
    requires
        args.base.contains_key(buffer(0)) && args.base.contains_key(buffer(1)),
        item_inputs(small_codecs(), m, args, small_unit(), 0) is Some,
        0 <= p < 2,
    ensures
        read_bytes(m, args.base[buffer(p)], 1) is Some,
        item_inputs(small_codecs(), m, args, small_unit(), 0)->0[p] == seq![
            seq![rank_number(args, m, p)],
        ],
{
    assert(buffer(0) == BufferId(0nat) && buffer(1) == BufferId(1nat));
    lemma_small_inputs(m, args);
    reveal(two_numbers);
}

/// The contract has it as input `p`.
proof fn lemma_contract_has(r: ProgramLaunch, p: int)
    requires
        ranks().happened(r) && ranks().item(r, 0),
        0 <= p < 2,
    ensures
        read_bytes(r.m0, r.args.base[buffer(p)], 1) is Some,
        item_inputs(small_codecs(), r.m0, r.args, ranks_unit(), 0)->0[p] == seq![
            seq![rank_number(r.args, r.m0, p)],
        ],
{
    lemma_was_launched(r);
    lemma_input_place(r.args, r.m0, 0);
    lemma_input_place(r.args, r.m0, 1);
    lemma_same_items(r.args, r.m0, 0);
    lemma_small_has(r.args, r.m0, p);
}

/// Chip `p` has input `p` as the text's one input.
proof fn lemma_who_has()
    ensures
        those_on(taken_arrays(ranks_program()), 0) == seq![0int],
        those_on(taken_arrays(ranks_program()), 1) == seq![1int],
        taken_arrays(ranks_program()).len() == 2,
        forall|t: int|
            0 <= t < 2 ==> (#[trigger] taken_arrays(ranks_program())[t]).ty == one_float() && !(
            taken_arrays(ranks_program())[t].place is Parts),
{
    reveal(ranks_program);
    lemma_who(ranks_program());
}

/// The program has rank `p`'s number on chip `p`.
proof fn lemma_program_has(args: Args, m: Mem, p: int, own: RunsOwn)
    requires
        launched(ranks_program(), small_unit(), args, m),
        0 <= p < 2,
        read_bytes(m, args.base[buffer(p)], 1) is Some,
    ensures
        ({
            let w = world(ranks_program(), small_reading(), small_launch(), args, m, true, own);
            &&& w.exact && w.chips == 2
            &&& cell(input(0)(w), p, 0, 0) == HloNum::Real(rank_number(args, m, p))
        }),
{
    lemma_input_place(args, m, p);
    lemma_who_has();
    lemma_one_element();
    lemma_body();
    let base = args.base[buffer(p)];
    assert(addr_plus(base, 0int) == base);
    reveal(world);
}

/// **Chip `p` has rank `p`'s number**: an operand that is input `p` is the text's one input there.
proof fn lemma_port_there(b: int, a: int, p: int)
    requires
        0 <= p < 2 && ranks_places()[b].chip == p,
        ranks_body()[b].args[a] == Operand::Input(p as nat),
    ensures
        ranks().operand_is(b, a, OperandMeaning::Rows(input(0))),
{
    reveal(tensors_at);
    reveal(Lowered::operand_is);
    let (u, x) = (ranks(), input(0));
    assert forall|r: ProgramLaunch, i: int|
        u.happened(r) && u.item(r, i) && #[trigger] u.nodes_known(r, i, b) implies {
        let ins = item_inputs(u.sem.codecs, r.m0, r.args, u.k, i)->0;
        let ts = tensors_at(OperandMeaning::Rows(x), u.start(r), p, i);
        ts is Some && operand_vals(u.k, u.unit(r), ins, i, u.k.body[b].args[a]) == ts->0
    } by {
        lemma_one_item(r, i);
        lemma_was_launched(r);
        lemma_contract_has(r, p);
        lemma_same_launch(r.args, r.m0);
        lemma_program_has(r.args, r.m0, p, r.own);
        let (w, number) = (u.start(r), rank_number(r.args, r.m0, p));
        assert(x(w).ty == one_float());
        lemma_row_is(x(w), p, 0, seq![number]);
        reveal(tensor_of);
    }
}

// ---------------------------------------------------------------- The nodes
/// A value of one float.
proof fn lemma_one_typed(m: HloMeaning)
    requires
        forall|w: RunStart| (#[trigger] m(w)).ty == one_float(),
    ensures
        typed_as(m, one_float()) && has_rows(m, 1, 1) && in_floats(m) && same_numbers(m, m),
{
    reveal(typed_as);
    reveal(has_rows);
    reveal(in_floats);
    lemma_same(m, one_float());
}

/// Two rows added, and three.
proof fn lemma_added(x: HloMeaning)
    requires
        forall|w: RunStart| (#[trigger] x(w)).ty == one_float(),
    ensures
        lowers::<Add>(
            sum_of(2),
            1,
            seq![OperandMeaning::Rows(x), OperandMeaning::Rows(x)],
            twice(x),
        ),
        lowers::<Add>(
            sum_of(3),
            1,
            seq![OperandMeaning::Rows(x), OperandMeaning::Rows(x), OperandMeaning::Rows(x)],
            thrice(x),
        ),
{
    let (two, three) = (seq![x, x], seq![x, x, x]);
    lemma_one_typed(x);
    lemma_one_typed(twice(x));
    lemma_one_typed(thrice(x));
    lemma_first(x, two);
    lemma_next(x, x, one_float(), two, 1);
    lemma_add(sum_of(2), 1, 1, two, twice(x), twice(x));
    lemma_first(x, three);
    lemma_next(x, x, one_float(), three, 1);
    lemma_next(twice(x), x, one_float(), three, 2);
    lemma_add(sum_of(3), 1, 1, three, thrice(x), thrice(x));
    let rows = |x: HloMeaning| OperandMeaning::Rows(x);
    assert(two.map_values(rows) =~= seq![OperandMeaning::Rows(x), OperandMeaning::Rows(x)]);
    assert(three.map_values(rows) =~= seq![
        OperandMeaning::Rows(x),
        OperandMeaning::Rows(x),
        OperandMeaning::Rows(x),
    ]);
}

/// Each operator is its own.
proof fn lemma_operators()
    ensures
        is_operator::<Add>(ranks_sem(), OpId(0), sum_of(2)),
        is_operator::<Add>(ranks_sem(), OpId(1), sum_of(3)),
        is_operator::<Concat>(ranks_sem(), OpId(2), list_words()),
{
    reveal(is_operator);
}

/// The type of each node's value.
proof fn lemma_types(b: int, w: RunStart)
    requires
        0 <= b < 7,
    ensures
        0 <= ranks_places()[b].chip < 2,
        (ranks_places()[b].m)(w).ty.shape[1] == numbers_of_node(b),
{
    reveal(ranks_places);
    reveal(all_reduce);
    reveal(all_gather);
}

/// Each node has the length that the contract says, for the one item.
proof fn lemma_shaped(b: int)
    requires
        0 <= b < 7,
    ensures
        ranks().node_shaped(b, 1),
{
    let u = ranks();
    lemma_body();
    reveal(Lowered::node_shaped);
    lemma_types(b, arbitrary());
    assert forall|r: ProgramLaunch, i: int|
        #![trigger body_len(r.m0, r.args, u.k, i, b)]
        u.happened(r) && u.item(r, i) implies i < 1 && body_len(r.m0, r.args, u.k, i, b) == Some(
        (u.nodes[b].m)(u.start(r)).ty.shape[1] as int,
    ) by {
        lemma_one_item(r, i);
        lemma_just(r.m0, r.args, seq![i], numbers_of_node(b));
        lemma_types(b, u.start(r));
    }
}

/// A node of a rank: its operands, all the rank's number, and its place.
proof fn lemma_rank_places(b: int)
    requires
        0 <= b < 4,
    ensures
        ranks_body()[b].op == OpId((b / 2) as nat),
        ranks_body()[b].args.len() == b / 2 + 2,
        forall|a: int|
            0 <= a < b / 2 + 2 ==> #[trigger] ranks_body()[b].args[a] == Operand::Input(
                (b % 2) as nat,
            ),
        ranks_places()[b].chip == b % 2,
        ranks_places()[b].m == if b < 2 {
            twice(input(0))
        } else {
            thrice(input(0))
        },
{
    reveal(ranks_body);
    reveal(ranks_places);
}

/// A rank's own node is right, on its chip.
proof fn lemma_rank_node(b: int)
    requires
        0 <= b < 4,
    ensures
        ranks().node_owed(b),
{
    let (u, x) = (ranks(), OperandMeaning::Rows(input(0)));
    lemma_body();
    lemma_rank_places(b);
    lemma_operators();
    lemma_added(input(0));
    lemma_shaped(b);
    let xs = if b < 2 {
        seq![x, x]
    } else {
        seq![x, x, x]
    };
    assert forall|a: int| 0 <= a < xs.len() implies #[trigger] u.operand_is(b, a, xs[a]) by {
        assert(ranks_body()[b].args[a] == Operand::Input((b % 2) as nat));
        lemma_port_there(b, a, b % 2);
    }
    if b < 2 {
        lemma_node::<Add>(u, b, sum_of(2), 1, xs);
    } else {
        lemma_node::<Add>(u, b, sum_of(3), 1, xs);
    }
}

/// The ranks' own nodes are right, each on its chip.
proof fn lemma_the_ranks_nodes()
    ensures
        forall|b: int| 0 <= b < 4 ==> #[trigger] ranks().node_owed(b),
{
    assert forall|b: int| 0 <= b < 4 implies #[trigger] ranks().node_owed(b) by {
        lemma_rank_node(b);
    }
}

/// **Each join takes rank `p`'s `twice` on chip `p`.**
proof fn lemma_the_parts(b: int)
    requires
        4 <= b < 6,
    ensures
        parts_on_chips(ranks(), b, twice(input(0))),
{
    lemma_body();
    lemma_rank_places(0);
    lemma_rank_places(1);
    let parts = seq![0nat, 1nat];
    assert(ranks_body()[b].args == parts.map_values(|d: nat| Operand::Body(d))) by {
        reveal(ranks_body);
        assert(ranks_body()[b].args =~= parts.map_values(|d: nat| Operand::Body(d)));
    }
    lemma_parts_are_nodes(ranks(), b, twice(input(0)), parts);
}

/// The two joins are the contract's.
proof fn lemma_the_joins()
    ensures
        is_join::<Add>(ranks(), 4, sum_of(2), 1, twice(input(0))),
        is_join::<Concat>(ranks(), 5, list_words(), 1, twice(input(0))),
{
    let part = twice(input(0));
    lemma_operators();
    lemma_body();
    reveal(ranks_places);
    lemma_the_parts(4);
    lemma_the_parts(5);
    lemma_shaped(4);
    lemma_shaped(5);
    lemma_one_typed(part);
    assert(typed_as(total(), one_float()) && same_numbers(total(), total())) by {
        reveal(all_reduce);
        lemma_one_typed(total());
    }
    assert(typed_as(list(), two_floats())) by {
        reveal(typed_as);
        reveal(all_gather);
    }
    lemma_sum_over_chips(
        sum_of(2),
        2,
        SummedValues { x: part, same: part, sum: total(), out: total() },
        one_float(),
        one_float(),
        one_float(),
    );
    lemma_gathered(list(), part, 2, one_float(), two_floats());
    lemma_list_joins(list_words(), 2, 1, (part, list()), one_float(), two_floats());
    reveal(is_join);
}

/// **Every node is right**, rank 1's on chip 1 too, which takes the sum whose node is on chip 0.
proof fn two_ranks_are_right()
    ensures
        forall|b: int| 0 <= b < 7 ==> #[trigger] ranks().node_owed(b),
{
    let (u, sum) = (ranks(), OperandMeaning::Rows(total()));
    lemma_the_ranks_nodes();
    lemma_the_joins();
    lemma_join_node::<Add>(u, 4, sum_of(2), 1, twice(input(0)));
    lemma_join_node::<Concat>(u, 5, list_words(), 1, twice(input(0)));
    lemma_operators();
    lemma_body();
    reveal(ranks_body);
    reveal(ranks_places);
    lemma_shaped(6);
    assert forall|w: RunStart| (#[trigger] total()(w)).ty == one_float() by {
        reveal(all_reduce);
    }
    lemma_added(total());
    let taken = seq![sum, sum];
    assert forall|a: int| 0 <= a < taken.len() implies #[trigger] u.operand_is(6, a, taken[a]) by {
        lemma_join_operand::<Add>(u, 4, sum_of(2), 1, twice(input(0)), (6, a), 1);
        lemma_on_own_chip(u, 6, a, taken[a]);
    }
    lemma_node::<Add>(u, 6, sum_of(2), 1, taken);
}

/// Its one item is there, with a number at the port.
proof fn lemma_unequal_item(r: ProgramLaunch)
    requires
        r.args == here() && r.m0 == holding(130, 129, 0),
    ensures
        ranks().item(r, 0),
{
    lemma_small_unit();
    lemma_numbers(130, 129);
    lemma_same_items(here(), r.m0, 0);
    lemma_small_counts(r.m0, here());
}

/// **There is such a launch, and its ranks have unequal numbers**: 2 and 1, so 4 and 2 are added,
/// and rank 1 has twice the sum, 12, on its own chip.
proof fn the_ranks_have_unequal_numbers()
    ensures
        ({
            let r = ProgramLaunch {
                args: here(),
                m0: holding(130, 129, 0),
                m1: holding(130, 129, 140),
                own: as_they_are(),
            };
            let w = ranks().start(r);
            &&& ranks().happened(r) && ranks().item(r, 0)
            &&& cell(twice(input(0))(w), 0, 0, 0) == HloNum::Real(4real)
            &&& cell(twice(input(0))(w), 1, 0, 0) == HloNum::Real(2real)
            &&& cell(twice(total())(w), 1, 0, 0) == HloNum::Real(12real)
        }),
{
    let (u, m) = (ranks(), holding(130, 129, 0));
    let r = ProgramLaunch { args: here(), m0: m, m1: holding(130, 129, 140), own: as_they_are() };
    let w = u.start(r);
    lemma_same_launch(here(), m);
    reveal(ranks_program);
    lemma_placed_for(ranks_program(), m, 1);
    lemma_numbers(130, 129);
    lemma_byte(130, 129, 0, 0);
    lemma_byte(130, 129, 0, 1);
    assert(buffer(0) == BufferId(0nat) && buffer(1) == BufferId(1nat));
    lemma_program_has(here(), m, 0, as_they_are());
    lemma_program_has(here(), m, 1, as_they_are());
    lemma_values(w);
    lemma_small_unit();
    assert(ranks_program().outputs[0] == twice(total()));
    assert(cell(twice(total())(w), 0, 0, 0) == HloNum::Real(12real));
    assert(number_of(140) == 12real);
    lemma_left(ranks_program(), 130, 129, 140, true, 0);
    assert(u.happened(r)) by {
        reveal(Lowered::happened);
        lemma_small_facts(m, here());
        lemma_as_they_are();
    }
    lemma_unequal_item(r);
}

/// The program's values where chip 0 has the number 2 and chip 1 the number 1.
proof fn lemma_values(w: RunStart)
    requires
        w.exact && w.chips == 2,
        cell(input(0)(w), 0, 0, 0) == HloNum::Real(2real),
        cell(input(0)(w), 1, 0, 0) == HloNum::Real(1real),
    ensures
        cell(twice(input(0))(w), 0, 0, 0) == HloNum::Real(4real),
        cell(twice(input(0))(w), 1, 0, 0) == HloNum::Real(2real),
        forall|c: int|
            0 <= c < 2 ==> #[trigger] cell(twice(total())(w), c, 0, 0) == HloNum::Real(12real),
{
    let part = twice(input(0));
    reveal(two);
    reveal(two_reals);
    let f = |p: int|
        if p == 0 {
            4real
        } else {
            2real
        };
    assert((part(w).at)(0, seq![0int, 0int]) == HloNum::Real(f(0)));
    assert((part(w).at)(1, seq![0int, 0int]) == HloNum::Real(f(1)));
    lemma_sum_range_empty(f, 0, 0);
    lemma_sum_range_last(f, 0, 1);
    lemma_sum_range_last(f, 0, 2);
    assert forall|c: int| 0 <= c < 2 implies #[trigger] cell(twice(total())(w), c, 0, 0)
        == HloNum::Real(12real) by {
        lemma_summed(total(), part, one_float(), w, c, seq![0int, 0int], f);
        assert(cell(total()(w), c, 0, 0) == HloNum::Real(6real));
    }
}

} // verus!
