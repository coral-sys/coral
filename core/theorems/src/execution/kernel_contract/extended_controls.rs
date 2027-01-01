//! Controls of an operand that has values of its own launch after a port's members
//! (`Operand::Extended`): one launch with two steps of a request and one step of another, which
//! meets every condition of a binding, and the contracts beside it that the binding refuses. No
//! theorem reads this file.
//!
//! Request A has the steps 0, 1 and 2, each the child of the one before; request B has step 4
//! alone. Row 0 of the launch is step 1, row 1 is step 2 and row 2 is step 4. Body node 0 computes
//! a row's key from its input; body node 1, the attention, reads the keys of all steps of the
//! request up to its own. The key of step 0 was stored before the launch: port 1 shows it to rows 0
//! and 1, and shows nothing to row 2. Every value that the launch reads or stores is one byte of
//! one buffer: the inputs at bytes 0 to 2, the stored key at byte 3, the new keys at bytes 4 to 6.
//! The attention's results are not stored. Port 1 has a name for each key of the request, by its
//! place in it, also for those that the rows compute. The bytes and the steps are those of
//! [`super::carry_controls`].
//!
//! - [`whole::lemma_two_requests`]: the binding is accepted, whole. [`lemma_row_takes`]: the keys
//!   that each row takes.
//! - [`lemma_control_circle`], [`lemma_control_ends`], [`lemma_control_other_node`]: a value that
//!   rests on itself, an edge that reads the ends of blocks by items that do not stand a block
//!   apart, and a port or a body node that holds another node's values are refused by
//!   `extended_follows`, in every contract.
//! - [`lemma_control_group`]: of an edge that reads the reader's group, a row with a later row of
//!   the group is refused, in every contract, whoever shows the later one.
//! - [`lemma_control_other_request`]: `count` one more would take the row of another request; its
//!   length refuses it.
//! - [`lemma_control_one_less`]: `count` one less leaves out the row's own key.
//! - [`lemma_control_twice`], [`lemma_control_strange_key`]: the port shows the key of a step that
//!   the launch computes as well, or of another request.
//! - [`lemma_control_past_zero`], [`lemma_control_one_fewer`]: the port shows one member fewer than
//!   was stored, with the right `count`: the first key taken is then of a row before row 0,
//!   whatever step the names give there, or of another request's row.
//! - [`lemma_control_names_stop`]: port 1 has no name, or another step's, for a key that it does
//!   not show and a row computes.
//! - [`lemma_control_one_more_shown`], [`lemma_control_one_more`]: the port shows one member more,
//!   under its right name: the key of a row of the launch. The edge refuses it, since what a port
//!   shows is from before the launch; and so does the run, whatever the binding says: the port
//!   would have to hold, before the launch, a value that the launch computes.
//! - [`lemma_fault_passes`], [`lemma_fault_stays`]: a fault of row 0 is a fault of row 1's
//!   attention, and none of row 2's.
//! - [`lemma_all_members`], [`lemma_all_members_bound`], [`lemma_all_members_out`]: where the port
//!   has all members, the operand is the port operand.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        dead_code,
        unused_imports,
        reason = "specs and proofs, erased by plain cargo"
    )
)]
use crate::execution::kernel_contract::carry_controls::stores::*;
use crate::execution::kernel_contract::carry_controls::*;
#[cfg(verus_keep_ghost)]
use crate::execution::kernel_contract::ends_group::{lemma_group_last, lemma_in_order};
#[cfg(verus_keep_ghost)]
use crate::execution::kernel_contract::miss::constant_affine;
use crate::execution::kernel_contract::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::View; // explicit: vstd's prelude also exports a `View` trait
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::*;
use vstd::prelude::*;

mod whole;

verus! {

/// `c + s * item + d * (item / 2)`: `item / 2` is 0 for the two rows of request A and 1 for the row
/// of request B.
#[verifier::opaque]
spec fn split(c: int, s: int, d: int) -> Affine {
    Affine {
        linear: Linear {
            constant: c,
            terms: seq![(s, Var::Dim(DimId(0))), (d, Var::ItemDiv(2))],
            stride_terms: Seq::empty(),
        },
        words: Seq::empty(),
    }
}

/// Every step of the request up to the reader's own.
spec fn so_far() -> DepWindow {
    DepWindow { edge: EdgeId(0), lo: 0, hi: None, pick: Pick::Each }
}

/// The attention's edge: the keys of those steps.
spec fn keys_read() -> Input {
    Input { source: nid(1, 0), window: so_far() }
}

/// `w` with the input, node 0, the key, node 1, and the attention, node 2; every value has one
/// element.
#[verifier::opaque]
spec fn on_rows(w: EvaluationContext) -> EvaluationContext {
    let nodes = IMap::empty().insert(
        nid(0, 0),
        GraphNode { op: OpId(1), inputs: Seq::empty() },
    ).insert(
        nid(1, 0),
        GraphNode { op: OpId(0), inputs: seq![Input { source: nid(0, 0), window: now() }] },
    ).insert(nid(2, 0), GraphNode { op: OpId(2), inputs: seq![keys_read()] });
    let kinds = IMap::empty().insert(OpId(0), OpKind::Continuous).insert(
        OpId(1),
        OpKind::ClientInput,
    ).insert(OpId(2), OpKind::Continuous);
    let stages = IMap::empty().insert(
        StageId(0),
        ISet::new(|n: GraphNodeId| n == nid(0, 0) || n == nid(1, 0) || n == nid(2, 0)),
    );
    let hist = PaddingSpec { pad: None, padded: IMap::empty() };
    EvaluationContext {
        operator_graph: OperatorGraph {
            nodes,
            kinds,
            stages,
            padding: hist,
            lens: |v: ValueId| 1nat,
            ..w.operator_graph
        },
        step_graph: chain(),
        ..w
    }
}

/// The contract whose attention counts `count` keys at a row, of which port 1 shows `had`.
#[verifier::opaque]
spec fn rows(count: Affine, had: Affine) -> KernelContract {
    let one = constant_affine(1);
    KernelContract {
        events: Seq::empty(),
        items: constant_affine(3),
        inputs: seq![port(byte_at(0, 1), one), port(byte_at(3, 0), had)],
        body: seq![
            BodyNode { op: OpId(0), args: seq![Operand::Input(0)], len: one },
            BodyNode { op: OpId(2), args: seq![keys(count)], len: one },
        ],
        outputs: seq![out(byte_at(4, 1), Operand::Body(0))],
    }
}

/// The attention's operand: the keys of port 1, then those that body node 0 computed.
spec fn keys(count: Affine) -> Operand {
    Operand::Extended { init: 1, body: 0, count, own: up_to_reader() }
}

spec fn named(node: GraphNodeId, group: Affine, index: Affine) -> TargetName {
    TargetName { node, group, index, element: elem_affine(), pin: no_pin() }
}

/// The step of each name `(group, index)`. A row's step has the name `(-2, row)` for request A and
/// `(-3, 1)` for B; by its place in the request it is `(0, place)` for A and `(1, place)` for B, as
/// the next launch asks for its key. The others serve the controls: a row before row 0 and B's row
/// before A's (groups -1 and -4), and lists of request A with one wrong name or an end too early
/// (groups 2 to 5).
spec fn named_step(group: int, index: int) -> Option<StepId> {
    let own = StepId(index as nat);
    if group == -2 && 0 <= index < 2 {
        Some(StepId((index + 1) as nat))
    } else if (group == -3 && index == 1) || (group == 1 && index == 0) || (group == -4 && index
        == 0) {
        Some(StepId(4))
    } else if (group == 0 && 0 <= index < 3) || (group == -1 && 0 <= index < 2) {
        Some(own)
    } else if group == 2 && 0 <= index < 3 {
        Some(
            if index == 0 {
                StepId(1)
            } else {
                own
            },
        )
    } else if group == 3 && 0 <= index < 3 {
        Some(
            if index == 0 {
                StepId(4)
            } else {
                own
            },
        )
    } else if group == 4 && 0 <= index < 3 {
        Some(
            if index == 1 {
                StepId(2)
            } else {
                own
            },
        )
    } else if group == 5 && index == 0 {
        Some(own)
    } else {
        None
    }
}

#[verifier::opaque]
spec fn launch_names() -> Names {
    IMap::new(
        |x: ItemKey| named_step(x.group, x.index) is Some,
        |x: ItemKey| named_step(x.group, x.index).unwrap(),
    )
}

/// The member's place, as a term.
#[verifier::opaque]
spec fn place() -> Affine {
    Affine {
        linear: Linear {
            constant: 0,
            terms: seq![(1int, Var::Dim(DimId(1)))],
            stride_terms: Seq::empty(),
        },
        words: Seq::empty(),
    }
}

/// Its binding: `group` of a row's name, and `list`, the group of the names of port 1, whose member
/// `j` has the index `j`.
#[verifier::opaque]
spec fn rows_bound(group: Affine, list: Affine) -> Binding {
    Binding {
        body_nodes: seq![nid(1, 0), nid(2, 0)],
        item_group: group,
        item_index: split(0, 1, -1),
        inputs: seq![named(nid(0, 0), group, split(0, 1, -1)), named(nid(1, 0), list, place())],
        outputs: seq![named(nid(1, 0), group, split(0, 1, -1))],
    }
}

/// `count` as it should be: 2 and 3 keys for request A, 1 for B.
spec fn counted() -> Affine {
    split(2, 1, -3)
}

/// What port 1 should show: one key to the rows of A, none to B's.
spec fn shown() -> Affine {
    split(1, 0, -1)
}

/// The rows as they should be: A, A, B.
spec fn in_order() -> Affine {
    split(-2, 0, -1)
}

/// The lists of keys as they should be: request A's for rows 0 and 1, B's for row 2.
spec fn by_request() -> Affine {
    split(0, 0, 1)
}

/// The contract and its binding as they should be.
spec fn right_rows() -> KernelContract {
    rows(counted(), shown())
}

spec fn right_bound() -> Binding {
    rows_bound(in_order(), by_request())
}

/// The step of row `t`.
spec fn step_of(t: int) -> StepId {
    if t == 2 {
        StepId(4)
    } else {
        StepId((t + 1) as nat)
    }
}

/// Row `t`, of step `s`, as the binding sees it.
spec fn row_at(m: Mem, t: int, s: StepId) -> ItemContext {
    ItemContext { args: piece_args(), names: launch_names(), m, i: t, s }
}

/// The parts of the contract.
proof fn lemma_contract(count: Affine, had: Affine)
    ensures
        ({
            let k = rows(count, had);
            &&& k.items == constant_affine(3) && k.events.len() == 0
            &&& k.inputs.len() == 2 && k.body.len() == 2 && k.outputs.len() == 1
            &&& k.inputs[0] == port(byte_at(0, 1), constant_affine(1))
            &&& k.inputs[1] == port(byte_at(3, 0), had)
            &&& k.body[0].op == OpId(0) && k.body[0].len == constant_affine(1)
            &&& k.body[0].args.len() == 1 && k.body[0].args[0] == Operand::Input(0)
            &&& k.body[1].op == OpId(2) && k.body[1].len == constant_affine(1)
            &&& k.body[1].args.len() == 1 && k.body[1].args[0] == keys(count)
            &&& k.outputs[0] == out(byte_at(4, 1), Operand::Body(0))
        }),
{
    reveal(rows);
}

/// The parts of the binding.
proof fn lemma_bound(group: Affine, list: Affine)
    ensures
        ({
            let b = rows_bound(group, list);
            &&& b.body_nodes.len() == 2 && b.inputs.len() == 2 && b.outputs.len() == 1
            &&& b.body_nodes[0] == nid(1, 0) && b.body_nodes[1] == nid(2, 0)
            &&& b.item_group == group && b.item_index == split(0, 1, -1)
            &&& b.inputs[0] == named(nid(0, 0), group, split(0, 1, -1))
            &&& b.inputs[1] == named(nid(1, 0), list, place())
            &&& b.outputs[0] == named(nid(1, 0), group, split(0, 1, -1))
        }),
{
    reveal(rows_bound);
}

/// The parts of the graph.
proof fn lemma_rows_graph(w: EvaluationContext)
    ensures
        ({
            let g = on_rows(w).operator_graph;
            &&& on_rows(w).step_graph == chain() && g.padding.pad is None
            &&& g.nodes.contains_key(nid(1, 0)) && g.nodes[nid(1, 0)].op == OpId(0)
            &&& g.nodes[nid(1, 0)].inputs == seq![Input { source: nid(0, 0), window: now() }]
            &&& g.nodes.contains_key(nid(2, 0)) && g.nodes[nid(2, 0)].op == OpId(2)
            &&& g.nodes[nid(2, 0)].inputs == seq![keys_read()]
            &&& g.kinds.contains_key(OpId(0)) && g.kinds[OpId(0)] is Continuous
            &&& g.kinds.contains_key(OpId(2)) && g.kinds[OpId(2)] is Continuous
            &&& g.stages.contains_key(StageId(0))
            &&& g.stages[StageId(0)].contains(nid(1, 0)) && g.stages[StageId(0)].contains(nid(2, 0))
            &&& forall|v: ValueId| #[trigger] (g.lens)(v) == 1
        }),
        chain().steps.len() == 5,
        forall|t: int| 0 <= t < 5 ==> (#[trigger] chain().steps[t]).stage == StageId(0),
{
    reveal(on_rows);
    reveal(chain);
    assert(nid(0, 0) != nid(1, 0) && nid(0, 0) != nid(2, 0) && nid(1, 0) != nid(2, 0));
}

/// A split term's value.
proof fn lemma_split(m: Mem, pt: Point)
    requires
        pt.len() >= 1,
    ensures
        forall|c: int, s: int, d: int| #[trigger]
            eval_affine(m, piece_args(), pt, split(c, s, d)) == Some(
                c + s * pt[0] + d * (pt[0] / 2),
            ),
{
    reveal(split);
    let args = piece_args();
    reveal_with_fuel(sum_terms, 3);
    reveal_with_fuel(sum_strides, 1);
    reveal_with_fuel(sum_words, 1);
    assert forall|c: int, s: int, d: int| #[trigger]
        eval_affine(m, args, pt, split(c, s, d)) == Some(c + s * pt[0] + d * (pt[0] / 2)) by {
        let l = split(c, s, d).linear;
        assert(l.terms.len() == 2 && l.terms[0] == (s, Var::Dim(DimId(0))) && l.terms[1] == (
            d,
            Var::ItemDiv(2),
        ) && l.stride_terms.len() == 0);
        assert(var_val(args, pt, l.terms[0].1) == Some(pt[0]));
        assert(var_val(args, pt, l.terms[1].1) == Some(pt[0] / 2));
        assert(sum_terms(args, pt, l.terms, 0) == Some(0int));
        assert(sum_terms(args, pt, l.terms, 1) == Some(0 + s * pt[0]));
        assert(sum_terms(args, pt, l.terms, 2) == Some(0 + s * pt[0] + d * (pt[0] / 2)));
        assert(sum_strides(args, pt, l.stride_terms, 0) == Some(0int));
        assert(eval_linear(args, pt, l) == Some(c + s * pt[0] + d * (pt[0] / 2)));
        assert(sum_words(m, args, pt, split(c, s, d).words, 0) == Some(0int));
    }
}

/// How many members the ports have at row `t`, and what the operand's term is worth.
proof fn lemma_row_counts(m: Mem, count: (int, int, int), had: (int, int, int), t: int)
    ensures
        ({
            let k = rows(split(count.0, count.1, count.2), split(had.0, had.1, had.2));
            let shows = had.0 + had.1 * t + had.2 * (t / 2);
            &&& member_count(m, piece_args(), k.inputs[0], t) == 1
            &&& members_defined(m, piece_args(), k.inputs[0], t)
            &&& member_count(m, piece_args(), k.inputs[1], t) == shows
            &&& members_defined(m, piece_args(), k.inputs[1], t) == (shows >= 0)
            &&& carry_eval(m, piece_args(), k, 1, split(count.0, count.1, count.2), t) == Some(
                count.0 + count.1 * t + count.2 * (t / 2),
            )
            &&& carry_eval(m, piece_args(), k, 1, up_to_reader().last, t) == Some(t)
            &&& up_to_reader().every == 1
        }),
        // The items in the words of the row lemmas: a product with a number that hides its worth is
        // what made each of them dear.
        forall|last: int, n: int, j: int| #[trigger]
            extended_item(last, up_to_reader().every, n, j) == last + 1 - n + j,
{
    assert forall|last: int, n: int, j: int| #[trigger]
        extended_item(last, up_to_reader().every, n, j) == last + 1 - n + j by {
        lemma_up_to_reader_form();
        lemma_one_apart(last, up_to_reader().every, n, j);
    }
    lemma_up_to_reader(
        rows(split(count.0, count.1, count.2), split(had.0, had.1, had.2)),
        piece_args(),
        m,
        1,
        t,
    );
    reveal(carry_eval);
    lemma_no_pin();
    lemma_contract(split(count.0, count.1, count.2), split(had.0, had.1, had.2));
    lemma_terms(m, seq![t]);
    lemma_split(m, seq![t]);
}

/// What the names give.
proof fn lemma_named(group: int, index: int)
    ensures
        ({
            let key = ItemKey { group, index };
            &&& launch_names().contains_key(key) == (named_step(group, index) is Some)
            &&& named_step(group, index) matches Some(s) ==> launch_names()[key] == s
        }),
{
    reveal(launch_names);
}

/// The value of `node` at a step, if there is one.
spec fn value_at_step(s: Option<StepId>, node: GraphNodeId) -> Option<ValueId> {
    match s {
        Some(step) => Some(ValueId { step, node }),
        None => None,
    }
}

/// Row `t`'s step is the one that its name has, and port 0 shows the input of that step.
proof fn lemma_row_step(m: Mem, group: (int, int, int), list: Affine, t: int)
    ensures
        ({
            let b = rows_bound(split(group.0, group.1, group.2), list);
            let s = named_step(group.0 + group.1 * t + group.2 * (t / 2), t - t / 2);
            &&& item_step(m, piece_args(), launch_names(), b, t) == s
            &&& member_id(m, piece_args(), launch_names(), b.inputs[0], t, 0) == value_at_step(
                s,
                nid(0, 0),
            )
        }),
{
    lemma_no_pin();
    lemma_bound(split(group.0, group.1, group.2), list);
    lemma_split(m, seq![t]);
    lemma_split(m, seq![t, 0int]);
    lemma_named(group.0 + group.1 * t + group.2 * (t / 2), t - t / 2);
}

/// Port 1 names member `j` of row `t` as its list does.
proof fn lemma_listed(m: Mem, group: Affine, list: (int, int, int), t: int, j: int)
    ensures
        member_id(
            m,
            piece_args(),
            launch_names(),
            rows_bound(group, split(list.0, list.1, list.2)).inputs[1],
            t,
            j,
        ) == value_at_step(named_step(list.0 + list.1 * t + list.2 * (t / 2), j), nid(1, 0)),
{
    let (args, pt) = (piece_args(), seq![t, j]);
    lemma_no_pin();
    lemma_bound(group, split(list.0, list.1, list.2));
    lemma_split(m, pt);
    lemma_named(list.0 + list.1 * t + list.2 * (t / 2), j);
    assert(eval_affine(m, args, pt, place()) == Some(j)) by {
        reveal(place);
        reveal_with_fuel(sum_terms, 2);
        reveal_with_fuel(sum_strides, 1);
        reveal_with_fuel(sum_words, 1);
        let l = place().linear;
        assert(var_val(args, pt, l.terms[0].1) == Some(j));
        assert(sum_terms(args, pt, l.terms, 1) == Some(0 + 1 * j));
        assert(sum_strides(args, pt, l.stride_terms, 0) == Some(0int));
        assert(eval_linear(args, pt, l) == Some(j));
        assert(sum_words(m, args, pt, place().words, 0) == Some(0int));
    }
}

/// What row `t` is, and what port 0 shows it, in the binding as it should be.
proof fn lemma_row(m: Mem, t: int)
    requires
        0 <= t < 3,
    ensures
        item_step(m, piece_args(), launch_names(), right_bound(), t) == Some(step_of(t)),
        member_id(m, piece_args(), launch_names(), right_bound().inputs[0], t, 0) == Some(
            ValueId { step: step_of(t), node: nid(0, 0) },
        ),
{
    lemma_row_step(m, (-2, 0, -1), by_request(), t);
    assert(t == 0 || t == 1 || t == 2);
}

/// Port 1's names there: place `j` of request A is step `j`, whether the port shows it or a row
/// computes it; the one place of request B is step 4.
proof fn lemma_row_list(m: Mem, t: int, j: int)
    requires
        0 <= t < 3 && 0 <= j < 3 && (t == 2 ==> j == 0),
    ensures
        member_id(m, piece_args(), launch_names(), right_bound().inputs[1], t, j) == Some(
            ValueId {
                step: if t == 2 {
                    StepId(4)
                } else {
                    StepId(j as nat)
                },
                node: nid(1, 0),
            },
        ),
{
    lemma_listed(m, in_order(), (0, 0, 1), t, j);
    assert(t == 0 || t == 1 || t == 2);
}

/// How far back the steps of request A reach.
proof fn lemma_depth(s: nat)
    requires
        s < 4,
    ensures
        depth(chain(), StepId(s), EdgeId(0)) == s,
    decreases s,
{
    reveal(chain);
    reveal_with_fuel(depth, 2);
    if s > 0 {
        lemma_depth((s - 1) as nat);
        assert(parent(chain(), StepId(s), EdgeId(0)) == Some(StepId((s - 1) as nat)));
    } else {
        assert(parent(chain(), StepId(s), EdgeId(0)) is None);
    }
}

/// The attention's window at each row: the request's steps so far.
proof fn lemma_so_far()
    ensures
        window_steps(chain(), StepId(1), so_far()) == seq![StepId(0), StepId(1)],
        window_steps(chain(), StepId(2), so_far()) == seq![StepId(0), StepId(1), StepId(2)],
        window_steps(chain(), StepId(4), so_far()) == seq![StepId(4)],
{
    let (d, e) = (chain(), EdgeId(0));
    lemma_depth(1);
    lemma_depth(2);
    lemma_back(1, 0);
    lemma_back(1, 1);
    lemma_back(2, 0);
    lemma_back(2, 1);
    lemma_back(2, 2);
    let (one, two) = (window_steps(d, StepId(1), so_far()), window_steps(d, StepId(2), so_far()));
    assert(one.len() == 2 && one[0] == StepId(0) && one[1] == StepId(1));
    assert(one =~= seq![StepId(0), StepId(1)]);
    assert(two.len() == 3 && two[0] == StepId(0) && two[1] == StepId(1) && two[2] == StepId(2));
    assert(two =~= seq![StepId(0), StepId(1), StepId(2)]);
    assert(depth(d, StepId(4), e) == 0) by {
        reveal(chain);
        reveal_with_fuel(depth, 2);
        assert(parent(d, StepId(4), e) is None);
    }
    assert(ancestor(d, StepId(4), e, 0) == Some(StepId(4))) by {
        reveal_with_fuel(ancestor, 1);
    }
    assert(window_steps(d, StepId(4), so_far()) =~= seq![StepId(4)]);
}

/// The steps up to that of row `t`, its own among them.
spec fn window_at(t: int) -> Seq<StepId> {
    Seq::new(
        (if t == 2 {
            1
        } else {
            t + 2
        }) as nat,
        |j: int|
            if t == 2 {
                StepId(4)
            } else {
                StepId(j as nat)
            },
    )
}

proof fn lemma_window_at(t: int)
    requires
        0 <= t < 3,
    ensures
        window_steps(chain(), step_of(t), so_far()) == window_at(t),
{
    lemma_so_far();
    assert(window_steps(chain(), step_of(t), so_far()) =~= window_at(t));
}

/// The one fact of the graph that a window needs.
proof fn lemma_on_chain(w: EvaluationContext)
    ensures
        on_rows(w).step_graph == chain(),
{
    reveal(on_rows);
}

/// What a term of three numbers is worth at row `t`.
spec fn worth(c: (int, int, int), t: int) -> int {
    c.0 + c.1 * t + c.2 * (t / 2)
}

/// The key's window: the row's own step.
proof fn lemma_own(s: StepId)
    ensures
        window_steps(chain(), s, now()) == seq![s],
{
    reveal_with_fuel(ancestor, 1);
    assert(window_steps(chain(), s, now()) =~= seq![s]);
}

/// The clause of an operand up to the reader, in plain numbers: the port has `had` members, the
/// operand `n`, and the window the steps `ws`.
#[verifier::opaque]
spec fn members_right(
    gi: Input,
    k: KernelContract,
    b: Binding,
    x: ItemContext,
    o: Operand,
    of: (int, int, Seq<StepId>),
) -> bool {
    let (had, n, ws) = of;
    &&& 0 <= had <= n == ws.len() && (had < n ==> n - had <= x.i + 1)
    &&& forall|j: int|
        0 <= j < n ==> #[trigger] member_id(
            x.m,
            x.args,
            x.names,
            b.inputs[o->Extended_init as int],
            x.i,
            j,
        ) == Some(ValueId { step: ws[j], node: gi.source })
    &&& forall|j: int|
        had <= j < n ==> item_step(x.m, x.args, x.names, b, x.i + 1 - n + j) == Some(
            #[trigger] ws[j],
        )
    &&& forall|j: int, h: int|
        0 <= j < had && 0 <= h < item_count(x.m, x.args, k) ==> #[trigger] item_step(
            x.m,
            x.args,
            x.names,
            b,
            h,
        ) != Some(#[trigger] ws[j])
}

/// What the core accepts is right in plain numbers.
proof fn lemma_right_of_exact(
    w: EvaluationContext,
    gi: Input,
    k: KernelContract,
    b: Binding,
    x: ItemContext,
    o: Operand,
    of: (int, int, Seq<StepId>),
)
    requires
        !(gi.window.pick is Group),
        o matches Operand::Extended { init, count, own, .. } && own.every == 1 && carry_eval(
            x.m,
            x.args,
            k,
            init,
            count,
            x.i,
        ) == Some(of.1) && carry_eval(x.m, x.args, k, init, own.last, x.i) == Some(x.i)
            && member_count(x.m, x.args, k.inputs[init as int], x.i) == of.0,
        window_steps(w.step_graph, x.s, gi.window) == of.2,
        extended_members_exact(w, gi, k, b, x, o),
    ensures
        members_right(gi, k, b, x, o, of),
{
    reveal(extended_members_exact);
    reveal(members_right);
    let (n, ws, every) = (of.1, of.2, o->own.every);
    if of.0 < n {
        lemma_one_apart(x.i, every, n, of.0);
    }
    assert forall|j: int| of.0 <= j < n implies item_step(x.m, x.args, x.names, b, x.i + 1 - n + j)
        == Some(#[trigger] ws[j]) by {
        lemma_one_apart(x.i, every, n, j);
        assert(extended_item(x.i, every, n, j) == x.i + 1 - n + j);
    }
}

/// And the core accepts what is right in plain numbers.
proof fn lemma_exact_of_right(
    w: EvaluationContext,
    gi: Input,
    k: KernelContract,
    b: Binding,
    x: ItemContext,
    o: Operand,
    of: (int, int, Seq<StepId>),
)
    requires
        !(gi.window.pick is Group),
        o matches Operand::Extended { init, count, own, .. } && own.every == 1 && carry_eval(
            x.m,
            x.args,
            k,
            init,
            count,
            x.i,
        ) == Some(of.1) && carry_eval(x.m, x.args, k, init, own.last, x.i) == Some(x.i)
            && member_count(x.m, x.args, k.inputs[init as int], x.i) == of.0,
        window_steps(w.step_graph, x.s, gi.window) == of.2,
        members_right(gi, k, b, x, o, of),
    ensures
        extended_members_exact(w, gi, k, b, x, o),
{
    reveal(extended_members_exact);
    reveal(members_right);
    let (n, ws, every) = (of.1, of.2, o->own.every);
    if of.0 < n {
        lemma_one_apart(x.i, every, n, of.0);
    }
    assert forall|j: int| of.0 <= j < n implies item_step(
        x.m,
        x.args,
        x.names,
        b,
        #[trigger] extended_item(x.i, every, n, j),
    ) == Some(ws[j]) by {
        lemma_one_apart(x.i, every, n, j);
    }
}

/// `members_right` is what the core asks.
proof fn lemma_members_right(
    w: EvaluationContext,
    gi: Input,
    k: KernelContract,
    b: Binding,
    x: ItemContext,
    o: Operand,
    of: (int, int, Seq<StepId>),
)
    requires
        !(gi.window.pick is Group),
        o matches Operand::Extended { init, count, own, .. } && own.every == 1 && carry_eval(
            x.m,
            x.args,
            k,
            init,
            count,
            x.i,
        ) == Some(of.1) && carry_eval(x.m, x.args, k, init, own.last, x.i) == Some(x.i)
            && member_count(x.m, x.args, k.inputs[init as int], x.i) == of.0,
        window_steps(w.step_graph, x.s, gi.window) == of.2,
    ensures
        extended_members_exact(w, gi, k, b, x, o) == members_right(gi, k, b, x, o, of),
{
    if extended_members_exact(w, gi, k, b, x, o) {
        lemma_right_of_exact(w, gi, k, b, x, o, of);
    }
    if members_right(gi, k, b, x, o, of) {
        lemma_exact_of_right(w, gi, k, b, x, o, of);
    }
}

/// `lemma_members_right` at row `t` of the example, which has the step of row `r`.
proof fn lemma_row_right(
    w: EvaluationContext,
    m: Mem,
    count: (int, int, int),
    had: (int, int, int),
    b: Binding,
    t: int,
    r: int,
)
    requires
        0 <= r < 3,
    ensures
        ({
            let (c, h) = (split(count.0, count.1, count.2), split(had.0, had.1, had.2));
            let x = row_at(m, t, step_of(r));
            extended_members_exact(on_rows(w), keys_read(), rows(c, h), b, x, keys(c))
                == members_right(
                keys_read(),
                rows(c, h),
                b,
                x,
                keys(c),
                (worth(had, t), worth(count, t), window_at(r)),
            )
        }),
{
    let (c, h) = (split(count.0, count.1, count.2), split(had.0, had.1, had.2));
    lemma_on_chain(w);
    lemma_window_at(r);
    lemma_row_counts(m, count, had, t);
    lemma_members_right(
        on_rows(w),
        keys_read(),
        rows(c, h),
        b,
        row_at(m, t, step_of(r)),
        keys(c),
        (worth(had, t), worth(count, t), window_at(r)),
    );
}

/// Port 1 names every key of row `t`'s window at its place.
proof fn lemma_keys_named(m: Mem, t: int)
    requires
        0 <= t < 3,
    ensures
        forall|j: int|
            0 <= j < window_at(t).len() ==> #[trigger] member_id(
                m,
                piece_args(),
                launch_names(),
                right_bound().inputs[1],
                t,
                j,
            ) == Some(ValueId { step: window_at(t)[j], node: nid(1, 0) }),
{
    assert forall|j: int| 0 <= j < window_at(t).len() implies #[trigger] member_id(
        m,
        piece_args(),
        launch_names(),
        right_bound().inputs[1],
        t,
        j,
    ) == Some(ValueId { step: window_at(t)[j], node: nid(1, 0) }) by {
        lemma_row_list(m, t, j);
    }
}

/// The keys that port 1 shows row `t`: those of its request from before the launch.
spec fn keys_shown(t: int) -> int {
    if t == 2 {
        0
    } else {
        1
    }
}

/// Past them, place `j` of the window is the step of the row that stands as far before row `t`;
/// and what the port shows is the step of no row.
proof fn lemma_keys_steps(m: Mem, t: int)
    requires
        0 <= t < 3,
    ensures
        forall|j: int|
            keys_shown(t) <= j < window_at(t).len() ==> item_step(
                m,
                piece_args(),
                launch_names(),
                right_bound(),
                t + 1 - window_at(t).len() + j,
            ) == Some(#[trigger] window_at(t)[j]),
        forall|j: int, h: int|
            0 <= j < keys_shown(t) && 0 <= h < 3 ==> #[trigger] item_step(
                m,
                piece_args(),
                launch_names(),
                right_bound(),
                h,
            ) != Some(#[trigger] window_at(t)[j]),
{
    let n = window_at(t).len();
    assert forall|j: int| keys_shown(t) <= j < n implies item_step(
        m,
        piece_args(),
        launch_names(),
        right_bound(),
        t + 1 - n + j,
    ) == Some(#[trigger] window_at(t)[j]) by {
        lemma_row(m, t + 1 - n + j);
    }
    assert forall|j: int, h: int| 0 <= j < keys_shown(t) && 0 <= h < 3 implies #[trigger] item_step(
        m,
        piece_args(),
        launch_names(),
        right_bound(),
        h,
    ) != Some(#[trigger] window_at(t)[j]) by {
        lemma_row(m, h);
    }
}

/// The keys of row `t` are right in plain numbers.
proof fn lemma_keys_right(m: Mem, t: int)
    requires
        0 <= t < 3,
    ensures
        members_right(
            keys_read(),
            right_rows(),
            right_bound(),
            row_at(m, t, step_of(t)),
            keys(counted()),
            (keys_shown(t), window_at(t).len() as int, window_at(t)),
        ),
{
    lemma_three_rows(m, counted(), shown());
    lemma_keys_named(m, t);
    lemma_keys_steps(m, t);
    reveal(members_right);
}

/// **Two rows of one request and one of another meet the attention's edge**: rows 0 and 1 take the
/// stored key and the keys up to their own, row 2 its own alone.
proof fn lemma_keys_exact(w: EvaluationContext, m: Mem, t: int)
    requires
        0 <= t < 3,
    ensures
        extended_members_exact(
            on_rows(w),
            keys_read(),
            right_rows(),
            right_bound(),
            row_at(m, t, step_of(t)),
            keys(counted()),
        ),
{
    lemma_keys_right(m, t);
    lemma_row_right(w, m, (2, 1, -3), (1, 0, -1), right_bound(), t, t);
    assert(worth((2, 1, -3), t) == window_at(t).len() && worth((1, 0, -1), t) == keys_shown(t));
}

/// Every operand of every row reads what the graph says.
proof fn lemma_row_reads(w: EvaluationContext, m: Mem, t: int, bi: int)
    requires
        0 <= t < 3 && 0 <= bi < 2,
    ensures
        members_exact(
            on_rows(w),
            right_rows(),
            right_bound(),
            piece_args(),
            launch_names(),
            m,
            t,
            bi,
            0,
        ),
{
    lemma_contract(counted(), shown());
    lemma_bound(in_order(), by_request());
    lemma_rows_graph(w);
    lemma_row(m, t);
    if bi == 0 {
        lemma_own(step_of(t));
        lemma_row_counts(m, (2, 1, -3), (1, 0, -1), t);
    } else {
        lemma_keys_exact(w, m, t);
    }
}

/// The tensors of an operand up to the reader, in plain numbers.
proof fn lemma_vals_up_to_reader(
    k: KernelContract,
    ev: UnitEvent,
    ins: Seq<Seq<Tensor>>,
    i: int,
    o: Operand,
    n: int,
    j: int,
)
    requires
        o matches Operand::Extended { init, count, own, .. } && own.every == 1 && carry_eval(
            entry(ev),
            ev.args,
            k,
            init,
            count,
            i,
        ) == Some(n) && carry_eval(entry(ev), ev.args, k, init, own.last, i) == Some(i)
            && ins[init as int].len() <= n,
    ensures
        ({
            let (vals, had) = (operand_vals(k, ev, ins, i, o), ins[o->Extended_init as int]);
            &&& vals.len() == n
            &&& 0 <= j < n ==> vals[j] == if j < had.len() {
                had[j]
            } else {
                ev.body_values[(i + 1 - n + j, o->Extended_body as int)]
            }
        }),
{
    reveal(extended_vals);
    lemma_one_apart(i, o->own.every, n, j);
}

/// Member `j` of what row `t` takes: a stored key, or that of the row as far before it.
proof fn lemma_row_val(ev: UnitEvent, ins: Seq<Seq<Tensor>>, t: int, j: int)
    requires
        0 <= t < 3 && ev.args == piece_args(),
        ins[1].len() == member_count(entry(ev), ev.args, right_rows().inputs[1], t),
    ensures
        ({
            let vals = operand_vals(right_rows(), ev, ins, t, keys(counted()));
            let n = window_at(t).len() as int;
            &&& vals.len() == n
            &&& 0 <= j < n ==> vals[j] == if j < keys_shown(t) {
                ins[1][j]
            } else {
                ev.body_values[(t + 1 - n + j, 0)]
            }
        }),
{
    lemma_row_counts(entry(ev), (2, 1, -3), (1, 0, -1), t);
    lemma_vals_up_to_reader(right_rows(), ev, ins, t, keys(counted()), worth((2, 1, -3), t), j);
}

/// **The keys that each row takes**: row 0 the stored one and its own, row 1 the stored one, row
/// 0's and its own, row 2 its own.
proof fn lemma_row_takes(ev: UnitEvent, ins: Seq<Seq<Tensor>>, t: int)
    requires
        0 <= t < 3 && ev.args == piece_args(),
        ins[1].len() == member_count(entry(ev), ev.args, right_rows().inputs[1], t),
    ensures
        operand_vals(right_rows(), ev, ins, t, keys(counted())) == (if t == 0 {
            seq![ins[1][0], ev.body_values[(0, 0)]]
        } else if t == 1 {
            seq![ins[1][0], ev.body_values[(0, 0)], ev.body_values[(1, 0)]]
        } else {
            seq![ev.body_values[(2, 0)]]
        }),
{
    hide(member_count);
    hide(operand_vals);
    lemma_row_val(ev, ins, t, 0);
    lemma_row_val(ev, ins, t, 1);
    lemma_row_val(ev, ins, t, 2);
    let vals = operand_vals(right_rows(), ev, ins, t, keys(counted()));
    if t == 0 {
        assert(vals =~= seq![ins[1][0], ev.body_values[(0, 0)]]);
    } else if t == 1 {
        assert(vals =~= seq![ins[1][0], ev.body_values[(0, 0)], ev.body_values[(1, 0)]]);
    } else {
        assert(vals =~= seq![ev.body_values[(2, 0)]]);
    }
}

// ---------------------------------------------------------------- What the binding accepts, clause
// by clause
/// The contract has three rows.
proof fn lemma_three_rows(m: Mem, count: Affine, had: Affine)
    ensures
        item_count(m, piece_args(), rows(count, had)) == 3,
        eval_affine(m, piece_args(), Seq::empty(), rows(count, had).items) == Some(3int),
{
    lemma_contract(count, had);
    lemma_terms(m, Seq::empty());
}

/// Port `p` at row `t`: one member at most, which has one element with a point, and a name.
proof fn lemma_port_at(m: Mem, t: int, p: int)
    requires
        0 <= t < 3 && 0 <= p < 2,
    ensures
        ({
            let (k, args) = (right_rows(), piece_args());
            &&& 0 <= member_count(m, args, k.inputs[p], t) <= 1
            &&& members_defined(m, args, k.inputs[p], t)
            &&& member_len_defined(args, k.inputs[p].view, t, 0)
            &&& member_len(args, k.inputs[p].view, t, 0) == 1
            &&& has_point(m, args, k.inputs[p].view, t, 0, 0)
            &&& member_id(m, args, launch_names(), right_bound().inputs[p], t, 0) is Some
        }),
{
    lemma_contract(counted(), shown());
    lemma_row_counts(m, (2, 1, -3), (1, 0, -1), t);
    lemma_row(m, t);
    lemma_row_list(m, t, 0);
    if p == 0 {
        lemma_view(m, 0, 1, t);
    } else {
        lemma_view(m, 3, 0, t);
    }
}

/// Every count is defined.
proof fn lemma_rows_counted(m: Mem)
    ensures
        counts_defined(right_rows(), piece_args(), m),
{
    hide(constant_affine);
    hide(eval_linear);
    hide(eval_affine);
    hide(item_count);
    hide(member_count);
    hide(member_len_defined);
    hide(members_defined);
    let (k, args) = (right_rows(), piece_args());
    lemma_contract(counted(), shown());
    lemma_three_rows(m, counted(), shown());
    assert forall|i: int, p: int| 0 <= i < 3 && 0 <= p < 2 implies #[trigger] members_defined(
        m,
        args,
        k.inputs[p],
        i,
    ) by {
        lemma_port_at(m, i, p);
    }
    assert forall|i: int, p: int, j: int|
        0 <= i < 3 && 0 <= p < 2 && 0 <= j < member_count(
            m,
            args,
            k.inputs[p],
            i,
        ) implies #[trigger] member_len_defined(args, k.inputs[p].view, i, j) by {
        lemma_port_at(m, i, p);
    }
    assert forall|i: int, bi: int, a: int|
        0 <= i < 3 && 0 <= bi < 2 && 0 <= a
            < k.body[bi].args.len() implies #[trigger] operand_defined(
        m,
        args,
        k,
        k.body[bi].args[a],
        i,
    ) by {
        lemma_row_counts(m, (2, 1, -3), (1, 0, -1), i);
        assert(a == 0);
    }
}

/// The ports' part of the coverage.
proof fn lemma_rows_ports(w: EvaluationContext, m: Mem)
    ensures
        cover_ports(on_rows(w), right_rows(), right_bound(), piece_args(), launch_names(), m),
{
    hide(constant_affine);
    hide(eval_affine);
    hide(eval_linear);
    hide(has_point);
    hide(item_count);
    hide(member_count);
    hide(member_id);
    hide(member_len);
    let (k, b, args, names) = (right_rows(), right_bound(), piece_args(), launch_names());
    lemma_contract(counted(), shown());
    lemma_three_rows(m, counted(), shown());
    lemma_rows_graph(w);
    assert forall|i: int, p: int, j: int, e: int|
        0 <= i < 3 && 0 <= p < 2 && 0 <= j < member_count(m, args, k.inputs[p], i) && 0 <= e
            < member_len(args, k.inputs[p].view, i, j) implies #[trigger] has_point(
        m,
        args,
        k.inputs[p].view,
        i,
        j,
        e,
    ) by {
        lemma_port_at(m, i, p);
    }
    assert forall|i: int, p: int, j: int|
        #![trigger member_id(m, args, names, b.inputs[p], i, j)]
        0 <= i < 3 && 0 <= p < 2 && 0 <= j < member_count(
            m,
            args,
            k.inputs[p],
            i,
        ) implies match member_id(m, args, names, b.inputs[p], i, j) {
        Some(id) => member_len(args, k.inputs[p].view, i, j) == (on_rows(w).operator_graph.lens)(id)
            && member_len(args, k.inputs[p].view, i, j) > 0,
        None => false,
    } by {
        lemma_port_at(m, i, p);
    }
}

/// The body's part of it, and each row's step has both nodes and is no padding.
proof fn lemma_rows_body(w: EvaluationContext, m: Mem)
    ensures
        cover_body(on_rows(w), right_rows(), right_bound(), piece_args(), launch_names(), m),
        forall|i: int, bi: int|
            #![trigger body_value_id(m, piece_args(), launch_names(), right_bound(), i, bi)]
            0 <= i < 3 && 0 <= bi < 2 ==> match body_value_id(
                m,
                piece_args(),
                launch_names(),
                right_bound(),
                i,
                bi,
            ) {
                Some(id) => instantiated(on_rows(w).operator_graph, on_rows(w).step_graph, id)
                    && !is_pad(on_rows(w).operator_graph, on_rows(w).step_graph, id.step),
                None => false,
            },
{
    let (k, b, args, names) = (right_rows(), right_bound(), piece_args(), launch_names());
    lemma_contract(counted(), shown());
    lemma_bound(in_order(), by_request());
    lemma_three_rows(m, counted(), shown());
    lemma_rows_graph(w);
    assert forall|i: int, bi: int|
        #![trigger body_value_id(m, args, names, b, i, bi)]
        0 <= i < 3 && 0 <= bi < 2 implies match body_value_id(m, args, names, b, i, bi) {
        Some(id) => {
            &&& body_len(m, args, k, i, bi) == Some((on_rows(w).operator_graph.lens)(id) as int)
            &&& instantiated(on_rows(w).operator_graph, on_rows(w).step_graph, id)
            &&& !is_pad(on_rows(w).operator_graph, on_rows(w).step_graph, id.step)
        },
        None => false,
    } by {
        lemma_row(m, i);
        lemma_terms(m, seq![i]);
        assert(chain().steps[step_of(i).0 as int].stage == StageId(0));
    }
}

/// The outputs' part of it.
proof fn lemma_rows_outputs(w: EvaluationContext, m: Mem)
    ensures
        cover_outputs(on_rows(w), right_rows(), right_bound(), piece_args(), launch_names(), m),
{
    hide(in_box);
    hide(constant_affine);
    hide(eval_affine);
    hide(eval_linear);
    hide(has_point);
    hide(item_count);
    hide(item_step);
    hide(live_at);
    hide(member_len);
    hide(member_len_defined);
    hide(point_ok);
    let (k, b, args, names) = (right_rows(), right_bound(), piece_args(), launch_names());
    lemma_contract(counted(), shown());
    lemma_three_rows(m, counted(), shown());
    lemma_rows_graph(w);
    assert forall|o: int, i: int|
        #![trigger output_member_ids(m, args, names, k, b, o, i)]
        0 <= o < 1 && 0 <= i < 3 implies {
        let ids = output_member_ids(m, args, names, k, b, o, i);
        &&& ids.len() == 1 && ids[0] is Some
        &&& member_len_defined(args, k.outputs[o].view, i, 0)
        &&& member_len(args, k.outputs[o].view, i, 0) == 1
        &&& has_point(m, args, k.outputs[o].view, i, 0, 0)
    } by {
        lemma_row(m, i);
        lemma_view(m, 4, 1, i);
    }
    assert forall|o: int, i: int, j: int|
        0 <= o < 1 && 0 <= i < 3 && 0 <= j < output_member_ids(
            m,
            args,
            names,
            k,
            b,
            o,
            i,
        ).len() implies #[trigger] member_len_defined(args, k.outputs[o].view, i, j) by {
        assert(j == 0);
    }
    assert forall|o: int, pt: Point|
        0 <= o < 1 && #[trigger] point_ok(m, args, k.outputs[o].view, pt) implies pt.len() >= 2 && 0
        <= pt[0] < 3 && 0 <= pt[1] < output_member_ids(m, args, names, k, b, o, pt[0]).len() by {
        lemma_form(4, 1);
        assert(pt.len() == 3) by {
            reveal(in_box);
            reveal(point_ok);
        }
        lemma_point(m, 4, 1, pt);
    }
}

/// The coverage half of the binding.
proof fn lemma_rows_covered(w: EvaluationContext, m: Mem)
    ensures
        coverage_ok(on_rows(w), right_rows(), right_bound(), piece_args(), launch_names(), m),
{
    assert(views_shaped(right_rows()) && live_shaped(right_rows())) by {
        lemma_contract(counted(), shown());
        lemma_form(0, 1);
        lemma_form(3, 0);
        lemma_form(4, 1);
    }
    lemma_rows_counted(m);
    lemma_rows_ports(w, m);
    lemma_rows_body(w, m);
    lemma_rows_outputs(w, m);
}

/// The clauses that name the graph and the contract alone.
proof fn lemma_rows_follow(w: EvaluationContext)
    ensures
        forall|bi: int|
            0 <= bi < 2 ==> #[trigger] operand_follows(
                on_rows(w).operator_graph,
                right_rows(),
                right_bound(),
                bi,
                0,
            ),
        output_follows(right_rows(), right_bound(), 0),
        affine_dims_below(right_bound().item_group, 1) && affine_dims_below(
            right_bound().item_index,
            1,
        ),
        ports_used(right_rows()),
{
    reveal(operand_follows);
    reveal(extended_follows);
    lemma_up_to_reader_form();
    assert(forall|c: int, s: int, d: int| #[trigger] affine_dims_below(split(c, s, d), 1)) by {
        reveal(split);
    }
    lemma_no_pin();
    lemma_contract(counted(), shown());
    lemma_bound(in_order(), by_request());
    lemma_rows_graph(w);
    assert(operand_follows(on_rows(w).operator_graph, right_rows(), right_bound(), 0, 0));
    assert(operand_follows(on_rows(w).operator_graph, right_rows(), right_bound(), 1, 0));
    assert forall|p: int| 0 <= p < 2 implies #[trigger] port_used(right_rows(), p) by {
        assert(right_rows().body[p].args[0] == if p == 0 {
            Operand::Input(0)
        } else {
            keys(counted())
        });
    }
}

/// The clauses about zero points, pins, points and copies: the ports are plain ones.
proof fn lemma_rows_plain(w: EvaluationContext, m: Mem)
    ensures
        zero_points_ok(on_rows(w), right_rows(), right_bound(), piece_args(), launch_names(), m),
        pins_ok(right_rows(), right_bound(), piece_args(), m),
        ports_single(right_rows(), piece_args(), m),
        mirrors_ok(
            on_rows(w).operator_graph.nodes,
            on_rows(w).operator_graph.kinds,
            right_rows(),
            right_bound(),
        ),
{
    let (k, b) = (right_rows(), right_bound());
    lemma_no_pin();
    lemma_contract(counted(), shown());
    lemma_bound(in_order(), by_request());
    assert forall|p: int| 0 <= p < 2 implies (#[trigger] k.inputs[p]).zero.len() == 0
        && k.inputs[p].mirror is None by {}
    lemma_no_pins(k, b, piece_args(), m);
    lemma_form(0, 1);
    lemma_form(3, 0);
    lemma_view_single_plain(byte_at(0, 1), piece_args(), m);
    lemma_view_single_plain(byte_at(3, 0), piece_args(), m);
    lemma_ports_single_each(k, piece_args(), m);
    lemma_no_mirrors(k, b);
}

/// How long the lists are.
proof fn lemma_rows_sizes()
    ensures
        ({
            let (k, b) = (right_rows(), right_bound());
            &&& k.inputs.len() == 2 && k.body.len() == 2 && k.outputs.len() == 1
            &&& b.inputs.len() == 2 && b.body_nodes.len() == 2 && b.outputs.len() == 1
            &&& forall|bi: int| 0 <= bi < 2 ==> (#[trigger] k.body[bi]).args.len() == 1
            &&& forall|p: int| 0 <= p < 2 ==> (#[trigger] b.inputs[p]).element == elem_affine()
            &&& k.outputs[0].view == byte_at(4, 1)
            &&& b.body_nodes.no_duplicates()
        }),
{
    lemma_contract(counted(), shown());
    lemma_bound(in_order(), by_request());
    assert(nid(1, 0) != nid(2, 0));
}

/// Body node `bi` is a node of the graph, with the operator that the contract says.
proof fn lemma_rows_node(w: EvaluationContext, bi: int)
    requires
        0 <= bi < 2,
    ensures
        ({
            let (g, k, b) = (on_rows(w).operator_graph, right_rows(), right_bound());
            &&& g.nodes.contains_key(b.body_nodes[bi])
            &&& g.nodes[b.body_nodes[bi]].op == k.body[bi].op
            &&& g.kinds.contains_key(k.body[bi].op)
            &&& (g.kinds[k.body[bi].op] is Continuous || g.kinds[k.body[bi].op] is Discrete)
            &&& g.nodes[b.body_nodes[bi]].inputs.len() == k.body[bi].args.len()
        }),
{
    lemma_contract(counted(), shown());
    lemma_bound(in_order(), by_request());
    lemma_rows_graph(w);
    assert(bi == 0 || bi == 1);
}

// ---------------------------------------------------------------- What it refuses
/// Operand `a` of body node `bi`, an extended one, is not what the graph's edge says, so the
/// binding is refused.
proof fn lemma_edge_refused(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    args: Args,
    names: Names,
    m: Mem,
    at: (int, int),
)
    requires
        0 <= at.0 < k.body.len() && 0 <= at.1 < k.body[at.0].args.len(),
        k.body[at.0].args[at.1] is Extended && !extended_follows(
            w.operator_graph.nodes[b.body_nodes[at.0]].inputs[at.1],
            k,
            b,
            at.0,
            k.body[at.0].args[at.1],
        ),
    ensures
        !binding_ok(w, k, b, args, names, m),
{
    reveal(operand_follows);
    assert(!operand_follows(w.operator_graph, k, b, at.0, at.1));
}

/// **A value that rests on itself**: in no contract does a body node take an extended operand from
/// itself or from a node after it.
proof fn lemma_control_circle(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    args: Args,
    names: Names,
    m: Mem,
    at: (int, int),
)
    requires
        0 <= at.0 < k.body.len() && 0 <= at.1 < k.body[at.0].args.len(),
        k.body[at.0].args[at.1] matches Operand::Extended { body, .. } && body >= at.0,
    ensures
        k.body[at.0].args[at.1] is Extended && !extended_follows(
            w.operator_graph.nodes[b.body_nodes[at.0]].inputs[at.1],
            k,
            b,
            at.0,
            k.body[at.0].args[at.1],
        ),
        !binding_ok(w, k, b, args, names, m),
{
    reveal(operand_follows);
    assert(k.body[at.0].args[at.1] is Extended && !extended_follows(
        w.operator_graph.nodes[b.body_nodes[at.0]].inputs[at.1],
        k,
        b,
        at.0,
        k.body[at.0].args[at.1],
    )) by {
        reveal(extended_follows);
    }
    lemma_edge_refused(w, k, b, args, names, m, at);
}

/// **An edge that reads only the steps that end a block, met by items at another distance**: such a
/// window leaves out steps between those that it has. In no contract does an operand whose items do
/// not stand a block apart meet it.
proof fn lemma_control_ends(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    args: Args,
    names: Names,
    m: Mem,
    at: (int, int),
)
    requires
        0 <= at.0 < k.body.len() && 0 <= at.1 < k.body[at.0].args.len(),
        k.body[at.0].args[at.1] matches Operand::Extended { own, .. }
            && w.operator_graph.nodes[b.body_nodes[at.0]].inputs[at.1].window.pick matches Pick::Ends(
            block,
        ) && own.every != block,
    ensures
        !extended_follows(
            w.operator_graph.nodes[b.body_nodes[at.0]].inputs[at.1],
            k,
            b,
            at.0,
            k.body[at.0].args[at.1],
        ),
        !binding_ok(w, k, b, args, names, m),
{
    reveal(operand_follows);
    reveal(extended_follows);
    lemma_edge_refused(w, k, b, args, names, m, at);
}

/// **A step of the reader's group behind the reader**: an edge that reads the group is met only by
/// the group's last row. In no contract does an earlier one meet it, also not where the port shows
/// the whole window and no item gives a member.
proof fn lemma_control_group(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    args: Args,
    names: Names,
    m: Mem,
    at: (int, int, int),
)
    requires
        0 <= at.0 < item_count(m, args, k),
        0 <= at.1 < k.body.len() && 0 <= at.2 < k.body[at.1].args.len(),
        k.body[at.1].args[at.2] is Extended,
        holds_group(w.step_graph, w.operator_graph.nodes[b.body_nodes[at.1]].inputs[at.2].window),
        item_step(m, args, names, b, at.0) matches Some(s) && group_end(w.step_graph, s) != s,
    ensures
        !members_exact(w, k, b, args, names, m, at.0, at.1, at.2),
        !binding_ok(w, k, b, args, names, m),
{
    let gi = w.operator_graph.nodes[b.body_nodes[at.1]].inputs[at.2];
    let s = item_step(m, args, names, b, at.0)->Some_0;
    lemma_group_last(w.step_graph, s, gi.window);
    assert(!members_exact(w, k, b, args, names, m, at.0, at.1, at.2)) by {
        reveal(extended_members_exact);
    }
}

/// **A row that ends its group, as a word of text does behind a picture**, meets an edge that reads
/// its group where it meets one that reads each step of a window: the binding asks the same of the
/// two. `to` is that window.
proof fn lemma_text_taken(
    w: EvaluationContext,
    gi: Input,
    k: KernelContract,
    b: Binding,
    x: ItemContext,
) -> (to: DepWindow)
    requires
        holds_group(w.step_graph, gi.window) && gi.window.lo == 0,
        group_end(w.step_graph, x.s) == x.s,
    ensures
        to.pick is Each && to.edge == gi.window.edge && to.lo == 0,
        forall|o: Operand| #[trigger]
            extended_members_exact(w, gi, k, b, x, o) == extended_members_exact(
                w,
                Input { window: to, ..gi },
                k,
                b,
                x,
                o,
            ),
{
    lemma_group_last(w.step_graph, x.s, gi.window);
    let to = lemma_in_order(w.step_graph, x.s, gi.window);
    reveal(extended_members_exact);
    to
}

/// Steps 0 to 3 of one request: a word, a picture's two places, which are computed together, and a
/// word.
spec fn with_picture() -> StepGraph {
    let step = |parent: Option<nat>, last: nat|
        Step {
            stage: StageId(0),
            parents: match parent {
                Some(p) => IMap::empty().insert(EdgeId(0), StepId(p)),
                None => IMap::empty(),
            },
            last: StepId(last),
        };
    StepGraph {
        steps: seq![step(None, 0), step(Some(0), 2), step(Some(1), 2), step(Some(2), 3)],
        group: EdgeId(0),
    }
}

/// **The word behind the picture ends its group, and so does the picture's last place; its first
/// does not.** So the first two are taken (`lemma_text_taken`) and the third is refused
/// (`lemma_control_group`).
proof fn lemma_word_behind_a_picture()
    ensures
        step_graph_wf(with_picture()),
        group_end(with_picture(), StepId(3)) == StepId(3),
        group_end(with_picture(), StepId(2)) == StepId(2),
        group_end(with_picture(), StepId(1)) != StepId(1),
{
    let d = with_picture();
    reveal(group_whole);
    assert(d.steps.len() == 4);
    assert forall|s: StepId| s.0 < d.steps.len() implies #[trigger] group_whole(d, s) by {
        assert(s.0 == 0 || s.0 == 1 || s.0 == 2 || s.0 == 3);
        let z = d.steps[s.0 as int].last;
        assert forall|t: StepId, e: EdgeId| s.0 <= t.0 <= z.0 && e != d.group implies (
        #[trigger] parent(d, t, e)) is None by {
            assert(t.0 == 0 || t.0 == 1 || t.0 == 2 || t.0 == 3);
        }
    }
}

/// **A port or a body node with values of another node**: the port is one of the contract's, and it
/// and the body node both hold what the edge reads.
proof fn lemma_control_other_node(gi: Input, k: KernelContract, b: Binding, bi: int, o: Operand)
    requires
        o matches Operand::Extended { init, body, .. } && (init >= k.inputs.len() || gi.source
            != b.inputs[init as int].node || gi.source != b.body_nodes[body as int]),
    ensures
        !extended_follows(gi, k, b, bi, o),
{
    reveal(operand_follows);
    reveal(extended_follows);
}

/// The attention of row `t` does not read what the graph says, so the binding is refused.
proof fn lemma_row_refused(
    w: EvaluationContext,
    m: Mem,
    k: (Affine, Affine),
    b: (Affine, Affine),
    t: int,
    s: StepId,
)
    requires
        0 <= t < 3,
        item_step(m, piece_args(), launch_names(), rows_bound(b.0, b.1), t) == Some(s),
        !extended_members_exact(
            on_rows(w),
            keys_read(),
            rows(k.0, k.1),
            rows_bound(b.0, b.1),
            row_at(m, t, s),
            keys(k.0),
        ),
    ensures
        !binding_ok(
            on_rows(w),
            rows(k.0, k.1),
            rows_bound(b.0, b.1),
            piece_args(),
            launch_names(),
            m,
        ),
{
    lemma_contract(k.0, k.1);
    lemma_bound(b.0, b.1);
    lemma_rows_graph(w);
    lemma_three_rows(m, k.0, k.1);
    assert(!members_exact(
        on_rows(w),
        rows(k.0, k.1),
        rows_bound(b.0, b.1),
        piece_args(),
        launch_names(),
        m,
        t,
        1,
        0,
    ));
}

/// **One wrong member is enough**: row `t`, whose step is that of row `r` in the binding as it
/// should be, takes another number of keys than its window has, or port 1 names place `j` of the
/// window otherwise, or the row that computes it has another step.
proof fn lemma_member_refused(
    w: EvaluationContext,
    m: Mem,
    count: (int, int, int),
    had: (int, int, int),
    b: (Affine, Affine),
    (t, r, j): (int, int, int),
)
    requires
        0 <= t < 3 && 0 <= r < 3,
        item_step(m, piece_args(), launch_names(), rows_bound(b.0, b.1), t) == Some(step_of(r)),
        ({
            let (n, ws) = (worth(count, t), window_at(r));
            n != ws.len() || 0 <= j < n && (member_id(
                m,
                piece_args(),
                launch_names(),
                rows_bound(b.0, b.1).inputs[1],
                t,
                j,
            ) != Some(ValueId { step: ws[j], node: nid(1, 0) }) || worth(had, t) <= j && item_step(
                m,
                piece_args(),
                launch_names(),
                rows_bound(b.0, b.1),
                t + 1 - n + j,
            ) != Some(ws[j]))
        }),
    ensures
        !extended_members_exact(
            on_rows(w),
            keys_read(),
            rows(split(count.0, count.1, count.2), split(had.0, had.1, had.2)),
            rows_bound(b.0, b.1),
            row_at(m, t, step_of(r)),
            keys(split(count.0, count.1, count.2)),
        ),
        !binding_ok(
            on_rows(w),
            rows(split(count.0, count.1, count.2), split(had.0, had.1, had.2)),
            rows_bound(b.0, b.1),
            piece_args(),
            launch_names(),
            m,
        ),
{
    let (c, h) = (split(count.0, count.1, count.2), split(had.0, had.1, had.2));
    lemma_row_right(w, m, count, had, rows_bound(b.0, b.1), t, r);
    assert(!members_right(
        keys_read(),
        rows(c, h),
        rows_bound(b.0, b.1),
        row_at(m, t, step_of(r)),
        keys(c),
        (worth(had, t), worth(count, t), window_at(r)),
    )) by {
        reveal(members_right);
    }
    lemma_row_refused(w, m, (c, h), b, t, step_of(r));
}

/// **`count` one more at row 2**: the row of request B would take the key of request A's last row.
/// What refuses it is the length, two keys for a window of one step; that another request's row is
/// refused by its step alone, with the length right, is [`lemma_control_one_fewer`].
proof fn lemma_control_other_request(w: EvaluationContext, m: Mem)
    ensures
        item_step(m, piece_args(), launch_names(), right_bound(), extended_item(2, 1, 2, 0))
            == Some(StepId(2)),
        !extended_members_exact(
            on_rows(w),
            keys_read(),
            rows(split(2, 1, -2), shown()),
            right_bound(),
            row_at(m, 2, StepId(4)),
            keys(split(2, 1, -2)),
        ),
        !binding_ok(
            on_rows(w),
            rows(split(2, 1, -2), shown()),
            right_bound(),
            piece_args(),
            launch_names(),
            m,
        ),
{
    lemma_one_apart(2, 1, 2, 0);
    lemma_row(m, 1);
    lemma_row(m, 2);
    lemma_member_refused(w, m, (2, 1, -2), (1, 0, -1), (in_order(), by_request()), (2, 2, 0));
}

/// **`count` one less**: row 0 would take the stored key alone, and not its own, the last step of
/// its window.
proof fn lemma_control_one_less(w: EvaluationContext, m: Mem)
    ensures
        !extended_members_exact(
            on_rows(w),
            keys_read(),
            rows(split(1, 1, -3), shown()),
            right_bound(),
            row_at(m, 0, StepId(1)),
            keys(split(1, 1, -3)),
        ),
        !binding_ok(
            on_rows(w),
            rows(split(1, 1, -3), shown()),
            right_bound(),
            piece_args(),
            launch_names(),
            m,
        ),
{
    lemma_row(m, 0);
    lemma_member_refused(w, m, (1, 1, -3), (1, 0, -1), (in_order(), by_request()), (0, 0, 0));
}

/// Port 1's place 0 and row 0's key are of one step there.
proof fn lemma_named_twice(m: Mem)
    ensures
        member_id(
            m,
            piece_args(),
            launch_names(),
            rows_bound(in_order(), split(2, 0, -1)).inputs[1],
            1,
            0,
        ) == Some(ValueId { step: StepId(1), node: nid(1, 0) }),
        body_value_id(
            m,
            piece_args(),
            launch_names(),
            rows_bound(in_order(), split(2, 0, -1)),
            0,
            0,
        ) == Some(ValueId { step: StepId(1), node: nid(1, 0) }),
{
    lemma_bound(in_order(), split(2, 0, -1));
    lemma_row_step(m, (-2, 0, -1), split(2, 0, -1), 0);
    lemma_listed(m, in_order(), (2, 0, -1), 1, 0);
}

/// Row 1 is refused there by its first key.
proof fn lemma_twice_refused(w: EvaluationContext, m: Mem)
    ensures
        !extended_members_exact(
            on_rows(w),
            keys_read(),
            right_rows(),
            rows_bound(in_order(), split(2, 0, -1)),
            row_at(m, 1, StepId(2)),
            keys(counted()),
        ),
        !binding_ok(
            on_rows(w),
            right_rows(),
            rows_bound(in_order(), split(2, 0, -1)),
            piece_args(),
            launch_names(),
            m,
        ),
{
    lemma_named_twice(m);
    lemma_row_step(m, (-2, 0, -1), split(2, 0, -1), 1);
    lemma_member_refused(w, m, (2, 1, -3), (1, 0, -1), (in_order(), split(2, 0, -1)), (1, 1, 0));
}

/// **One step counted twice**: port 1 shows the key of step 1, which row 0 computes as well, and
/// row 1 takes both; the key of step 0 is missing.
proof fn lemma_control_twice(w: EvaluationContext, m: Mem)
    ensures
        member_id(
            m,
            piece_args(),
            launch_names(),
            rows_bound(in_order(), split(2, 0, -1)).inputs[1],
            1,
            0,
        ) == body_value_id(
            m,
            piece_args(),
            launch_names(),
            rows_bound(in_order(), split(2, 0, -1)),
            extended_item(1, 1, 3, 1),
            0,
        ),
        !extended_members_exact(
            on_rows(w),
            keys_read(),
            right_rows(),
            rows_bound(in_order(), split(2, 0, -1)),
            row_at(m, 1, StepId(2)),
            keys(counted()),
        ),
        !binding_ok(
            on_rows(w),
            right_rows(),
            rows_bound(in_order(), split(2, 0, -1)),
            piece_args(),
            launch_names(),
            m,
        ),
{
    lemma_one_apart(1, 1, 3, 1);
    lemma_named_twice(m);
    lemma_twice_refused(w, m);
}

/// **Another request's stored key**: port 1 shows the key of step 4 to a row of request A.
proof fn lemma_control_strange_key(w: EvaluationContext, m: Mem)
    ensures
        !extended_members_exact(
            on_rows(w),
            keys_read(),
            right_rows(),
            rows_bound(in_order(), split(3, 0, -2)),
            row_at(m, 0, StepId(1)),
            keys(counted()),
        ),
        !binding_ok(
            on_rows(w),
            right_rows(),
            rows_bound(in_order(), split(3, 0, -2)),
            piece_args(),
            launch_names(),
            m,
        ),
{
    lemma_row_step(m, (-2, 0, -1), split(3, 0, -2), 0);
    lemma_listed(m, in_order(), (3, 0, -2), 0, 0);
    lemma_member_refused(w, m, (2, 1, -3), (1, 0, -1), (in_order(), split(3, 0, -2)), (0, 0, 0));
}

/// The names give a row before row 0 the step 0.
proof fn lemma_before_first(m: Mem)
    ensures
        item_step(m, piece_args(), launch_names(), right_bound(), -1) == Some(StepId(0)),
{
    lemma_row_step(m, (-2, 0, -1), by_request(), -1);
}

/// **`count` counts back past row 0**: port 1 shows nothing, so row 0 would take the key of a row
/// before it. There is none, though the names give it the very step that the window asks for.
proof fn lemma_control_past_zero(w: EvaluationContext, m: Mem)
    ensures
        item_step(m, piece_args(), launch_names(), right_bound(), extended_item(0, 1, 2, 0))
            == Some(StepId(0)),
        !extended_members_exact(
            on_rows(w),
            keys_read(),
            rows(counted(), split(0, 0, 0)),
            right_bound(),
            row_at(m, 0, StepId(1)),
            keys(counted()),
        ),
        !binding_ok(
            on_rows(w),
            rows(counted(), split(0, 0, 0)),
            right_bound(),
            piece_args(),
            launch_names(),
            m,
        ),
{
    lemma_before_first(m);
    lemma_row(m, 0);
    assert(!extended_members_exact(
        on_rows(w),
        keys_read(),
        rows(counted(), split(0, 0, 0)),
        right_bound(),
        row_at(m, 0, StepId(1)),
        keys(counted()),
    )) by {
        reveal(extended_members_exact);
        lemma_rows_graph(w);
        lemma_so_far();
        lemma_row_counts(m, (2, 1, -3), (0, 0, 0), 0);
    }
    lemma_row_refused(w, m, (counted(), split(0, 0, 0)), (in_order(), by_request()), 0, StepId(1));
}

/// The steps of the rows where request B's row comes first: 4, 1 and 2.
proof fn lemma_b_first(m: Mem, i: int)
    requires
        0 <= i < 3,
    ensures
        item_step(m, piece_args(), launch_names(), rows_bound(split(-4, 3, -4), split(1, -1, 1)), i)
            == Some(
            if i == 0 {
                StepId(4)
            } else {
                StepId(i as nat)
            },
        ),
{
    lemma_row_step(m, (-4, 3, -4), split(1, -1, 1), i);
    assert(i == 0 || i == 1 || i == 2);
}

/// **One member fewer, after another request's row**: here row 0 is request B's, and rows 1 and 2
/// are the steps 1 and 2. The stored key is not shown. Each row has a step, as many members as its
/// window, and a list that names each of them right; what refuses the binding is whose row computes
/// the first one: B's.
proof fn lemma_control_one_fewer(w: EvaluationContext, m: Mem)
    ensures
        item_step(
            m,
            piece_args(),
            launch_names(),
            rows_bound(split(-4, 3, -4), split(1, -1, 1)),
            extended_item(1, 1, 2, 0),
        ) == Some(StepId(4)),
        forall|i: int|
            1 <= i < 3 ==> #[trigger] item_step(
                m,
                piece_args(),
                launch_names(),
                rows_bound(split(-4, 3, -4), split(1, -1, 1)),
                i,
            ) == Some(StepId(i as nat)),
        !extended_members_exact(
            on_rows(w),
            keys_read(),
            rows(split(1, 1, 0), split(0, 0, 0)),
            rows_bound(split(-4, 3, -4), split(1, -1, 1)),
            row_at(m, 1, StepId(1)),
            keys(split(1, 1, 0)),
        ),
        !binding_ok(
            on_rows(w),
            rows(split(1, 1, 0), split(0, 0, 0)),
            rows_bound(split(-4, 3, -4), split(1, -1, 1)),
            piece_args(),
            launch_names(),
            m,
        ),
{
    lemma_one_apart(1, 1, 2, 0);
    assert forall|i: int| 1 <= i < 3 implies #[trigger] item_step(
        m,
        piece_args(),
        launch_names(),
        rows_bound(split(-4, 3, -4), split(1, -1, 1)),
        i,
    ) == Some(StepId(i as nat)) by {
        lemma_b_first(m, i);
    }
    lemma_b_first(m, 0);
    lemma_member_refused(
        w,
        m,
        (1, 1, 0),
        (0, 0, 0),
        (split(-4, 3, -4), split(1, -1, 1)),
        (1, 0, 0),
    );
}

/// Row 0's step, and what the lists that go wrong after their first place name at places 0 and 1.
proof fn lemma_stopped(m: Mem, list: int, j: int)
    requires
        (list == 4 || list == 5) && (j == 0 || j == 1),
    ensures
        ({
            let b = rows_bound(in_order(), split(list, 0, 1 - list));
            &&& item_step(m, piece_args(), launch_names(), b, 0) == Some(StepId(1))
            &&& member_id(m, piece_args(), launch_names(), b.inputs[1], 0, j) == value_at_step(
                if j == 0 {
                    Some(StepId(0))
                } else if list == 4 {
                    Some(StepId(2))
                } else {
                    None
                },
                nid(1, 0),
            )
        }),
{
    lemma_row_step(m, (-2, 0, -1), split(list, 0, 1 - list), 0);
    lemma_listed(m, in_order(), (list, 0, 1 - list), 0, j);
}

/// **The port's names stop short, or name another step, past what it shows**: port 1 shows row 0
/// the stored key under its right name, and row 0 computes the key of its own step, the last of its
/// window. But at place 1 the list has step 2 (group 4) or nothing (group 5): the next launch,
/// which asks for a key by its place, would not find this one.
proof fn lemma_control_names_stop(w: EvaluationContext, m: Mem, list: int)
    requires
        list == 4 || list == 5,
    ensures
        member_id(
            m,
            piece_args(),
            launch_names(),
            rows_bound(in_order(), split(list, 0, 1 - list)).inputs[1],
            0,
            0,
        ) == Some(ValueId { step: StepId(0), node: nid(1, 0) }),
        item_step(
            m,
            piece_args(),
            launch_names(),
            rows_bound(in_order(), split(list, 0, 1 - list)),
            extended_item(0, 1, 2, 1),
        ) == Some(StepId(1)),
        !extended_members_exact(
            on_rows(w),
            keys_read(),
            right_rows(),
            rows_bound(in_order(), split(list, 0, 1 - list)),
            row_at(m, 0, StepId(1)),
            keys(counted()),
        ),
        !binding_ok(
            on_rows(w),
            right_rows(),
            rows_bound(in_order(), split(list, 0, 1 - list)),
            piece_args(),
            launch_names(),
            m,
        ),
{
    lemma_one_apart(0, 1, 2, 1);
    lemma_stopped(m, list, 0);
    lemma_stopped(m, list, 1);
    let b = (in_order(), split(list, 0, 1 - list));
    lemma_member_refused(w, m, (2, 1, -3), (1, 0, -1), b, (0, 0, 1));
}

/// What port 1 would show with one member more: two keys to the rows of A.
spec fn one_more() -> KernelContract {
    rows(counted(), split(2, 0, -1))
}

/// **One member more, under its right name**: port 1 shows rows 0 and 1 the keys of the steps 0
/// and 1. Each key has its place in the window and is taken once, and still the edge refuses it:
/// step 1 is that of row 0, which computes its key only now.
proof fn lemma_control_one_more_shown(w: EvaluationContext, m: Mem, t: int)
    requires
        0 <= t < 2,
    ensures
        !extended_members_exact(
            on_rows(w),
            keys_read(),
            one_more(),
            right_bound(),
            row_at(m, t, step_of(t)),
            keys(counted()),
        ),
{
    lemma_three_rows(m, counted(), split(2, 0, -1));
    lemma_row(m, 0);
    lemma_row_right(w, m, (2, 1, -3), (2, 0, -1), right_bound(), t, t);
    reveal(members_right);
    assert(window_at(t)[1] == StepId(1));
    assert(item_step(m, piece_args(), launch_names(), right_bound(), 0) == Some(window_at(t)[1]));
}

/// **And the run refuses it too**: row 0 computes the key of step 1, which port 1 shows. No
/// valuation holds that key before the launch (`inputs_hold`) and is without it (`fresh`), and a
/// checked run asks both.
proof fn lemma_control_one_more(cx: CodecEnv, ev: UnitEvent, env: Env)
    requires
        ev.args == piece_args(),
        inputs_hold(cx, entry(ev), ev.args, launch_names(), one_more(), right_bound(), env),
    ensures
        !fresh(env, one_more(), right_bound(), ev, launch_names()),
{
    let (m, args, names, k, b) = (
        entry(ev),
        piece_args(),
        launch_names(),
        one_more(),
        right_bound(),
    );
    let id = ValueId { step: StepId(1), node: nid(1, 0) };
    lemma_contract(counted(), split(2, 0, -1));
    lemma_bound(in_order(), by_request());
    lemma_three_rows(m, counted(), split(2, 0, -1));
    lemma_row_counts(m, (2, 1, -3), (2, 0, -1), 0);
    lemma_row_list(m, 0, 1);
    lemma_row(m, 0);
    assert(member_id(m, args, names, b.inputs[1], 0, 1) == Some(id));
    assert(env.contains_key(id));
    let ib = (0int, 0int);
    assert(body_value_id(m, args, names, b, ib.0, ib.1) == Some(id));
    assert(defines(k, b, ev, names, id));
}

// ---------------------------------------------------------------- Faults
/// `r` is a run of the contract as it should be.
spec fn is_right(r: UnitRun) -> bool {
    r.k == right_rows() && r.b == right_bound() && r.names == launch_names() && r.ev.args
        == piece_args()
}

/// **A fault goes on with the key**: where row 0 left no number, its key is a `Fault`, so is the
/// operand of row 1's attention that takes it, and the attention.
proof fn lemma_fault_passes(r: UnitRun)
    requires
        is_right(r),
        item_tainted(r.sem, r.k, r.ev, 0),
    ensures
        operand_out(false, r, 1, 1, keys(counted())),
        body_faulted_at(r, 1, 1),
{
    let o = keys(counted());
    lemma_contract(counted(), shown());
    lemma_row_counts(entry(r.ev), (2, 1, -3), (1, 0, -1), 1);
    lemma_body_faulted_at(r, 0, 0);
    lemma_body_faulted_at(r, 1, 1);
    lemma_operand_out_at(false, r, 1, 1, o);
    assert(taken_count(r.k, r.ev.args, entry(r.ev), 1, o) == 3);
    assert(taken_at(r.k, r.ev.args, entry(r.ev), 1, o, 1) == TakenFrom::Value(0, 0));
    // By the definition and not by `lemma_taken_out`, so that a planted fault in it is refused
    // here.
    assert(taken_out(false, r, 1, 1, TakenFrom::Value(0, 0))) by {
        reveal(taken_out);
        reveal(body_out_at);
    }
    assert(r.k.body[1].args[0] == o);
}

/// What row 2 takes: its own key alone.
proof fn lemma_last_row_takes(m: Mem)
    ensures
        taken_count(right_rows(), piece_args(), m, 2, keys(counted())) == 1,
        taken_at(right_rows(), piece_args(), m, 2, keys(counted()), 0) == TakenFrom::Value(2, 0),
{
    lemma_row_counts(m, (2, 1, -3), (1, 0, -1), 2);
}

/// Row 2's own key is no `Fault` there.
proof fn lemma_last_key_sound(r: UnitRun)
    requires
        is_right(r),
        !item_tainted(r.sem, r.k, r.ev, 2),
        !input_has_fault(entry(r.ev), r.ev.args, r.names, r.k, r.b, r.env, 2, 0),
    ensures
        !body_faulted_at(r, 2, 0),
{
    lemma_contract(counted(), shown());
    lemma_row_counts(entry(r.ev), (2, 1, -3), (1, 0, -1), 2);
    lemma_body_faulted_at(r, 2, 0);
    lemma_input_faulted(r, 2, 0, 0);
}

/// **It stays in its request**: row 2's attention is no `Fault` where row 2 is sound itself and its
/// input is a number, whatever rows 0 and 1 are.
proof fn lemma_fault_stays(r: UnitRun)
    requires
        is_right(r),
        !item_tainted(r.sem, r.k, r.ev, 2),
        !input_has_fault(entry(r.ev), r.ev.args, r.names, r.k, r.b, r.env, 2, 0),
    ensures
        !operand_out(false, r, 2, 1, keys(counted())),
        !body_faulted_at(r, 2, 1),
{
    let o = keys(counted());
    lemma_contract(counted(), shown());
    lemma_last_key_sound(r);
    lemma_last_row_takes(entry(r.ev));
    lemma_body_faulted_at(r, 2, 1);
    lemma_operand_out_at(false, r, 2, 1, o);
    lemma_taken_out(false, r, 2, 1, TakenFrom::Value(2, 0));
}

// ---------------------------------------------------------------- A port that has all members
/// **A port with all members is a port operand**: the extended operand stands for the same tensors.
proof fn lemma_all_members(
    k: KernelContract,
    ev: UnitEvent,
    ins: Seq<Seq<Tensor>>,
    i: int,
    o: Operand,
)
    requires
        o matches Operand::Extended { init, count, .. } && carry_eval(
            entry(ev),
            ev.args,
            k,
            init,
            count,
            i,
        ) == Some(ins[init as int].len() as int),
    ensures
        operand_vals(k, ev, ins, i, o) == operand_vals(
            k,
            ev,
            ins,
            i,
            Operand::Input(o->Extended_init),
        ),
{
    reveal(extended_vals);
    assert(operand_vals(k, ev, ins, i, o) =~= ins[o->Extended_init as int]);
}

/// The binding asks at least the same of it, and besides that no member is a row of the launch.
proof fn lemma_all_members_bound(
    w: EvaluationContext,
    gi: Input,
    k: KernelContract,
    b: Binding,
    x: ItemContext,
    o: Operand,
)
    requires
        o matches Operand::Extended { init, count, .. } && carry_eval(
            x.m,
            x.args,
            k,
            init,
            count,
            x.i,
        ) == Some(member_count(x.m, x.args, k.inputs[init as int], x.i)),
        extended_members_exact(w, gi, k, b, x, o),
    ensures
        port_members_exact(w, gi, k, b, x, o->Extended_init),
{
    reveal(extended_members_exact);
    reveal(port_members_exact);
}

/// It is a `Fault` where the port operand is one.
proof fn lemma_all_members_out(named: bool, r: UnitRun, i: int, bi: int, o1: Operand)
    requires
        o1 matches Operand::Extended { init, count, .. } && carry_eval(
            entry(r.ev),
            r.ev.args,
            r.k,
            init,
            count,
            i,
        ) == Some(member_count(entry(r.ev), r.ev.args, r.k.inputs[init as int], i)),
    ensures
        operand_out(named, r, i, bi, o1) == operand_out(
            named,
            r,
            i,
            bi,
            Operand::Input(o1->Extended_init),
        ),
{
    let init = o1->Extended_init;
    let o2 = Operand::Input(init);
    let (k, args, m) = (r.k, r.ev.args, entry(r.ev));
    let had = member_count(m, args, k.inputs[init as int], i);
    lemma_operand_out_at(named, r, i, bi, o1);
    lemma_operand_out_at(named, r, i, bi, o2);
    assert(taken_count(k, args, m, i, o1) == had && taken_count(k, args, m, i, o2) == had);
    assert forall|j: int|
        #![trigger taken_at(k, args, m, i, o1, j)]
        #![trigger taken_at(k, args, m, i, o2, j)]
        0 <= j < had implies taken_at(k, args, m, i, o1, j) == taken_at(k, args, m, i, o2, j) by {}
}

} // verus!
