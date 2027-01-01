//! Controls of an operand that reads the item before it (`Operand::Carry`): one launch that takes
//! three steps of a request, which meets every condition of a binding, and the contracts beside it
//! that the binding refuses. No theorem reads this file.
//!
//! The request has four steps, 0 to 3, each the child of the one before; step 4 is another
//! request's. Item `t` of the launch is step `t + 1`. Its state is computed from its own input and
//! from the state of the step before: item 0 takes that of step 0 from port 1, and items 1 and 2
//! take what the item before them computed. A second node, the result, reads the same two values:
//! so at items 1 and 2 it takes the state that another node of the item before computed, as a
//! causal convolution's result does. Port 1 holds the state of step 0 for all three items. Every
//! value that the launch reads or stores is one byte of one buffer: the inputs at bytes 0 to 2, the
//! state from before at byte 3, the new states at bytes 4 to 6. The results are not stored.
//!
//! - [`whole::lemma_three_steps`]: the binding is accepted, whole.
//! - [`lemma_control_one_early`], [`lemma_control_one_late`]: `cont` one step off is refused, at
//!   the item where it is wrong.
//! - [`lemma_control_exchanged`]: the port and the body node exchanged, or a body node past the
//!   end, are refused.
//! - [`lemma_control_neighbour`]: port 1 on another request's state at item 1, which does not take
//!   it, is refused.
//! - [`lemma_control_circle`]: a node that reads its own value at the same item is refused; the
//!   carry operand reads the item before.
//! - [`lemma_fault_carries`]: a `Fault` of the item before is a `Fault` of the item that goes on
//!   from it.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        dead_code,
        unused_imports,
        reason = "specs and proofs, erased by plain cargo"
    )
)]
#[cfg(verus_keep_ghost)]
use crate::execution::kernel_contract::miss::constant_affine;
use crate::execution::kernel_contract::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::*;
use coral_spec::execution::memory::View; // explicit: vstd's prelude also exports a `View` trait
use coral_spec::execution::memory::*;
use vstd::prelude::*;

pub(super) mod stores;
mod whole;

verus! {

/// `c + s * item`.
#[verifier::opaque]
pub(super) open spec fn along(c: int, s: int) -> Affine {
    Affine {
        linear: Linear {
            constant: c,
            terms: seq![(s, Var::Dim(DimId(0)))],
            stride_terms: Seq::empty(),
        },
        words: Seq::empty(),
    }
}

/// The request's four steps, and a step of another request.
#[verifier::opaque]
pub(super) open spec fn chain() -> StepGraph {
    StepGraph {
        steps: Seq::new(
            5,
            |s: int|
                Step {
                    stage: StageId(0),
                    parents: IMap::new(
                        |e: EdgeId| e == EdgeId(0) && 0 < s < 4,
                        |e: EdgeId| StepId((s - 1) as nat),
                    ),
                    last: StepId(s as nat),
                },
        ),
        group: EdgeId(0),
    }
}

/// One step back.
spec fn back() -> DepWindow {
    DepWindow { edge: EdgeId(0), lo: 1, hi: Some(2), pick: Pick::Each }
}

/// A node that reads the step's input, node 0, and the state of the step before. The state, node 1,
/// is one with operator 0, and the result, node 2, one with operator 2.
spec fn reads_state(op: nat) -> GraphNode {
    GraphNode {
        op: OpId(op),
        inputs: seq![
            Input { source: nid(0, 0), window: now() },
            Input { source: nid(1, 0), window: back() },
        ],
    }
}

/// `w` with that graph and those steps; every value has one element.
#[verifier::opaque]
spec fn on_chain(w: EvaluationContext) -> EvaluationContext {
    let nodes = IMap::empty().insert(
        nid(0, 0),
        GraphNode { op: OpId(1), inputs: Seq::empty() },
    ).insert(nid(1, 0), reads_state(0)).insert(nid(2, 0), reads_state(2));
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

/// The names of the launch: `(-2, t)` is item `t`'s step, `(-3, 0)` the step before the first,
/// `(-3, 1)` another request's.
#[verifier::opaque]
spec fn piece_names() -> Names {
    IMap::new(
        |x: ItemKey| (x.group == -2 && 0 <= x.index < 3) || (x.group == -3 && 0 <= x.index < 2),
        |x: ItemKey|
            if x.group == -2 {
                StepId((x.index + 1) as nat)
            } else if x.index == 0 {
                StepId(0)
            } else {
                StepId(4)
            },
    )
}

/// The one buffer.
#[verifier::opaque]
pub(super) open spec fn piece_args() -> Args {
    Args {
        ints: IMap::empty(),
        base: IMap::empty().insert(BufferId(0), Addr { device: DeviceId(0), offset: 0 }),
    }
}

/// Item `t`'s one byte: byte `c + s * t`.
#[verifier::opaque]
pub(super) open spec fn byte_at(c: int, s: int) -> View {
    let cell = Cell { buffer: BufferId(0), offset: along(c, s), dtype: DType { width: 1 } };
    let one = constant_affine(1).linear;
    View {
        rank: 3,
        bounds: seq![constant_affine(3).linear, one, one],
        guards: Seq::empty(),
        cells: seq![cell],
        write_units: seq![cell],
        codec: CodecId(0),
        lane: constant_affine(0).linear,
    }
}

/// The contract with `o` as the second operand of the state and of the result. Port 0 is the input,
/// port 1 the state from before the launch.
#[verifier::opaque]
spec fn piece(o: Operand) -> KernelContract {
    KernelContract {
        events: Seq::empty(),
        items: constant_affine(3),
        inputs: seq![
            port(byte_at(0, 1), constant_affine(1)),
            port(byte_at(3, 0), constant_affine(1)),
        ],
        body: seq![
            BodyNode { op: OpId(0), args: seq![Operand::Input(0), o], len: constant_affine(1) },
            BodyNode { op: OpId(2), args: seq![Operand::Input(0), o], len: constant_affine(1) },
        ],
        outputs: seq![out(byte_at(4, 1), Operand::Body(0))],
    }
}

spec fn name_of(node: GraphNodeId, group: int, index: Affine) -> TargetName {
    TargetName { node, group: constant_affine(group), index, element: elem_affine(), pin: no_pin() }
}

/// Its binding, with `(-3, old)` as the name of the state from before.
#[verifier::opaque]
spec fn piece_bound(old: Affine) -> Binding {
    Binding {
        body_nodes: seq![nid(1, 0), nid(2, 0)],
        item_group: constant_affine(-2),
        item_index: along(0, 1),
        inputs: seq![name_of(nid(0, 0), -2, along(0, 1)), name_of(nid(1, 0), -3, old)],
        outputs: seq![name_of(nid(1, 0), -2, along(0, 1))],
    }
}

/// The operand of the piece: item `t` goes on where `t + c >= 0`.
spec fn carried(init: nat, body: nat, c: int) -> Operand {
    Operand::Carry { init, body, cont: along(c, 1) }
}

/// Operand `a` of body node `bi` reads at item `t` what the graph says.
#[verifier::opaque]
spec fn reads_right(
    w: EvaluationContext,
    m: Mem,
    o: Operand,
    old: Affine,
    t: int,
    at: (int, int),
) -> bool {
    members_exact(
        on_chain(w),
        piece(o),
        piece_bound(old),
        piece_args(),
        piece_names(),
        m,
        t,
        at.0,
        at.1,
    )
}

/// The operand of the piece as it should be.
spec fn right() -> Operand {
    carried(1, 0, -1)
}

/// The parts of the contract and of its binding.
proof fn lemma_parts(o: Operand, old: Affine)
    ensures
        piece(o).items == constant_affine(3) && piece(o).events.len() == 0,
        piece(o).inputs.len() == 2 && piece(o).inputs[0] == port(byte_at(0, 1), constant_affine(1))
            && piece(o).inputs[1] == port(byte_at(3, 0), constant_affine(1)),
        piece(o).body.len() == 2 && piece(o).body[0].op == OpId(0) && piece(o).body[1].op == OpId(
            2,
        ),
        forall|bi: int|
            0 <= bi < 2 ==> (#[trigger] piece(o).body[bi]).len == constant_affine(1) && piece(
                o,
            ).body[bi].args.len() == 2 && piece(o).body[bi].args[0] == Operand::Input(0) && piece(
                o,
            ).body[bi].args[1] == o,
        piece(o).outputs.len() == 1 && piece(o).outputs[0] == out(byte_at(4, 1), Operand::Body(0)),
        piece_bound(old).body_nodes.len() == 2 && piece_bound(old).body_nodes[0] == nid(1, 0)
            && piece_bound(old).body_nodes[1] == nid(2, 0),
        piece_bound(old).item_group == constant_affine(-2) && piece_bound(old).item_index == along(
            0,
            1,
        ),
        piece_bound(old).inputs.len() == 2 && piece_bound(old).inputs[0] == name_of(
            nid(0, 0),
            -2,
            along(0, 1),
        ) && piece_bound(old).inputs[1] == name_of(nid(1, 0), -3, old),
        piece_bound(old).outputs.len() == 1 && piece_bound(old).outputs[0] == name_of(
            nid(1, 0),
            -2,
            along(0, 1),
        ),
{
    reveal(piece);
    reveal(piece_bound);
}

/// The parts of the graph.
proof fn lemma_graph(w: EvaluationContext)
    ensures
        on_chain(w).step_graph == chain() && on_chain(w).operator_graph.padding.pad is None,
        on_chain(w).operator_graph.nodes.contains_key(nid(1, 0)) && on_chain(
            w,
        ).operator_graph.nodes[nid(1, 0)] == reads_state(0),
        on_chain(w).operator_graph.nodes.contains_key(nid(2, 0)) && on_chain(
            w,
        ).operator_graph.nodes[nid(2, 0)] == reads_state(2),
        on_chain(w).operator_graph.kinds.contains_key(OpId(0)) && on_chain(
            w,
        ).operator_graph.kinds[OpId(0)] is Continuous,
        on_chain(w).operator_graph.kinds.contains_key(OpId(2)) && on_chain(
            w,
        ).operator_graph.kinds[OpId(2)] is Continuous,
        on_chain(w).operator_graph.stages.contains_key(StageId(0)),
        on_chain(w).operator_graph.stages[StageId(0)].contains(nid(1, 0)) && on_chain(
            w,
        ).operator_graph.stages[StageId(0)].contains(nid(2, 0)),
        forall|v: ValueId| #[trigger] (on_chain(w).operator_graph.lens)(v) == 1,
        chain().steps.len() == 5 && forall|t: int|
            0 <= t < 5 ==> (#[trigger] chain().steps[t]).stage == StageId(0),
{
    reveal(on_chain);
    reveal(chain);
    assert(nid(0, 0) != nid(1, 0) && nid(0, 0) != nid(2, 0) && nid(1, 0) != nid(2, 0));
}

/// The terms' values.
pub(super) proof fn lemma_terms(m: Mem, pt: Point)
    ensures
        forall|c: int| #[trigger] eval_affine(m, piece_args(), pt, constant_affine(c)) == Some(c),
        forall|c: int| #[trigger]
            eval_linear(piece_args(), pt, constant_affine(c).linear) == Some(c),
        pt.len() >= 1 ==> forall|c: int, s: int| #[trigger]
            eval_affine(m, piece_args(), pt, along(c, s)) == Some(c + s * pt[0]),
{
    reveal(along);
    let args = piece_args();
    reveal_with_fuel(sum_terms, 2);
    reveal_with_fuel(sum_strides, 1);
    reveal_with_fuel(sum_words, 1);
    assert forall|c: int| #[trigger]
        eval_linear(args, pt, constant_affine(c).linear) == Some(c) by {
        let l = constant_affine(c).linear;
        assert(l.terms.len() == 0 && l.stride_terms.len() == 0);
        assert(sum_terms(args, pt, l.terms, 0) == Some(0int));
        assert(sum_strides(args, pt, l.stride_terms, 0) == Some(0int));
    }
    assert forall|c: int| #[trigger] eval_affine(m, args, pt, constant_affine(c)) == Some(c) by {
        assert(eval_linear(args, pt, constant_affine(c).linear) == Some(c));
        assert(sum_words(m, args, pt, constant_affine(c).words, 0) == Some(0int));
    }
    if pt.len() >= 1 {
        assert forall|c: int, s: int| #[trigger]
            eval_affine(m, args, pt, along(c, s)) == Some(c + s * pt[0]) by {
            let l = along(c, s).linear;
            assert(l.terms.len() == 1 && l.terms[0] == (s, Var::Dim(DimId(0)))
                && l.stride_terms.len() == 0);
            assert(var_val(args, pt, l.terms[0].1) == Some(pt[0]));
            assert(sum_terms(args, pt, l.terms, 0) == Some(0int));
            assert(sum_terms(args, pt, l.terms, 1) == Some(0 + s * pt[0]));
            assert(sum_strides(args, pt, l.stride_terms, 0) == Some(0int));
            assert(eval_linear(args, pt, l) == Some(c + s * pt[0]));
            assert(sum_words(m, args, pt, along(c, s).words, 0) == Some(0int));
        }
    }
}

/// The step `d` back from step `s` of the request.
pub(super) proof fn lemma_back(s: nat, d: nat)
    requires
        d <= s < 4,
    ensures
        ancestor(chain(), StepId(s), EdgeId(0), d) == Some(StepId((s - d) as nat)),
    decreases d,
{
    reveal_with_fuel(ancestor, 2);
    reveal(chain);
    if d > 0 {
        lemma_back(s, (d - 1) as nat);
        let p = StepId((s - d + 1) as nat);
        assert(parent(chain(), p, EdgeId(0)) == Some(StepId((s - d) as nat)));
    }
}

/// No step goes back to a later one.
proof fn lemma_back_is_earlier(d: StepGraph, s: StepId, e: EdgeId, k: nat)
    ensures
        ancestor(d, s, e, k) matches Some(t) ==> t.0 <= s.0,
    decreases k,
{
    reveal_with_fuel(ancestor, 2);
    if k > 0 {
        lemma_back_is_earlier(d, s, e, (k - 1) as nat);
    }
}

/// The windows at item `t`: its own step, and the one before.
proof fn lemma_windows(t: int)
    requires
        0 <= t < 3,
    ensures
        window_steps(chain(), StepId((t + 1) as nat), back()) == seq![StepId(t as nat)],
        window_steps(chain(), StepId((t + 1) as nat), now()) == seq![StepId((t + 1) as nat)],
{
    let (d, s, e) = (chain(), StepId((t + 1) as nat), EdgeId(0));
    reveal_with_fuel(depth, 2);
    assert(parent(d, s, e) == Some(StepId(t as nat))) by {
        reveal(chain);
    }
    lemma_back((t + 1) as nat, 1);
    lemma_back((t + 1) as nat, 0);
    assert(window_steps(d, s, back()) =~= seq![StepId(t as nat)]);
    assert(window_steps(d, s, now()) =~= seq![s]);
}

/// What item `t` is.
proof fn lemma_item(m: Mem, old: Affine, t: int)
    requires
        0 <= t < 3,
    ensures
        item_step(m, piece_args(), piece_names(), piece_bound(old), t) == Some(
            StepId((t + 1) as nat),
        ),
{
    lemma_parts(right(), old);
    lemma_terms(m, seq![t]);
    reveal(piece_names);
}

/// How many members the ports have at item `t`, and what the operand's term is worth.
proof fn lemma_counts(m: Mem, o: Operand, t: int)
    requires
        0 <= t < 3,
    ensures
        forall|p: int|
            0 <= p < 2 ==> member_count(m, piece_args(), #[trigger] piece(o).inputs[p], t) == 1
                && members_defined(m, piece_args(), piece(o).inputs[p], t),
        forall|c: int| #[trigger]
            carry_eval(m, piece_args(), piece(o), 1, along(c, 1), t) == Some(c + t),
{
    reveal(carry_eval);
    lemma_no_pin();
    lemma_parts(o, constant_affine(0));
    lemma_terms(m, seq![t]);
}

/// What the ports name at item `t`.
proof fn lemma_names(m: Mem, old: Affine, t: int)
    requires
        0 <= t < 3,
    ensures
        member_id(m, piece_args(), piece_names(), piece_bound(old).inputs[0], t, 0) == Some(
            ValueId { step: StepId((t + 1) as nat), node: nid(0, 0) },
        ),
        old == constant_affine(0) ==> member_id(
            m,
            piece_args(),
            piece_names(),
            piece_bound(old).inputs[1],
            t,
            0,
        ) == Some(ValueId { step: StepId(0), node: nid(1, 0) }),
        old == along(0, 1) && t == 1 ==> member_id(
            m,
            piece_args(),
            piece_names(),
            piece_bound(old).inputs[1],
            t,
            0,
        ) == Some(ValueId { step: StepId(4), node: nid(1, 0) }),
{
    lemma_no_pin();
    lemma_parts(right(), old);
    lemma_terms(m, seq![t, 0int]);
    reveal(piece_names);
}

/// The steps of the graph.
proof fn lemma_step_graph(w: EvaluationContext)
    ensures
        on_chain(w).step_graph == chain(),
{
    reveal(on_chain);
}

/// Item `t` as the binding sees it.
spec fn item_at(m: Mem, t: int) -> ItemContext {
    ItemContext { args: piece_args(), names: piece_names(), m, i: t, s: StepId((t + 1) as nat) }
}

/// Port `p` has the one member `v` at item `x`.
#[verifier::opaque]
spec fn one_member(k: KernelContract, b: Binding, x: ItemContext, p: nat, v: ValueId) -> bool {
    member_count(x.m, x.args, k.inputs[p as int], x.i) == 1 && member_id(
        x.m,
        x.args,
        x.names,
        b.inputs[p as int],
        x.i,
        0,
    ) == Some(v)
}

/// A port whose one member is `v` has the members of a window of one step exactly where that step
/// is `v`'s.
proof fn lemma_one_exact(
    w: EvaluationContext,
    gi: Input,
    k: KernelContract,
    b: Binding,
    x: ItemContext,
    p: nat,
    v: ValueId,
)
    requires
        one_member(k, b, x, p, v),
        window_steps(w.step_graph, x.s, gi.window).len() == 1,
        gi.source == v.node,
    ensures
        port_members_exact(w, gi, k, b, x, p) == (window_steps(w.step_graph, x.s, gi.window)[0]
            == v.step),
{
    reveal(one_member);
    reveal(port_members_exact);
    let ws = window_steps(w.step_graph, x.s, gi.window);
    if ws[0] == v.step {
        assert forall|j: int| 0 <= j < ws.len() implies #[trigger] member_id(
            x.m,
            x.args,
            x.names,
            b.inputs[p as int],
            x.i,
            j,
        ) == Some(ValueId { step: ws[j], node: gi.source }) by {
            assert(j == 0);
        }
    } else {
        assert(member_id(x.m, x.args, x.names, b.inputs[p as int], x.i, 0) != Some(
            ValueId { step: ws[0], node: gi.source },
        ));
    }
}

/// The one member `v.0` of a port is of the item's own past if its step lies `v.1` steps back.
proof fn lemma_one_own(
    w: EvaluationContext,
    gi: Input,
    k: KernelContract,
    b: Binding,
    x: ItemContext,
    p: nat,
    v: (ValueId, nat),
)
    requires
        one_member(k, b, x, p, v.0),
        v.1 >= 1 && ancestor(w.step_graph, x.s, gi.window.edge, v.1) == Some(v.0.step),
    ensures
        port_in_own_past(w, gi, k, b, x, p),
{
    reveal(one_member);
    reveal(port_in_own_past);
}

/// The one member of a port is not of the item's own past if its step lies no number of steps back.
proof fn lemma_one_strange(
    w: EvaluationContext,
    gi: Input,
    k: KernelContract,
    b: Binding,
    x: ItemContext,
    p: nat,
    v: ValueId,
)
    requires
        one_member(k, b, x, p, v),
        forall|d: nat| #[trigger] ancestor(w.step_graph, x.s, gi.window.edge, d) != Some(v.step),
    ensures
        !port_in_own_past(w, gi, k, b, x, p),
{
    reveal(one_member);
    reveal(port_in_own_past);
    assert(0 <= 0 < member_count(x.m, x.args, k.inputs[p as int], x.i));
    assert(member_id(x.m, x.args, x.names, b.inputs[p as int], x.i, 0) == Some(v));
}

/// What a carry operand asks, once its term has the value `c`.
proof fn lemma_carry_asks(
    w: EvaluationContext,
    gi: Input,
    k: KernelContract,
    b: Binding,
    x: ItemContext,
    init: nat,
    cont: Affine,
)
    requires
        carry_eval(x.m, x.args, k, init, cont, x.i) is Some,
    ensures
        carry_members_exact(w, gi, k, b, x, init, cont) == if carry_eval(
            x.m,
            x.args,
            k,
            init,
            cont,
            x.i,
        )->Some_0 >= 0 {
            &&& x.i >= 1 && gi.window.pick is Each
            &&& window_steps(w.step_graph, x.s, gi.window).len() == 1
            &&& item_step(x.m, x.args, x.names, b, x.i - 1) == Some(
                window_steps(w.step_graph, x.s, gi.window)[0],
            )
            &&& port_in_own_past(w, gi, k, b, x, init)
        } else {
            port_members_exact(w, gi, k, b, x, init)
        },
{
    reveal(carry_members_exact);
}

/// The one member of each port at item `t`.
proof fn lemma_members(m: Mem, o: Operand, old: Affine, t: int)
    requires
        0 <= t < 3,
    ensures
        one_member(
            piece(o),
            piece_bound(old),
            item_at(m, t),
            0,
            ValueId { step: StepId((t + 1) as nat), node: nid(0, 0) },
        ),
        old == constant_affine(0) ==> one_member(
            piece(o),
            piece_bound(old),
            item_at(m, t),
            1,
            ValueId { step: StepId(0), node: nid(1, 0) },
        ),
        old == along(0, 1) && t == 1 ==> one_member(
            piece(o),
            piece_bound(old),
            item_at(m, t),
            1,
            ValueId { step: StepId(4), node: nid(1, 0) },
        ),
{
    reveal(one_member);
    lemma_counts(m, o, t);
    lemma_names(m, old, t);
}

/// What the carry operand's term is worth at item `t`.
proof fn lemma_term(m: Mem, o: Operand, c: int, t: int)
    requires
        0 <= t < 3,
    ensures
        carry_eval(m, piece_args(), piece(o), 1, along(c, 1), t) == Some(c + t),
{
    lemma_counts(m, o, t);
}

/// The input operand is bound as a port: port 0 has the window of the item's own step.
proof fn lemma_bound_input(w: EvaluationContext, m: Mem, o: Operand, old: Affine, t: int, bi: int)
    requires
        0 <= t < 3 && 0 <= bi < 2,
    ensures
        reads_right(w, m, o, old, t, (bi, 0)) == port_members_exact(
            on_chain(w),
            reads_state(0).inputs[0],
            piece(o),
            piece_bound(old),
            item_at(m, t),
            0,
        ),
{
    hide(window_steps);
    reveal(port_members_exact);
    reveal(reads_right);
    lemma_item(m, old, t);
    lemma_parts(o, old);
    lemma_graph(w);
}

/// A carry operand is bound as one, to the graph input one step back.
proof fn lemma_bound_carry(
    w: EvaluationContext,
    m: Mem,
    c: (nat, nat, int),
    old: Affine,
    t: int,
    bi: int,
)
    requires
        0 <= t < 3 && 0 <= bi < 2,
    ensures
        reads_right(w, m, carried(c.0, c.1, c.2), old, t, (bi, 1)) == carry_members_exact(
            on_chain(w),
            reads_state(0).inputs[1],
            piece(carried(c.0, c.1, c.2)),
            piece_bound(old),
            item_at(m, t),
            c.0,
            along(c.2, 1),
        ),
{
    reveal(reads_right);
    lemma_item(m, old, t);
    lemma_parts(carried(c.0, c.1, c.2), old);
    lemma_graph(w);
}

/// The input operand of the state and of the result reads the item's own input.
proof fn lemma_reads_input(w: EvaluationContext, m: Mem, t: int, bi: int)
    requires
        0 <= t < 3 && 0 <= bi < 2,
    ensures
        reads_right(w, m, right(), constant_affine(0), t, (bi, 0)),
{
    lemma_bound_input(w, m, right(), constant_affine(0), t, bi);
    lemma_members(m, right(), constant_affine(0), t);
    lemma_windows(t);
    lemma_step_graph(w);
    lemma_one_exact(
        on_chain(w),
        reads_state(0).inputs[0],
        piece(right()),
        piece_bound(constant_affine(0)),
        item_at(m, t),
        0,
        ValueId { step: StepId((t + 1) as nat), node: nid(0, 0) },
    );
}

/// The carry operand of both reads the state of the step before, and port 1 is of the item's own
/// past.
proof fn lemma_reads_state(w: EvaluationContext, m: Mem, t: int, bi: int)
    requires
        0 <= t < 3 && 0 <= bi < 2,
    ensures
        reads_right(w, m, right(), constant_affine(0), t, (bi, 1)),
{
    let (w1, gi, k, b, x) = (
        on_chain(w),
        reads_state(0).inputs[1],
        piece(right()),
        piece_bound(constant_affine(0)),
        item_at(m, t),
    );
    let old = ValueId { step: StepId(0), node: nid(1, 0) };
    lemma_bound_carry(w, m, (1, 0, -1), constant_affine(0), t, bi);
    lemma_term(m, right(), -1, t);
    lemma_carry_asks(w1, gi, k, b, x, 1, along(-1, 1));
    lemma_members(m, right(), constant_affine(0), t);
    lemma_windows(t);
    lemma_step_graph(w);
    if t == 0 {
        lemma_one_exact(w1, gi, k, b, x, 1, old);
    } else {
        lemma_item(m, constant_affine(0), t - 1);
        lemma_back((t + 1) as nat, (t + 1) as nat);
        lemma_one_own(w1, gi, k, b, x, 1, (old, (t + 1) as nat));
    }
}

/// The form of a byte view.
pub(super) proof fn lemma_form(c: int, s: int)
    ensures
        byte_at(c, s).rank == 3 && byte_at(c, s).bounds.len() == 3 && byte_at(c, s).guards.len()
            == 0,
        byte_at(c, s).cells.len() == 1 && byte_at(c, s).write_units == byte_at(c, s).cells
            && byte_at(c, s).cells[0].dtype.width == 1,
{
    reveal(byte_at);
}

/// A point of a byte view: item, member 0, element 0, at the item's byte.
pub(super) proof fn lemma_point(m: Mem, c: int, s: int, pt: Point)
    requires
        pt.len() == 3,
    ensures
        in_box(piece_args(), pt, 3, byte_at(c, s).bounds) <==> 0 <= pt[0] < 3 && pt[1] == 0 && pt[2]
            == 0,
        point_ok(m, piece_args(), byte_at(c, s), pt) <==> 0 <= pt[0] < 3 && pt[1] == 0 && pt[2]
            == 0,
        cell_addr(m, piece_args(), pt, byte_at(c, s).cells[0]) == Some(
            Addr { device: DeviceId(0), offset: c + s * pt[0] },
        ),
        eval_linear(piece_args(), pt, byte_at(c, s).lane) is Some,
{
    reveal(byte_at);
    reveal(piece_args);
    let v = byte_at(c, s);
    lemma_terms(m, pt);
    assert(eval_linear(piece_args(), pt, v.bounds[0]) == Some(3int));
    assert(eval_linear(piece_args(), pt, v.bounds[1]) == Some(1int));
    assert(eval_linear(piece_args(), pt, v.bounds[2]) == Some(1int));
    let on = 0 <= pt[0] < 3 && pt[1] == 0 && pt[2] == 0;
    assert(in_box(piece_args(), pt, 3, v.bounds) <==> on) by {
        if on {
            assert forall|k: int|
                #![trigger eval_linear(piece_args(), pt, v.bounds[k])]
                0 <= k < 3 implies (eval_linear(piece_args(), pt, v.bounds[k]) matches Some(b) && 0
                <= pt[k] < b) by {
                assert(k == 0 || k == 1 || k == 2);
            }
        }
    }
    assert(guards_hold(m, piece_args(), pt, v.guards));
    assert(point_ok(m, piece_args(), v, pt) <==> on);
    assert(eval_affine(m, piece_args(), pt, v.cells[0].offset) == Some(c + s * pt[0]));
    assert(cell_addr(m, piece_args(), pt, v.cells[0]) == Some(
        Addr { device: DeviceId(0), offset: c + s * pt[0] },
    ));
    assert(eval_linear(piece_args(), pt, v.lane) == Some(0int));
}

/// Every member and output has one element.
proof fn lemma_view_len(m: Mem, c: int, s: int, t: int)
    ensures
        member_len_defined(piece_args(), byte_at(c, s), t, 0),
        member_len(piece_args(), byte_at(c, s), t, 0) == 1,
{
    reveal(byte_at);
    lemma_terms(m, seq![t, 0int]);
    assert(eval_linear(piece_args(), seq![t, 0int], byte_at(c, s).bounds[2]) == Some(1int));
}

/// Every member and output has a point.
proof fn lemma_view_point(m: Mem, c: int, s: int, t: int)
    requires
        0 <= t < 3,
    ensures
        has_point(m, piece_args(), byte_at(c, s), t, 0, 0),
{
    let pt = seq![t, 0int, 0int];
    lemma_point(m, c, s, pt);
    assert(at_ije(m, piece_args(), byte_at(c, s), t, 0, 0, pt));
}

/// Every member and output has one element, and it has a point.
pub(super) proof fn lemma_view(m: Mem, c: int, s: int, t: int)
    requires
        0 <= t < 3,
    ensures
        member_len_defined(piece_args(), byte_at(c, s), t, 0),
        member_len(piece_args(), byte_at(c, s), t, 0) == 1,
        has_point(m, piece_args(), byte_at(c, s), t, 0, 0),
{
    lemma_view_len(m, c, s, t);
    lemma_view_point(m, c, s, t);
}

/// The contract has three items.
proof fn lemma_three_items(m: Mem, o: Operand)
    ensures
        item_count(m, piece_args(), piece(o)) == 3 && eval_affine(
            m,
            piece_args(),
            Seq::empty(),
            piece(o).items,
        ) == Some(3int),
{
    lemma_parts(o, constant_affine(0));
    lemma_terms(m, Seq::empty());
}

/// Port `p`'s one member at item `t` has one element, which has a point and is named.
proof fn lemma_port_covered(m: Mem, t: int, p: int)
    requires
        0 <= t < 3 && 0 <= p < 2,
    ensures
        member_count(m, piece_args(), piece(right()).inputs[p], t) == 1 && members_defined(
            m,
            piece_args(),
            piece(right()).inputs[p],
            t,
        ),
        member_len_defined(piece_args(), piece(right()).inputs[p].view, t, 0),
        member_len(piece_args(), piece(right()).inputs[p].view, t, 0) == 1,
        has_point(m, piece_args(), piece(right()).inputs[p].view, t, 0, 0),
        member_id(
            m,
            piece_args(),
            piece_names(),
            piece_bound(constant_affine(0)).inputs[p],
            t,
            0,
        ) is Some,
{
    let k = piece(right());
    lemma_counts(m, right(), t);
    lemma_names(m, constant_affine(0), t);
    if p == 0 {
        assert(k.inputs[0].view == byte_at(0, 1)) by {
            lemma_parts(right(), constant_affine(0));
        }
        lemma_view(m, 0, 1, t);
    } else {
        assert(k.inputs[1].view == byte_at(3, 0)) by {
            lemma_parts(right(), constant_affine(0));
        }
        lemma_view(m, 3, 0, t);
    }
}

/// Every count of the piece is defined.
proof fn lemma_piece_counted(m: Mem)
    ensures
        counts_defined(piece(right()), piece_args(), m),
{
    hide(constant_affine);
    hide(eval_linear);
    hide(eval_affine);
    hide(item_count);
    hide(member_count);
    hide(member_len_defined);
    hide(members_defined);
    let (k, args) = (piece(right()), piece_args());
    lemma_parts(right(), constant_affine(0));
    lemma_three_items(m, right());
    assert forall|i: int, p: int| 0 <= i < 3 && 0 <= p < 2 implies #[trigger] members_defined(
        m,
        args,
        k.inputs[p],
        i,
    ) by {
        lemma_port_covered(m, i, p);
    }
    assert forall|i: int, p: int, j: int|
        0 <= i < 3 && 0 <= p < 2 && 0 <= j < member_count(
            m,
            args,
            k.inputs[p],
            i,
        ) implies #[trigger] member_len_defined(args, k.inputs[p].view, i, j) by {
        lemma_port_covered(m, i, p);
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
        lemma_counts(m, right(), i);
        assert(a == 0 || a == 1);
    }
}

/// The ports' part of the coverage.
proof fn lemma_piece_ports(w: EvaluationContext, m: Mem)
    ensures
        cover_ports(
            on_chain(w),
            piece(right()),
            piece_bound(constant_affine(0)),
            piece_args(),
            piece_names(),
            m,
        ),
{
    hide(in_box);
    hide(constant_affine);
    hide(eval_affine);
    hide(eval_linear);
    hide(has_point);
    hide(item_count);
    hide(member_count);
    hide(member_id);
    hide(member_len);
    let (k, b, args, names) = (
        piece(right()),
        piece_bound(constant_affine(0)),
        piece_args(),
        piece_names(),
    );
    lemma_parts(right(), constant_affine(0));
    lemma_three_items(m, right());
    lemma_graph(w);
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
        lemma_port_covered(m, i, p);
    }
    assert forall|i: int, p: int, j: int|
        #![trigger member_id(m, args, names, b.inputs[p], i, j)]
        0 <= i < 3 && 0 <= p < 2 && 0 <= j < member_count(
            m,
            args,
            k.inputs[p],
            i,
        ) implies match member_id(m, args, names, b.inputs[p], i, j) {
        Some(id) => member_len(args, k.inputs[p].view, i, j) == (on_chain(w).operator_graph.lens)(
            id,
        ) && member_len(args, k.inputs[p].view, i, j) > 0,
        None => false,
    } by {
        lemma_port_covered(m, i, p);
    }
}

/// The body's part of it.
proof fn lemma_piece_body(w: EvaluationContext, m: Mem)
    ensures
        cover_body(
            on_chain(w),
            piece(right()),
            piece_bound(constant_affine(0)),
            piece_args(),
            piece_names(),
            m,
        ),
{
    let (k, b, args, names) = (
        piece(right()),
        piece_bound(constant_affine(0)),
        piece_args(),
        piece_names(),
    );
    lemma_parts(right(), constant_affine(0));
    lemma_three_items(m, right());
    lemma_graph(w);
    assert forall|i: int, bi: int|
        #![trigger body_value_id(m, args, names, b, i, bi)]
        0 <= i < 3 && 0 <= bi < 2 implies match body_value_id(m, args, names, b, i, bi) {
        Some(id) => body_len(m, args, k, i, bi) == Some(
            (on_chain(w).operator_graph.lens)(id) as int,
        ),
        None => false,
    } by {
        lemma_item(m, constant_affine(0), i);
        lemma_terms(m, seq![i]);
    }
}

/// What the output stores at item `t`: one value, of one element.
proof fn lemma_output_covered(m: Mem, t: int)
    requires
        0 <= t < 3,
    ensures
        output_member_ids(
            m,
            piece_args(),
            piece_names(),
            piece(right()),
            piece_bound(constant_affine(0)),
            0,
            t,
        ) == seq![Some(ValueId { step: StepId((t + 1) as nat), node: nid(1, 0) })],
        member_len_defined(piece_args(), byte_at(4, 1), t, 0) && member_len(
            piece_args(),
            byte_at(4, 1),
            t,
            0,
        ) == 1,
        has_point(m, piece_args(), byte_at(4, 1), t, 0, 0),
{
    lemma_parts(right(), constant_affine(0));
    lemma_item(m, constant_affine(0), t);
    lemma_view(m, 4, 1, t);
}

/// The outputs' part of it.
proof fn lemma_piece_outputs(w: EvaluationContext, m: Mem)
    ensures
        cover_outputs(
            on_chain(w),
            piece(right()),
            piece_bound(constant_affine(0)),
            piece_args(),
            piece_names(),
            m,
        ),
{
    hide(in_box);
    hide(constant_affine);
    hide(eval_affine);
    hide(eval_linear);
    hide(has_point);
    hide(item_count);
    hide(live_at);
    hide(member_len);
    hide(member_len_defined);
    hide(output_member_ids);
    hide(point_ok);
    let (k, b, args, names) = (
        piece(right()),
        piece_bound(constant_affine(0)),
        piece_args(),
        piece_names(),
    );
    lemma_parts(right(), constant_affine(0));
    lemma_three_items(m, right());
    lemma_graph(w);
    assert forall|o: int, i: int|
        #![trigger output_member_ids(m, args, names, k, b, o, i)]
        0 <= o < 1 && 0 <= i < 3 implies {
        let ids = output_member_ids(m, args, names, k, b, o, i);
        &&& ids.len() == 1 && ids[0] is Some
        &&& member_len_defined(args, k.outputs[o].view, i, 0) && member_len(
            args,
            k.outputs[o].view,
            i,
            0,
        ) == 1
        &&& has_point(m, args, k.outputs[o].view, i, 0, 0)
    } by {
        lemma_output_covered(m, i);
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
        lemma_output_covered(m, pt[0]);
    }
}

/// The views have the three coordinates, and no output has a live guard.
proof fn lemma_piece_shaped()
    ensures
        views_shaped(piece(right())) && live_shaped(piece(right())),
{
    lemma_parts(right(), constant_affine(0));
    lemma_form(0, 1);
    lemma_form(3, 0);
    lemma_form(4, 1);
}

/// The clauses of the binding that name the graph and the contract alone.
proof fn lemma_piece_follows(w: EvaluationContext)
    ensures
        forall|bi: int, a: int|
            0 <= bi < 2 && 0 <= a < 2 ==> #[trigger] operand_follows(
                on_chain(w).operator_graph,
                piece(right()),
                piece_bound(constant_affine(0)),
                bi,
                a,
            ),
        output_follows(piece(right()), piece_bound(constant_affine(0)), 0),
        affine_dims_below(constant_affine(-2), 1) && affine_dims_below(along(0, 1), 1),
        ports_used(piece(right())),
{
    reveal(operand_follows);
    reveal(carry_follows);
    assert(affine_dims_below(along(-1, 1), 1) && affine_dims_below(along(0, 1), 1)) by {
        reveal(along);
    }
    lemma_no_pin();
    lemma_parts(right(), constant_affine(0));
    lemma_graph(w);
    assert forall|p: int| 0 <= p < 2 implies #[trigger] port_used(piece(right()), p) by {
        assert(piece(right()).body[0].args[p] == if p == 0 {
            Operand::Input(0)
        } else {
            right()
        });
    }
}

/// The items have distinct steps.
proof fn lemma_piece_distinct(m: Mem)
    ensures
        forall|i1: int, i2: int|
            0 <= i1 < 3 && 0 <= i2 < 3 && i1 != i2 ==> #[trigger] item_step(
                m,
                piece_args(),
                piece_names(),
                piece_bound(constant_affine(0)),
                i1,
            ) != #[trigger] item_step(
                m,
                piece_args(),
                piece_names(),
                piece_bound(constant_affine(0)),
                i2,
            ),
{
    assert forall|i: int| 0 <= i < 3 implies #[trigger] item_step(
        m,
        piece_args(),
        piece_names(),
        piece_bound(constant_affine(0)),
        i,
    ) == Some(StepId((i + 1) as nat)) by {
        lemma_item(m, constant_affine(0), i);
    }
}

/// Each item's step has both nodes and is no padding.
proof fn lemma_piece_instance(w: EvaluationContext, m: Mem, i: int, bi: int)
    requires
        0 <= i < 3 && 0 <= bi < 2,
    ensures
        body_value_id(
            m,
            piece_args(),
            piece_names(),
            piece_bound(constant_affine(0)),
            i,
            bi,
        ) matches Some(id) && instantiated(on_chain(w).operator_graph, on_chain(w).step_graph, id)
            && !is_pad(on_chain(w).operator_graph, on_chain(w).step_graph, id.step),
{
    lemma_parts(right(), constant_affine(0));
    lemma_graph(w);
    lemma_item(m, constant_affine(0), i);
    assert(chain().steps[i + 1].stage == StageId(0));
}

/// No port has a zero point.
proof fn lemma_piece_zeros(w: EvaluationContext, m: Mem)
    ensures
        zero_points_ok(
            on_chain(w),
            piece(right()),
            piece_bound(constant_affine(0)),
            piece_args(),
            piece_names(),
            m,
        ),
{
    lemma_parts(right(), constant_affine(0));
    assert forall|p: int| 0 <= p < 2 implies (#[trigger] piece(right()).inputs[p]).zero.len()
        == 0 by {}
}

/// Nothing is pinned.
proof fn lemma_piece_pins(m: Mem)
    ensures
        pins_ok(piece(right()), piece_bound(constant_affine(0)), piece_args(), m),
{
    lemma_no_pin();
    lemma_parts(right(), constant_affine(0));
    lemma_no_pins(piece(right()), piece_bound(constant_affine(0)), piece_args(), m);
}

/// An element of a port is one point.
proof fn lemma_piece_single(m: Mem)
    ensures
        ports_single(piece(right()), piece_args(), m),
{
    lemma_parts(right(), constant_affine(0));
    lemma_form(0, 1);
    lemma_form(3, 0);
    lemma_view_single_plain(byte_at(0, 1), piece_args(), m);
    lemma_view_single_plain(byte_at(3, 0), piece_args(), m);
    lemma_ports_single_each(piece(right()), piece_args(), m);
}

/// No port is a copy of another.
proof fn lemma_piece_copies()
    ensures
        forall|ns: IMap<GraphNodeId, GraphNode>, kinds: IMap<OpId, OpKind>| #[trigger]
            mirrors_ok(ns, kinds, piece(right()), piece_bound(constant_affine(0))),
{
    lemma_parts(right(), constant_affine(0));
    lemma_no_mirrors(piece(right()), piece_bound(constant_affine(0)));
}

/// The body nodes are nodes of the graph, with the operators the contract says.
proof fn lemma_piece_nodes(w: EvaluationContext)
    ensures
        piece_bound(constant_affine(0)).body_nodes.no_duplicates(),
        ({
            let (g, k, b) = (
                on_chain(w).operator_graph,
                piece(right()),
                piece_bound(constant_affine(0)),
            );
            forall|bi: int|
                0 <= bi < 2 ==> {
                    &&& g.nodes.contains_key(#[trigger] b.body_nodes[bi])
                    &&& g.nodes[b.body_nodes[bi]].op == k.body[bi].op
                    &&& g.kinds.contains_key(k.body[bi].op)
                    &&& (g.kinds[k.body[bi].op] is Continuous || g.kinds[k.body[bi].op] is Discrete)
                    &&& g.nodes[b.body_nodes[bi]].inputs.len() == k.body[bi].args.len()
                }
        }),
{
    lemma_parts(right(), constant_affine(0));
    lemma_graph(w);
    assert(nid(1, 0) != nid(2, 0));
}

/// Operand `a` of body node `bi` reads at item `i` what the graph says.
proof fn lemma_piece_read(w: EvaluationContext, m: Mem, i: int, bi: int, a: int)
    requires
        0 <= i < 3 && 0 <= bi < 2 && 0 <= a < 2,
    ensures
        members_exact(
            on_chain(w),
            piece(right()),
            piece_bound(constant_affine(0)),
            piece_args(),
            piece_names(),
            m,
            i,
            bi,
            a,
        ),
{
    if a == 0 {
        lemma_reads_input(w, m, i, bi);
    } else {
        lemma_reads_state(w, m, i, bi);
    }
    assert(reads_right(w, m, right(), constant_affine(0), i, (bi, a)));
    reveal(reads_right);
}

/// How long the lists of the contract and of the binding are, and how the outputs stand.
proof fn lemma_sizes()
    ensures
        ({
            let (k, b) = (piece(right()), piece_bound(constant_affine(0)));
            &&& k.inputs.len() == 2 && k.body.len() == 2 && k.outputs.len() == 1
            &&& b.inputs.len() == 2 && b.body_nodes.len() == 2 && b.outputs.len() == 1
            &&& forall|bi: int| 0 <= bi < 2 ==> (#[trigger] k.body[bi]).args.len() == 2
            &&& forall|p: int| 0 <= p < 2 ==> (#[trigger] b.inputs[p]).element == elem_affine()
            &&& b.item_group == constant_affine(-2) && b.item_index == along(0, 1)
            &&& k.outputs[0].view == byte_at(4, 1)
        }),
{
    lemma_parts(right(), constant_affine(0));
}

/// The coverage half of the binding, from its parts.
proof fn lemma_piece_covered(w: EvaluationContext, m: Mem)
    ensures
        coverage_ok(
            on_chain(w),
            piece(right()),
            piece_bound(constant_affine(0)),
            piece_args(),
            piece_names(),
            m,
        ),
{
    lemma_piece_shaped();
    lemma_piece_counted(m);
    lemma_piece_ports(w, m);
    lemma_piece_body(w, m);
    lemma_piece_outputs(w, m);
}

/// The clauses about what each item reads and is.
proof fn lemma_piece_run(w: EvaluationContext, m: Mem)
    ensures
        ({
            let (w1, k, b, args, names) = (
                on_chain(w),
                piece(right()),
                piece_bound(constant_affine(0)),
                piece_args(),
                piece_names(),
            );
            let n = item_count(m, args, k);
            &&& forall|i: int, bi: int|
                #![trigger body_value_id(m, args, names, b, i, bi)]
                0 <= i < n && 0 <= bi < k.body.len() ==> match body_value_id(
                    m,
                    args,
                    names,
                    b,
                    i,
                    bi,
                ) {
                    Some(id) => instantiated(w1.operator_graph, w1.step_graph, id) && !is_pad(
                        w1.operator_graph,
                        w1.step_graph,
                        id.step,
                    ),
                    None => false,
                }
            &&& forall|i1: int, i2: int|
                0 <= i1 < n && 0 <= i2 < n && i1 != i2 ==> #[trigger] item_step(
                    m,
                    args,
                    names,
                    b,
                    i1,
                ) != #[trigger] item_step(m, args, names, b, i2)
        }),
{
    let (w1, k, b, args, names) = (
        on_chain(w),
        piece(right()),
        piece_bound(constant_affine(0)),
        piece_args(),
        piece_names(),
    );
    lemma_sizes();
    lemma_three_items(m, right());
    lemma_piece_distinct(m);
    assert forall|i: int, bi: int|
        #![trigger body_value_id(m, args, names, b, i, bi)]
        0 <= i < 3 && 0 <= bi < 2 implies match body_value_id(m, args, names, b, i, bi) {
        Some(id) => instantiated(w1.operator_graph, w1.step_graph, id) && !is_pad(
            w1.operator_graph,
            w1.step_graph,
            id.step,
        ),
        None => false,
    } by {
        lemma_piece_instance(w, m, i, bi);
    }
}

/// **`cont` one step early**: item 0 would go on from an item that is not there.
proof fn lemma_control_one_early(w: EvaluationContext, m: Mem)
    ensures
        !reads_right(w, m, carried(1, 0, 0), constant_affine(0), 0, (0, 1)),
{
    lemma_bound_carry(w, m, (1, 0, 0), constant_affine(0), 0, 0);
    lemma_term(m, carried(1, 0, 0), 0, 0);
    lemma_carry_asks(
        on_chain(w),
        reads_state(0).inputs[1],
        piece(carried(1, 0, 0)),
        piece_bound(constant_affine(0)),
        item_at(m, 0),
        1,
        along(0, 1),
    );
}

/// **`cont` one step late**: item 1 would start from the state from before the launch, one step too
/// old.
proof fn lemma_control_one_late(w: EvaluationContext, m: Mem)
    ensures
        !reads_right(w, m, carried(1, 0, -2), constant_affine(0), 1, (0, 1)),
{
    let (w1, gi, k, b, x) = (
        on_chain(w),
        reads_state(0).inputs[1],
        piece(carried(1, 0, -2)),
        piece_bound(constant_affine(0)),
        item_at(m, 1),
    );
    lemma_bound_carry(w, m, (1, 0, -2), constant_affine(0), 1, 0);
    lemma_term(m, carried(1, 0, -2), -2, 1);
    lemma_carry_asks(w1, gi, k, b, x, 1, along(-2, 1));
    lemma_members(m, carried(1, 0, -2), constant_affine(0), 1);
    lemma_windows(1);
    lemma_step_graph(w);
    lemma_one_exact(w1, gi, k, b, x, 1, ValueId { step: StepId(0), node: nid(1, 0) });
}

/// **The port and the body node exchanged, the wrong body node, or one past the end**: port 0 holds
/// another node's values, body node 1 is the result, not the state, and there is no body node 2.
proof fn lemma_control_exchanged(w: EvaluationContext)
    ensures
        !operand_follows(
            on_chain(w).operator_graph,
            piece(carried(0, 1, -1)),
            piece_bound(constant_affine(0)),
            0,
            1,
        ),
        !operand_follows(
            on_chain(w).operator_graph,
            piece(carried(0, 0, -1)),
            piece_bound(constant_affine(0)),
            0,
            1,
        ),
        !operand_follows(
            on_chain(w).operator_graph,
            piece(carried(1, 1, -1)),
            piece_bound(constant_affine(0)),
            0,
            1,
        ),
        !operand_follows(
            on_chain(w).operator_graph,
            piece(carried(1, 2, -1)),
            piece_bound(constant_affine(0)),
            0,
            1,
        ),
{
    reveal(operand_follows);
    reveal(carry_follows);
    lemma_parts(carried(0, 1, -1), constant_affine(0));
    lemma_parts(carried(0, 0, -1), constant_affine(0));
    lemma_parts(carried(1, 1, -1), constant_affine(0));
    lemma_parts(carried(1, 2, -1), constant_affine(0));
    lemma_graph(w);
    assert(nid(0, 0) != nid(1, 0) && nid(1, 0) != nid(2, 0));
}

/// **A neighbour's item**: at item 1 port 1 names another request's state. The operator does not
/// take it there, but the kernel may read it, and an element that is not finite would fault this
/// request's item.
proof fn lemma_control_neighbour(w: EvaluationContext, m: Mem)
    ensures
        !reads_right(w, m, right(), along(0, 1), 1, (0, 1)),
{
    let (w1, gi, k, b, x) = (
        on_chain(w),
        reads_state(0).inputs[1],
        piece(right()),
        piece_bound(along(0, 1)),
        item_at(m, 1),
    );
    lemma_bound_carry(w, m, (1, 0, -1), along(0, 1), 1, 0);
    lemma_term(m, right(), -1, 1);
    lemma_carry_asks(w1, gi, k, b, x, 1, along(-1, 1));
    lemma_members(m, right(), along(0, 1), 1);
    lemma_step_graph(w);
    assert forall|d: nat| #[trigger]
        ancestor(w1.step_graph, x.s, gi.window.edge, d) != Some(StepId(4)) by {
        lemma_back_is_earlier(chain(), StepId(2), EdgeId(0), d);
    }
    lemma_one_strange(w1, gi, k, b, x, 1, ValueId { step: StepId(4), node: nid(1, 0) });
}

/// **A circle inside one item**: the state node reading its own value of the same item is refused.
/// The carry operand names the same node (`lemma_three_steps`), at the item before.
proof fn lemma_control_circle(w: EvaluationContext)
    ensures
        !operand_follows(
            on_chain(w).operator_graph,
            piece(Operand::Body(0)),
            piece_bound(constant_affine(0)),
            0,
            1,
        ),
{
    reveal(operand_follows);
    lemma_parts(Operand::Body(0), constant_affine(0));
}

/// **A fault goes on with the state**: where an item goes on from the one before it and that value
/// is a `Fault`, so is the item's.
proof fn lemma_fault_carries(r: UnitRun, i: int, bi: int, a: int)
    requires
        i >= 1,
        0 <= a < r.k.body[bi].args.len(),
        match r.k.body[bi].args[a] {
            Operand::Carry { init, body, cont } => {
                &&& body_faulted_at(r, i - 1, body as int)
                &&& carry_eval(entry(r.ev), r.ev.args, r.k, init, cont, i) is Some
                &&& carry_eval(entry(r.ev), r.ev.args, r.k, init, cont, i)->Some_0 >= 0
            },
            _ => false,
        },
    ensures
        body_faulted_at(r, i, bi),
{
    lemma_body_faulted_at(r, i, bi);
    let o = r.k.body[bi].args[a];
    lemma_operand_out_at(false, r, i, bi, o);
    assert(taken_out(false, r, i, bi, taken_at(r.k, r.ev.args, entry(r.ev), i, o, 0))) by {
        reveal(taken_out);
        reveal(body_out_at);
    }
}

} // verus!
