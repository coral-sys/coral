//! The replicated sampler binds (`sampler::sampler_contract`).
//!
//! The binding is built up. The kernel's text with rank 0's ports alone is a `joint` unit (one op,
//! three ports, two outputs). Launched once a rank it is another contract with the same text, so it
//! binds too (`same_text`). Each of rank 1's three copies is one more mirror port (`add_mirror`),
//! and the result is the served contract, field by field.
use crate::add_mirror::*;
use crate::head_model::*;
use crate::head_units::*;
use crate::joint::*;
use crate::local::*;
use crate::model::*;
use crate::plain::*;
#[cfg(verus_keep_ghost)]
use crate::ranks::step_id;
use crate::same_text::*;
use crate::token::*;
use crate::sampler::*;
use crate::table::*;
use crate::tile::*;
use crate::unit::*;
use crate::units::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use crate::terms::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- What it needs
/// `g` holds the sampler: the token reads the step's logits, words and position, its op is
/// discrete, and every serving step instantiates it. Opaque: `lemma_sampler_node`.
#[verifier::opaque]
pub open spec fn is_split_sampler(g: OperatorGraph) -> bool {
    &&& g.padding.pad is None
    &&& g.nodes.contains_key(n_token())
    &&& g.nodes[n_token()] == token_node()
    &&& g.kinds.contains_key(op_sample())
    &&& g.kinds[op_sample()] is Discrete
    &&& g.stages.contains_key(split_stage())
    &&& g.stages[split_stage()].contains(n_token())
}

pub proof fn lemma_sampler_node(g: OperatorGraph)
    requires
        is_split_sampler(g),
    ensures
        g.padding.pad is None,
        g.nodes.contains_key(n_token()),
        g.nodes[n_token()] == token_node(),
        g.kinds.contains_key(op_sample()),
        g.kinds[op_sample()] is Discrete,
        g.stages.contains_key(split_stage()),
        g.stages[split_stage()].contains(n_token()),
{
    reveal(is_split_sampler);
}

/// The eight tables are placed, for `b` rows of `v` logits; the two token tables lie on different
/// devices.
pub open spec fn sampler_args(args: Args, b: nat, v: nat) -> bool {
    &&& tile_ok(args, t_logits(0), b, v) && tile_ok(args, t_logits(1), b, v)
    &&& table_ok(args, b_words(0), b) && table_ok(args, b_words(1), b)
    &&& table_ok(args, b_pos(0), b) && table_ok(args, b_pos(1), b)
    &&& table_ok(args, b_token(0), b) && table_ok(args, b_token(1), b)
    &&& args.base[b_token(0)].device != args.base[b_token(1)].device
}

/// Item `i` names a serving step whose logits, words, position and token have the kernel's lengths.
pub open spec fn sampler_item(w: EvaluationContext, names: Names, v: nat, i: int) -> bool {
    &&& names.contains_key(ItemKey { group: -2, index: i })
    &&& (w.operator_graph.lens)(step_id(names, i, n_logits())) == v && 0 < v
    &&& (w.operator_graph.lens)(step_id(names, i, n_words())) == words()
    &&& (w.operator_graph.lens)(step_id(names, i, n_pos())) == 1
    &&& (w.operator_graph.lens)(step_id(names, i, n_token())) == 1
    &&& instantiated(w.operator_graph, w.step_graph, step_id(names, i, n_token()))
}

pub open spec fn sampler_names_ok(w: EvaluationContext, names: Names, v: nat, b: nat) -> bool {
    &&& forall|i: int| 0 <= i < b ==> #[trigger] sampler_item(w, names, v, i)
    &&& forall|i: int, j: int|
        0 <= i < b && 0 <= j < b && i != j ==> #[trigger] names[ItemKey { group: -2, index: i }]
            != #[trigger] names[ItemKey { group: -2, index: j }]
}

// ---------------------------------------------------------------- Rank 0's ports, both ranks'
// tokens
/// Rank `q`'s copy of input `p`.
pub open spec fn copy_view(q: nat, p: int, c: SampleCodecs) -> View {
    if p == 0 {
        tile_view(t_logits(q), c.real)
    } else if p == 1 {
        words_view(q, c)
    } else {
        pos_view(q, c)
    }
}

pub open spec fn copy_node(p: int) -> GraphNodeId {
    if p == 0 {
        n_logits()
    } else if p == 1 {
        n_words()
    } else {
        n_pos()
    }
}

pub open spec fn copy_len(p: int, v: nat) -> nat {
    if p == 0 {
        v
    } else if p == 1 {
        words()
    } else {
        1
    }
}

/// Opaque: `lemma_sampler_joint` states its fields.
#[verifier::opaque]
pub open spec fn sampler_joint(c: SampleCodecs) -> Joint {
    Joint {
        launches: seq![rank_launch(8, 0, seq![b_logits(0), b_words(0), b_pos(0), b_token(0)])],
        op: op_sample(),
        items: aff(param(p_b()), seq![]),
        len: lin(1, seq![]),
        int_pre: seq![],
        ins: seq![copy_view(0, 0, c), copy_view(0, 1, c), copy_view(0, 2, c)],
        outs: seq![token_view(0, c), token_view(1, c)],
        side_reads: seq![],
        side_writes: seq![],
    }
}

#[verifier::opaque]
pub open spec fn sampler_names() -> JointNames {
    JointNames {
        ins: seq![item_target(n_logits()), item_target(n_words()), item_target(n_pos())],
        out: item_target(n_token()),
    }
}

proof fn lemma_sampler_joint(c: SampleCodecs)
    ensures
        sampler_joint(c).op == op_sample(),
        sampler_joint(c).items == aff(param(p_b()), seq![]),
        sampler_joint(c).len == lin(1, seq![]),
        sampler_joint(c).ins.len() == 3,
        forall|p: int| 0 <= p < 3 ==> #[trigger] sampler_joint(c).ins[p] == copy_view(0, p, c),
        sampler_joint(c).outs.len() == 2,
        sampler_joint(c).outs[0] == token_view(0, c),
        sampler_joint(c).outs[1] == token_view(1, c),
        sampler_names().ins.len() == 3,
        forall|p: int|
            0 <= p < 3 ==> #[trigger] sampler_names().ins[p] == item_target(copy_node(p)),
        sampler_names().out == item_target(n_token()),
{
    reveal(sampler_joint);
    reveal(sampler_names);
}

/// Rank `q`'s copy of input `p` stores row `i` whole, and reads no index word.
proof fn lemma_copy_row(m: Mem, args: Args, q: nat, p: int, c: SampleCodecs, b: nat, v: nat, i: int)
    requires
        sampler_args(args, b, v),
        q < 2,
        0 <= p < 3,
        0 <= i < b,
    ensures
        joint_stored(args, m, copy_view(q, p, c), i, copy_len(p, v)),
{
    if p == 0 {
        lemma_tile_row(m, args, t_logits(q), c.real, b, v, i);
    } else if p == 1 {
        lemma_table_row(m, args, b_words(q), 4, words(), c.word, b, i);
    } else {
        lemma_table_row(m, args, b_pos(q), 8, 1, c.long, b, i);
    }
}

proof fn lemma_copy_plain(q: nat, p: int, c: SampleCodecs)
    requires
        0 <= p < 3,
    ensures
        view_no_index_words(copy_view(q, p, c)),
        view_flat(copy_view(q, p, c)),
{
    if p == 0 {
        lemma_tile_no_index_words(t_logits(q), c.real);
    } else if p == 1 {
        lemma_table_plain(b_words(q), 4, words(), c.word);
    } else {
        lemma_table_plain(b_pos(q), 8, 1, c.long);
    }
}

proof fn lemma_key_step(m: Mem, args: Args, names: Names, i: int, n: nat)
    requires
        names.contains_key(ItemKey { group: -2, index: i }),
    ensures
        item_step(m, args, names, joint_binding(sampler_names(), n), i) == Some(
            names[ItemKey { group: -2, index: i }],
        ),
{
    reveal(sampler_names);
    lemma_joint_bound(sampler_names(), n);
    lemma_item_key(m, args, seq![i], n_token());
}

proof fn lemma_key_member(m: Mem, args: Args, names: Names, i: int, n: GraphNodeId)
    requires
        names.contains_key(ItemKey { group: -2, index: i }),
    ensures
        member_id(m, args, names, item_target(n), i, 0) == Some(step_id(names, i, n)),
{
    lemma_item_key(m, args, seq![i, 0], n);
    lemma_item_target(n);
}

proof fn lemma_joint_side_node(g: OperatorGraph, c: SampleCodecs)
    requires
        is_split_sampler(g),
    ensures
        joint_node(g, sampler_joint(c), sampler_names()),
{
    let (l, ln) = (sampler_joint(c), sampler_names());
    lemma_sampler_joint(c);
    lemma_sampler_node(g);
    lemma_item_target(n_token());
    assert forall|p: int| 0 <= p < 3 implies #[trigger] view_flat(l.ins[p]) && ln.ins[p].node
        == copy_node(p) && ln.ins[p].element == elem_affine() && ln.ins[p].pin.get() is None by {
        lemma_copy_plain(0, p, c);
        lemma_item_target(copy_node(p));
    }
    assert forall|p: int| 0 <= p < ln.ins.len() implies token_node().inputs[p].source == (
    #[trigger] ln.ins[p]).node && ln.ins[p].element == elem_affine()
        && ln.ins[p].pin.get() is None by {
        assert(view_flat(l.ins[p]));
    }
    lemma_table_plain(b_token(0), 8, 1, c.long);
    lemma_table_plain(b_token(1), 8, 1, c.long);
}

/// `joint_out` of a unit with two outputs.
proof fn lemma_joint_out_two(l: Joint, args: Args, m: Mem, b: nat, v0: View, v1: View)
    requires
        eval_affine(m, args, Seq::empty(), l.items) == Some(b as int),
        l.outs.len() == 2,
        l.outs[0] == v0,
        l.outs[1] == v1,
        joint_owned(args, m, v0, b),
        joint_owned(args, m, v1, b),
        views_separate(m, args, v0, v1),
        views_separate(m, args, v1, v0),
    ensures
        joint_out(l, args, m, b),
{
    assert forall|o: int| 0 <= o < l.outs.len() implies joint_owned(
        args,
        m,
        #[trigger] l.outs[o],
        b,
    ) by {
        assert(o == 0 || o == 1);
    }
    assert forall|o1: int, o2: int|
        0 <= o1 < l.outs.len() && 0 <= o2 < l.outs.len() && o1 != o2 implies views_separate(
        m,
        args,
        #[trigger] l.outs[o1],
        #[trigger] l.outs[o2],
    ) by {
        assert((o1 == 0 && o2 == 1) || (o1 == 1 && o2 == 0));
    }
}

proof fn lemma_joint_side(w: EvaluationContext, c: SampleCodecs, args: Args, m: Mem, b: nat, v: nat)
    requires
        is_split_sampler(w.operator_graph),
        sampler_args(args, b, v),
    ensures
        joint_node(w.operator_graph, sampler_joint(c), sampler_names()),
        joint_out(sampler_joint(c), args, m, b),
{
    lemma_joint_side_node(w.operator_graph, c);
    lemma_sampler_joint(c);
    lemma_lin_var(args, Seq::empty(), Var::Param(p_b()), b as int);
    lemma_aff_without_words(m, args, Seq::empty(), param(p_b()));
    lemma_table_owned(m, args, b_token(0), 8, 1, c.long, b);
    lemma_table_owned(m, args, b_token(1), 8, 1, c.long, b);
    lemma_tables_apart(m, args, b_token(0), b_token(1), 8, 1, c.long);
    lemma_tables_apart(m, args, b_token(1), b_token(0), 8, 1, c.long);
    lemma_joint_out_two(sampler_joint(c), args, m, b, token_view(0, c), token_view(1, c));
}

proof fn lemma_sampler_item(
    w: EvaluationContext,
    c: SampleCodecs,
    args: Args,
    names: Names,
    m: Mem,
    b: nat,
    v: nat,
    i: int,
)
    requires
        sampler_args(args, b, v),
        0 <= i < b,
        sampler_item(w, names, v, i),
    ensures
        joint_item(w, sampler_joint(c), sampler_names(), args, names, m, i),
{
    reveal(joint_item);
    lemma_sampler_joint(c);
    lemma_item_target(n_token());
    lemma_key_step(m, args, names, i, 2);
    lemma_lin_const(args, seq![i], 1);
    lemma_table_row(m, args, b_token(0), 8, 1, c.long, b, i);
    lemma_table_row(m, args, b_token(1), 8, 1, c.long, b, i);
}

/// The token's input `p` is read in the token's own step.
proof fn lemma_sampler_window(w: EvaluationContext, p: int, s: StepId)
    requires
        is_split_sampler(w.operator_graph),
        0 <= p < 3,
    ensures
        window_steps(
            w.step_graph,
            s,
            w.operator_graph.nodes[sampler_names().out.node].inputs[p].window,
        ) == seq![s],
{
    reveal(sampler_names);
    lemma_sampler_node(w.operator_graph);
    lemma_item_target(n_token());
    lemma_now_window(w.step_graph, s, copy_node(p));
    assert(token_node().inputs[p] == cur(copy_node(p)));
}

/// Input `p` has its value's length.
proof fn lemma_sampler_len(w: EvaluationContext, names: Names, v: nat, p: int, i: int)
    requires
        sampler_item(w, names, v, i),
        0 <= p < 3,
    ensures
        (w.operator_graph.lens)(step_id(names, i, copy_node(p))) == copy_len(p, v),
{
}

proof fn lemma_sampler_port(
    w: EvaluationContext,
    c: SampleCodecs,
    args: Args,
    names: Names,
    m: Mem,
    b: nat,
    v: nat,
    p: int,
    i: int,
)
    requires
        is_split_sampler(w.operator_graph),
        sampler_args(args, b, v),
        0 <= p < 3,
        0 <= i < b,
        sampler_item(w, names, v, i),
    ensures
        joint_port(w, sampler_joint(c), sampler_names(), args, names, m, p, i),
{
    let s = names[ItemKey { group: -2, index: i }];
    lemma_sampler_joint(c);
    lemma_item_target(copy_node(p));
    lemma_key_step(m, args, names, i, 2);
    lemma_key_member(m, args, names, i, copy_node(p));
    lemma_sampler_window(w, p, s);
    lemma_sampler_len(w, names, v, p, i);
    lemma_copy_row(m, args, 0, p, c, b, v, i);
    lemma_joint_port_intro(w, sampler_joint(c), sampler_names(), args, names, m, p, i, s, s);
}

/// The kernel with rank 0's ports, as one launch, binds.
proof fn lemma_sampler_joint_ok(
    w: EvaluationContext,
    c: SampleCodecs,
    args: Args,
    names: Names,
    m: Mem,
    b: nat,
    v: nat,
)
    requires
        is_split_sampler(w.operator_graph),
        sampler_args(args, b, v),
        sampler_names_ok(w, names, v, b),
    ensures
        joint_ok(w, sampler_joint(c), sampler_names(), args, names, m, b),
{
    let (l, ln) = (sampler_joint(c), sampler_names());
    lemma_sampler_joint(c);
    lemma_joint_side(w, c, args, m, b, v);
    assert forall|i: int| 0 <= i < b implies #[trigger] joint_item(w, l, ln, args, names, m, i) by {
        assert(sampler_item(w, names, v, i));
        lemma_sampler_item(w, c, args, names, m, b, v, i);
    }
    assert forall|p: int, i: int| 0 <= p < l.ins.len() && 0 <= i < b implies #[trigger] joint_port(
        w,
        l,
        ln,
        args,
        names,
        m,
        p,
        i,
    ) by {
        assert(sampler_item(w, names, v, i));
        lemma_sampler_port(w, c, args, names, m, b, v, p, i);
    }
    assert forall|i1: int, i2: int|
        0 <= i1 < b && 0 <= i2 < b && i1 != i2 implies #[trigger] item_step(
        m,
        args,
        names,
        joint_binding(ln, 2),
        i1,
    ) != #[trigger] item_step(m, args, names, joint_binding(ln, 2), i2) by {
        assert(sampler_item(w, names, v, i1) && sampler_item(w, names, v, i2));
        lemma_key_step(m, args, names, i1, 2);
        lemma_key_step(m, args, names, i2, 2);
    }
    lemma_joint_intro(w, l, ln, args, names, m, b);
}

// ---------------------------------------------------------------- One launch a rank, then rank 1's
// copies
/// The served contract without its mirrors. Opaque: `lemma_sampler_base` states its fields.
#[verifier::opaque]
pub open spec fn sampler_base(c: SampleCodecs) -> KernelContract {
    KernelContract { events: sampler_contract(c).events, ..joint_contract(sampler_joint(c)) }
}

proof fn lemma_sampler_base(c: SampleCodecs)
    ensures
        same_text(joint_contract(sampler_joint(c)), sampler_base(c)),
        sampler_base(c).events == sampler_contract(c).events,
        sampler_base(c).inputs.len() == 3,
        forall|p: int|
            0 <= p < 3 ==> #[trigger] sampler_base(c).inputs[p] == port(
                copy_view(0, p, c),
                one_member(),
            ),
        sampler_base(c).body == sampler_contract(c).body,
        sampler_base(c).outputs == sampler_contract(c).outputs,
        sampler_base(c).items == sampler_contract(c).items,
{
    reveal(sampler_base);
    let l = sampler_joint(c);
    let k = joint_contract(l);
    lemma_sampler_joint(c);
    lemma_joint_contract(l);
    lemma_sampler_contract(c);
    assert forall|p: int| 0 <= p < 3 implies #[trigger] k.inputs[p] == port(
        copy_view(0, p, c),
        one_member(),
    ) by {
        reveal(joint_contract);
    }
    lemma_joint_port(l, 0);
    lemma_joint_port(l, 1);
    lemma_joint_port(l, 2);
    lemma_joint_output(l, 0);
    lemma_joint_output(l, 1);
    assert(k.outputs =~= sampler_contract(c).outputs);
    assert(k.body[0].args =~= sampler_contract(c).body[0].args);
    assert(k.body =~= sampler_contract(c).body);
}

/// The contract with the first `n` of rank 1's copies, and its binding.
pub open spec fn mirrored(c: SampleCodecs, n: nat) -> KernelContract
    decreases n,
{
    if n == 0 {
        sampler_base(c)
    } else {
        with_mirror(mirrored(c, (n - 1) as nat), copy_view(1, n - 1, c), (n - 1) as nat)
    }
}

pub open spec fn mirrored_names(n: nat) -> Binding
    decreases n,
{
    if n == 0 {
        joint_binding(sampler_names(), 2)
    } else {
        with_name(mirrored_names((n - 1) as nat), (n - 1) as nat)
    }
}

/// With all three, it is the served contract and its binding.
proof fn lemma_mirrored_is(c: SampleCodecs)
    ensures
        mirrored(c, 3) == sampler_contract(c),
        mirrored_names(3) == sampler_binding(),
{
    reveal(with_mirror);
    reveal(with_name);
    reveal_with_fuel(mirrored, 4);
    reveal_with_fuel(mirrored_names, 4);
    lemma_sampler_base(c);
    lemma_sampler_contract(c);
    lemma_sampler_binding();
    lemma_joint_bound(sampler_names(), 2);
    reveal(sampler_names);
    lemma_item_target(n_token());
    let (k, k3) = (sampler_base(c), mirrored(c, 3));
    assert(k3.inputs =~= sampler_contract(c).inputs);
    assert(mirrored_names(3).inputs =~= sampler_binding().inputs);
    assert(mirrored_names(3).outputs =~= sampler_binding().outputs);
}

/// Rank 1's copy of input `p` covers what rank 0's port covers.
proof fn lemma_copies(
    m: Mem,
    args: Args,
    c: SampleCodecs,
    k: KernelContract,
    p: int,
    b: nat,
    v: nat,
)
    requires
        sampler_args(args, b, v),
        0 <= p < 3 && p < k.inputs.len(),
        k.items == aff(param(p_b()), seq![]),
        k.inputs[p] == port(copy_view(0, p, c), one_member()),
    ensures
        copies_port(k, copy_view(1, p, c), p as nat, args, m),
{
    lemma_copy_plain(1, p, c);
    lemma_lin_var(args, Seq::empty(), Var::Param(p_b()), b as int);
    lemma_aff_without_words(m, args, Seq::empty(), param(p_b()));
    assert forall|i: int, j: int|
        0 <= i < item_count(m, args, k) && 0 <= j < member_count(
            m,
            args,
            k.inputs[p],
            i,
        ) implies #[trigger] copies_member(k, copy_view(1, p, c), p as nat, args, m, i, j) by {
        lemma_lin_const(args, seq![i], 1);
        lemma_aff_without_words(m, args, seq![i], lin(1, seq![]));
        lemma_copy_row(m, args, 0, p, c, b, v, i);
        lemma_copy_row(m, args, 1, p, c, b, v, i);
    }
}

/// Before any copy: rank 0's ports, each read by the one body node.
proof fn lemma_mirrored_zero(c: SampleCodecs)
    ensures
        ({
            let k = mirrored(c, 0nat);
            &&& k.inputs.len() == 3
            &&& mirrored_names(0nat).inputs.len() == 3
            &&& k.items == aff(param(p_b()), seq![])
            &&& forall|p: int|
                0 <= p < 3 ==> #[trigger] k.inputs[p] == port(copy_view(0, p, c), one_member())
            &&& forall|p: nat| p < 3 ==> #[trigger] can_mirror(k, p)
            &&& forall|o: int| 0 <= o < k.outputs.len() ==> (#[trigger] k.outputs[o]).source is Body
        }),
{
    reveal_with_fuel(mirrored, 1);
    reveal_with_fuel(mirrored_names, 1);
    lemma_sampler_base(c);
    lemma_sampler_contract(c);
    lemma_joint_bound(sampler_names(), 2);
    lemma_sampler_joint(c);
    let k = sampler_base(c);
    assert forall|p: nat| p < 3 implies #[trigger] can_mirror(k, p) by {
        assert(k.inputs[p as int] == port(copy_view(0, p as int, c), one_member()));
        assert forall|bi: int| 0 <= bi < k.body.len() implies #[trigger] body_reads(k, bi, p) by {
            assert(k.body[bi].args[p as int] == Operand::Input(p));
        }
    }
}

/// What every stage of the build keeps: rank 0's ports, which every body node reads.
proof fn lemma_mirrored_base(c: SampleCodecs, n: nat)
    requires
        n <= 3,
    ensures
        ({
            let k = mirrored(c, n);
            &&& k.inputs.len() == 3 + n
            &&& mirrored_names(n).inputs.len() == 3 + n
            &&& k.items == aff(param(p_b()), seq![])
            &&& forall|p: int|
                0 <= p < 3 ==> #[trigger] k.inputs[p] == port(copy_view(0, p, c), one_member())
            &&& forall|p: nat| p < 3 ==> #[trigger] can_mirror(k, p)
            &&& forall|o: int| 0 <= o < k.outputs.len() ==> (#[trigger] k.outputs[o]).source is Body
        }),
    decreases n,
{
    hide(can_mirror);
    if n == 0 {
        lemma_mirrored_zero(c);
    } else {
        reveal_with_fuel(mirrored, 2);
        reveal_with_fuel(mirrored_names, 2);
        let (h, b0) = (mirrored(c, (n - 1) as nat), mirrored_names((n - 1) as nat));
        let v = copy_view(1, n - 1, c);
        lemma_mirrored_base(c, (n - 1) as nat);
        assert forall|p: nat| p < 3 implies #[trigger] can_mirror(mirrored(c, n), p) && mirrored(
            c,
            n,
        ).inputs[p as int] == port(copy_view(0, p as int, c), one_member()) by {
            assert(can_mirror(h, p) && can_mirror(h, (n - 1) as nat));
            lemma_can_mirror_again(h, b0, v, (n - 1) as nat, p);
        }
        assert forall|p: int| 0 <= p < 3 implies #[trigger] mirrored(c, n).inputs[p] == port(
            copy_view(0, p, c),
            one_member(),
        ) by {
            assert(can_mirror(mirrored(c, n), p as nat));
        }
        reveal(with_mirror);
        reveal(with_name);
    }
}

proof fn lemma_mirrored_binds(
    w: EvaluationContext,
    c: SampleCodecs,
    args: Args,
    names: Names,
    m: Mem,
    b: nat,
    v: nat,
    n: nat,
)
    requires
        n <= 3,
        sampler_args(args, b, v),
        binding_ok(w, sampler_base(c), joint_binding(sampler_names(), 2), args, names, m),
    ensures
        binding_ok(w, mirrored(c, n), mirrored_names(n), args, names, m),
    decreases n,
{
    hide(binding_ok);
    reveal_with_fuel(mirrored, 2);
    reveal_with_fuel(mirrored_names, 2);
    if n > 0 {
        let h = (n - 1) as nat;
        lemma_mirrored_binds(w, c, args, names, m, b, v, h);
        lemma_mirrored_base(c, h);
        assert(can_mirror(mirrored(c, h), h));
        lemma_copies(m, args, c, mirrored(c, h), h as int, b, v);
        lemma_mirror_binding(
            w,
            mirrored(c, h),
            mirrored_names(h),
            copy_view(1, h as int, c),
            h,
            args,
            names,
            m,
        );
    }
}

/// **The served sampler binds**: item `i` picks its step's token from the step's logits, words and
/// position, and both ranks store it.
pub proof fn lemma_sampler_ok(
    w: EvaluationContext,
    c: SampleCodecs,
    args: Args,
    names: Names,
    m: Mem,
    b: nat,
    v: nat,
)
    requires
        is_split_sampler(w.operator_graph),
        sampler_args(args, b, v),
        sampler_names_ok(w, names, v, b),
    ensures
        binding_ok(w, sampler_contract(c), sampler_binding(), args, names, m),
{
    hide(binding_ok);
    let bd = joint_binding(sampler_names(), 2);
    lemma_sampler_joint(c);
    lemma_sampler_joint_ok(w, c, args, names, m, b, v);
    lemma_joint_binding(w, sampler_joint(c), sampler_names(), args, names, m, b);
    lemma_sampler_base(c);
    lemma_same_text_binds(w, joint_contract(sampler_joint(c)), sampler_base(c), bd, args, names, m);
    lemma_mirrored_binds(w, c, args, names, m, b, v, 3);
    lemma_mirrored_is(c);
}

// ---------------------------------------------------------------- The step
/// The unit evaluates no index word: its views, names and counts read none.
proof fn lemma_sampler_count_words(c: SampleCodecs, args: Args, m: Mem)
    ensures
        unit_index_words(m, args, sampler_contract(c), sampler_binding()) == ISet::<Addr>::empty(),
{
    lemma_no_pin();
    let (k, bd) = (sampler_contract(c), sampler_binding());
    lemma_sampler_contract(c);
    lemma_sampler_binding();
    lemma_item_target(n_token());
    assert(plain_ports(k));
    lemma_counts_no_index_words(m, args, k, bd);
}

/// Port `p`'s view and name read none.
proof fn lemma_sampler_port_words(c: SampleCodecs, args: Args, p: int)
    requires
        0 <= p < sampler_contract(c).inputs.len(),
    ensures
        view_words(args, sampler_contract(c).inputs[p].view, sampler_binding().inputs[p]) == ISet::<
            Addr,
        >::empty(),
{
    lemma_sampler_contract(c);
    lemma_sampler_binding();
    let (q, x) = (
        if p < 3 {
            0nat
        } else {
            1nat
        },
        if p < 3 {
            p
        } else {
            p - 3
        },
    );
    assert(sampler_contract(c).inputs[p].view == copy_view(q, x, c));
    assert(sampler_binding().inputs[p] == item_target(copy_node(x)));
    lemma_copy_plain(q, x, c);
    lemma_item_target(copy_node(x));
    lemma_view_reads_no_index_words(args, copy_view(q, x, c), item_target(copy_node(x)));
}

/// Output `o`'s view and name read none.
proof fn lemma_sampler_out_words(c: SampleCodecs, args: Args, o: int)
    requires
        0 <= o < sampler_contract(c).outputs.len(),
    ensures
        view_words(args, sampler_contract(c).outputs[o].view, sampler_binding().outputs[o])
            == ISet::<Addr>::empty(),
{
    hide(view_words);
    lemma_sampler_contract(c);
    lemma_sampler_binding();
    lemma_table_plain(b_token(o as nat), 8, 1, c.long);
    lemma_item_target(n_token());
    lemma_view_reads_no_index_words(args, token_view(o as nat, c), item_target(n_token()));
}

/// So its writes move none.
pub proof fn lemma_sampler_words(c: SampleCodecs, ev: UnitEvent)
    ensures
        words_stable(sampler_contract(c), sampler_binding(), ev),
{
    lemma_sampler_count_words(c, ev.args, entry(ev));
    assert forall|p: int| 0 <= p < sampler_contract(c).inputs.len() implies view_words(
        ev.args,
        (#[trigger] sampler_contract(c).inputs[p]).view,
        sampler_binding().inputs[p],
    ) == ISet::<Addr>::empty() by {
        lemma_sampler_port_words(c, ev.args, p);
    }
    assert forall|o: int| 0 <= o < sampler_contract(c).outputs.len() implies view_words(
        ev.args,
        (#[trigger] sampler_contract(c).outputs[o]).view,
        sampler_binding().outputs[o],
    ) == ISet::<Addr>::empty() by {
        lemma_sampler_out_words(c, ev.args, o);
    }
}

} // verus!
