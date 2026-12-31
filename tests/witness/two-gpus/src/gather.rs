//! The joint all-gather's binding: a `joint` unit whose one body node is the whole logits and whose
//! two outputs are the ranks' rank-major copies of it.
use crate::head_model::*;
use crate::head_units::*;
use crate::head_view::*;
use crate::joint::*;
use crate::local::*;
use crate::model::*;
#[cfg(verus_keep_ghost)]
use crate::ranks::step_id;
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

/// Opaque: `lemma_gather_fields` states its fields.
#[verifier::opaque]
pub open spec fn gather_joint(codec: CodecId) -> Joint {
    Joint {
        launches: seq![
            group_launch(6, 0, seq![b_share(0), b_gather(0)]),
            group_launch(6, 1, seq![b_share(1), b_gather(1)]),
        ],
        op: op_concat(),
        items: aff(param(p_b()), seq![]),
        len: param(p_v()),
        int_pre: seq![],
        ins: seq![tile_view(t_share(0), codec), tile_view(t_share(1), codec)],
        outs: seq![rm_view(0, codec), rm_view(1, codec)],
        side_reads: seq![],
        side_writes: seq![],
    }
}

/// Opaque: `lemma_gather_fields` states its fields.
#[verifier::opaque]
pub open spec fn gather_names() -> JointNames {
    JointNames {
        ins: seq![item_target(n_hpart(0)), item_target(n_hpart(1))],
        out: item_target(n_logits()),
    }
}

pub proof fn lemma_gather_fields(codec: CodecId)
    ensures
        gather_joint(codec).op == op_concat(),
        gather_joint(codec).items == aff(param(p_b()), seq![]),
        gather_joint(codec).int_pre.len() == 0,
        gather_joint(codec).len == param(p_v()),
        gather_joint(codec).ins.len() == 2,
        gather_joint(codec).ins[0] == tile_view(t_share(0), codec),
        gather_joint(codec).ins[1] == tile_view(t_share(1), codec),
        gather_joint(codec).outs.len() == 2,
        gather_joint(codec).outs[0] == rm_view(0, codec),
        gather_joint(codec).outs[1] == rm_view(1, codec),
        gather_names().ins.len() == 2,
        gather_names().ins[0] == item_target(n_hpart(0)),
        gather_names().ins[1] == item_target(n_hpart(1)),
        gather_names().out == item_target(n_logits()),
{
    reveal(gather_joint);
    reveal(gather_names);
}

/// The gather's contract and binding are its `Joint`'s.
pub proof fn lemma_gather_joint(codec: CodecId)
    ensures
        gather_contract(codec) == joint_contract(gather_joint(codec)),
        gather_binding() == joint_binding(gather_names(), 2),
{
    reveal(gather_joint);
    reveal(gather_names);
    reveal(gather_contract);
    reveal(gather_binding);
    lemma_item_target(n_logits());
    reveal(joint_contract);
    reveal(joint_binding);
    let (k, j) = (gather_contract(codec), joint_contract(gather_joint(codec)));
    assert(k.inputs =~= j.inputs);
    assert(k.body[0].args =~= j.body[0].args);
    assert(k.body =~= j.body);
    assert(k.outputs =~= j.outputs);
    assert(gather_binding().outputs =~= joint_binding(gather_names(), 2).outputs);
}

/// The gather's arguments: `b` items, shares of `s` elements, `cap` rows a block, the ranks'
/// buffers on different devices.
pub open spec fn gather_ok(args: Args, b: nat, s: nat, cap: nat) -> bool {
    &&& rm_ok(args, 0, b, s, cap)
    &&& rm_ok(args, 1, b, s, cap)
    &&& tile_ok(args, t_share(0), b, s)
    &&& tile_ok(args, t_share(1), b, s)
    &&& args.base[b_gather(0)].device != args.base[b_gather(1)].device
}

proof fn lemma_gather_node(w: EvaluationContext, codec: CodecId)
    requires
        is_split_head(w.operator_graph),
    ensures
        joint_node(w.operator_graph, gather_joint(codec), gather_names()),
{
    lemma_gather_fields(codec);
    lemma_logits_node(w.operator_graph);
    lemma_item_target(n_logits());
    lemma_item_target(n_hpart(0));
    lemma_item_target(n_hpart(1));
    lemma_tile_no_index_words(t_share(0), codec);
    lemma_tile_no_index_words(t_share(1), codec);
    lemma_rank_major_view(0, codec);
    lemma_rank_major_view(1, codec);
}

/// Item `i` is step `names[(-2, i)]`.
proof fn lemma_gather_step_of(m: Mem, args: Args, names: Names, codec: CodecId, i: int)
    requires
        names.contains_key(ItemKey { group: -2, index: i }),
    ensures
        item_step(m, args, names, joint_binding(gather_names(), 2), i) == Some(
            names[ItemKey { group: -2, index: i }],
        ),
{
    lemma_gather_fields(codec);
    lemma_joint_bound(gather_names(), 2);
    lemma_item_key(m, args, seq![i], n_logits());
}

/// Rank `q` stores item `i`'s logits whole.
proof fn lemma_gather_stored(
    m: Mem,
    args: Args,
    q: nat,
    codec: CodecId,
    b: nat,
    s: nat,
    cap: nat,
    i: int,
)
    requires
        rm_ok(args, q, b, s, cap),
        0 <= i < b,
    ensures
        joint_stored(args, m, rm_view(q, codec), i, 2 * s),
{
    lemma_rank_major_row(m, args, q, codec, b, s, cap, i);
}

/// The logits are declared `2 * s` elements long.
proof fn lemma_gather_len(args: Args, q: nat, b: nat, s: nat, cap: nat, i: int)
    requires
        rm_ok(args, q, b, s, cap),
    ensures
        eval_linear(args, seq![i], param(p_v())) == Some(2 * s as int),
        eval_linear(args, Seq::empty(), param(p_b())) == Some(b as int),
{
    lemma_lin_var(args, seq![i], Var::Param(p_v()), 2 * s as int);
    lemma_lin_var(args, Seq::empty(), Var::Param(p_b()), b as int);
}

/// Item `i`'s logits are a value of the graph.
proof fn lemma_logits_instantiated(w: EvaluationContext, names: Names, z: HeadSizes, i: int)
    requires
        is_split_head(w.operator_graph),
        head_item(w, names, z, i),
    ensures
        instantiated(w.operator_graph, w.step_graph, step_id(names, i, n_logits())),
        (w.operator_graph.lens)(step_id(names, i, n_logits())) == z.v,
        names.contains_key(ItemKey { group: -2, index: i }),
{
    lemma_logits_node(w.operator_graph);
}

proof fn lemma_gather_item(
    w: EvaluationContext,
    codec: CodecId,
    args: Args,
    names: Names,
    m: Mem,
    z: HeadSizes,
    b: nat,
    s: nat,
    cap: nat,
    i: int,
)
    requires
        is_split_head(w.operator_graph),
        gather_ok(args, b, s, cap),
        z.v == 2 * s,
        0 <= i < b,
        head_item(w, names, z, i),
    ensures
        joint_item(w, gather_joint(codec), gather_names(), args, names, m, i),
{
    hide(eval_linear);
    reveal(joint_item);
    lemma_gather_fields(codec);
    lemma_item_target(n_logits());
    lemma_logits_instantiated(w, names, z, i);
    lemma_gather_step_of(m, args, names, codec, i);
    lemma_gather_len(args, 0, b, s, cap, i);
    lemma_gather_stored(m, args, 0, codec, b, s, cap, i);
    lemma_gather_stored(m, args, 1, codec, b, s, cap, i);
}

/// A port that names node `n` of the item's step.
proof fn lemma_gather_member(m: Mem, args: Args, names: Names, n: GraphNodeId, i: int)
    requires
        names.contains_key(ItemKey { group: -2, index: i }),
    ensures
        member_id(m, args, names, item_target(n), i, 0) == Some(step_id(names, i, n)),
{
    lemma_item_key(m, args, seq![i, 0], n);
    lemma_item_target(n);
}

/// Port `p` of the gather's node reads rank `p`'s share in the item's own step.
proof fn lemma_gather_window(w: EvaluationContext, s0: StepId, p: int, codec: CodecId)
    requires
        is_split_head(w.operator_graph),
        0 <= p < 2,
    ensures
        window_steps(
            w.step_graph,
            s0,
            w.operator_graph.nodes[gather_names().out.node].inputs[p].window,
        ) == seq![s0],
{
    let n = n_hpart(p as nat);
    lemma_gather_fields(codec);
    lemma_logits_node(w.operator_graph);
    lemma_item_target(n_logits());
    lemma_now_window(w.step_graph, s0, n);
    assert(w.operator_graph.nodes[n_logits()].inputs[p] == cur(n));
}

/// Port `p`'s names: the item's step, its current-step window, and rank `p`'s share there.
proof fn lemma_gather_port_names(
    w: EvaluationContext,
    codec: CodecId,
    args: Args,
    names: Names,
    m: Mem,
    z: HeadSizes,
    p: int,
    i: int,
)
    requires
        is_split_head(w.operator_graph),
        0 <= p < 2,
        head_item(w, names, z, i),
    ensures
        item_step(m, args, names, joint_binding(gather_names(), gather_joint(codec).outs.len()), i)
            == Some(names[ItemKey { group: -2, index: i }]),
        window_steps(
            w.step_graph,
            names[ItemKey { group: -2, index: i }],
            w.operator_graph.nodes[gather_names().out.node].inputs[p].window,
        ) == seq![names[ItemKey { group: -2, index: i }]],
        member_id(m, args, names, gather_names().ins[p], i, 0) == Some(
            ValueId {
                step: names[ItemKey { group: -2, index: i }],
                node: gather_names().ins[p].node,
            },
        ),
{
    hide(member_id);
    let n = n_hpart(p as nat);
    lemma_gather_fields(codec);
    lemma_item_target(n);
    lemma_gather_step_of(m, args, names, codec, i);
    lemma_gather_member(m, args, names, n, i);
    lemma_gather_window(w, names[ItemKey { group: -2, index: i }], p, codec);
}

/// Port `p`'s view holds the share whole.
proof fn lemma_gather_port_row(m: Mem, args: Args, codec: CodecId, b: nat, s: nat, p: int, i: int)
    requires
        tile_ok(args, t_share(p as nat), b, s),
        0 <= p < 2,
        0 <= i < b,
    ensures
        member_len(args, gather_joint(codec).ins[p], i, 0) == s,
        member_len_defined(args, gather_joint(codec).ins[p], i, 0),
        row_covered(m, args, gather_joint(codec).ins[p], i),
{
    lemma_gather_fields(codec);
    lemma_tile_row(m, args, t_share(p as nat), codec, b, s, i);
}

/// Port `p` reads rank `p`'s share of the item, whole.
proof fn lemma_gather_port(
    w: EvaluationContext,
    codec: CodecId,
    args: Args,
    names: Names,
    m: Mem,
    z: HeadSizes,
    b: nat,
    s: nat,
    cap: nat,
    p: int,
    i: int,
)
    requires
        is_split_head(w.operator_graph),
        gather_ok(args, b, s, cap),
        z.sh == s,
        0 <= p < 2,
        0 <= i < b,
        head_item(w, names, z, i),
    ensures
        joint_port(w, gather_joint(codec), gather_names(), args, names, m, p, i),
{
    let s0 = names[ItemKey { group: -2, index: i }];
    lemma_gather_fields(codec);
    lemma_item_target(n_hpart(p as nat));
    assert(tile_ok(args, t_share(p as nat), b, s)) by {
        if p == 0 {
        } else {
        }
    }
    lemma_gather_port_names(w, codec, args, names, m, z, p, i);
    lemma_gather_port_row(m, args, codec, b, s, p, i);
    assert((w.operator_graph.lens)(ValueId { step: s0, node: gather_names().ins[p].node }) == s);
    lemma_joint_port_intro(w, gather_joint(codec), gather_names(), args, names, m, p, i, s0, s0);
}

/// Rank `q`'s copy is its own bytes, all defined, in the batch's items only.
pub proof fn lemma_rank_major_owned(
    m: Mem,
    args: Args,
    q: nat,
    codec: CodecId,
    b: nat,
    s: nat,
    cap: nat,
)
    requires
        rm_ok(args, q, b, s, cap),
    ensures
        joint_owned(args, m, rm_view(q, codec), b),
{
    assert forall|pt: Point| #[trigger] point_ok(m, args, rm_view(q, codec), pt) implies pt.len()
        >= 2 && 0 <= pt[0] < b && pt[1] == 0 by {
        lemma_rank_major_point(m, args, q, codec, b, s, cap, pt);
    }
    lemma_rank_major_injective(m, args, q, codec, b, s, cap);
    lemma_rank_major_defined(m, args, q, codec, b, s, cap);
}

// verus-lint: allow(spinoff-prover-cap): rlimit 1198k -> 202k with the spinoff; without its hides it costs 1077k
#[verifier::spinoff_prover]
proof fn lemma_gather_owned(m: Mem, args: Args, codec: CodecId, b: nat, s: nat, cap: nat)
    requires
        gather_ok(args, b, s, cap),
    ensures
        joint_out(gather_joint(codec), args, m, b),
{
    hide(view_injective);
    hide(view_defined);
    hide(views_separate);
    hide(points_within);
    hide(rm_ok);
    hide(tile_ok);
    lemma_gather_fields(codec);
    lemma_gather_len(args, 0, b, s, cap, 0);
    lemma_aff_without_words(m, args, Seq::empty(), param(p_b()));
    lemma_rank_major_owned(m, args, 0, codec, b, s, cap);
    lemma_rank_major_owned(m, args, 1, codec, b, s, cap);
    lemma_rank_major_separate(m, args, codec, b, s, cap);
}

/// Everything the gather's binding needs.
pub proof fn lemma_gather_ok(
    w: EvaluationContext,
    codec: CodecId,
    args: Args,
    names: Names,
    m: Mem,
    z: HeadSizes,
    b: nat,
    s: nat,
    cap: nat,
)
    requires
        is_split_head(w.operator_graph),
        gather_ok(args, b, s, cap),
        z.sh == s,
        z.v == 2 * s,
        head_ok(w, names, z, b),
    ensures
        joint_ok(w, gather_joint(codec), gather_names(), args, names, m, b),
{
    let (l, ln) = (gather_joint(codec), gather_names());
    lemma_gather_fields(codec);
    lemma_gather_node(w, codec);
    lemma_gather_owned(m, args, codec, b, s, cap);
    assert forall|i: int| 0 <= i < b implies #[trigger] joint_item(w, l, ln, args, names, m, i) by {
        assert(head_item(w, names, z, i));
        lemma_gather_item(w, codec, args, names, m, z, b, s, cap, i);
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
        assert(head_item(w, names, z, i));
        lemma_gather_port(w, codec, args, names, m, z, b, s, cap, p, i);
    }
    assert forall|i1: int, i2: int|
        0 <= i1 < b && 0 <= i2 < b && i1 != i2 implies #[trigger] item_step(
        m,
        args,
        names,
        joint_binding(ln, 2),
        i1,
    ) != #[trigger] item_step(m, args, names, joint_binding(ln, 2), i2) by {
        assert(head_item(w, names, z, i1) && head_item(w, names, z, i2));
        lemma_gather_step_of(m, args, names, codec, i1);
        lemma_gather_step_of(m, args, names, codec, i2);
    }
    lemma_joint_intro(w, l, ln, args, names, m, b);
}

/// **The joint all-gather's binding is valid**, at any entry memory.
pub proof fn lemma_gather_binding_ok(
    w: EvaluationContext,
    codec: CodecId,
    args: Args,
    names: Names,
    m: Mem,
    z: HeadSizes,
    b: nat,
    s: nat,
    cap: nat,
)
    requires
        is_split_head(w.operator_graph),
        gather_ok(args, b, s, cap),
        z.sh == s,
        z.v == 2 * s,
        head_ok(w, names, z, b),
    ensures
        binding_ok(w, gather_contract(codec), gather_binding(), args, names, m),
{
    lemma_gather_ok(w, codec, args, names, m, z, b, s, cap);
    lemma_gather_fields(codec);
    lemma_gather_joint(codec);
    lemma_joint_binding(w, gather_joint(codec), gather_names(), args, names, m, b);
}

pub proof fn lemma_gather_no_index_words(args: Args, codec: CodecId)
    ensures
        joint_no_index_words(args, gather_joint(codec), gather_names()),
{
    lemma_gather_fields(codec);
    lemma_item_target(n_logits());
    lemma_item_target(n_hpart(0));
    lemma_item_target(n_hpart(1));
    lemma_tile_no_index_words(t_share(0), codec);
    lemma_tile_no_index_words(t_share(1), codec);
    lemma_view_reads_no_index_words(args, tile_view(t_share(0), codec), item_target(n_hpart(0)));
    lemma_view_reads_no_index_words(args, tile_view(t_share(1), codec), item_target(n_hpart(1)));
    lemma_rank_major_words(args, 0, codec, item_target(n_logits()));
    lemma_rank_major_words(args, 1, codec, item_target(n_logits()));
}

} // verus!
