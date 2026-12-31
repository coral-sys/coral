//! The concrete runs, what the host sets up: the load step's one integer entry fact holds at the
//! run's first memory (`execution::run::startup_ints_ok`), and the entry facts about leaf values
//! (tokens and weights) hold of the actual values where they arrive (`execution::run::ingress_ok`).
//!
//! The optimized graph is derived from the reference graph (`optimized_graph`).
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::*;
use coral_spec::execution::memory::*;
use coral_spec::execution::memory::View; // explicit: vstd's prelude also exports a `View` trait
use coral_spec::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::*;
use crate::deployment::*;
use crate::optimized_graph::*;
use crate::layout::*;
use crate::model::*;
use crate::run::*;
use crate::run_vals::*;
use crate::run_with::*;
use crate::terms::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- startup_ints_ok
/// Record 0 of a concrete run: the load plan's entry facts, its arguments, and its entry memory.
pub proof fn lemma_b1_run_first_record(clean: bool)
    ensures
        b1_run_with(clean).invocations.len() == 4,
        entry_of(b1_deployment(), b1_run_with(clean), 0) == b1_load_entry(),
        b1_run_with(clean).invocations[0].args == b1_args(0),
        invocation_entry(b1_run_with(clean).invocations[0]) == b1_mem_at(
            clean,
            b1_sidx(0, b1_ev_index(0, 0, 0)),
        ),
{
    lemma_b1_run_with(clean);
    lemma_b1_run_record_fields(clean, 0);
    lemma_b1_decode_plan();
    let r = b1_run_with(clean);
    assert(r.invocations[0] == b1_run_record(clean, 0));
    assert(r.invocations[0].units[0] == b1_run_unit_event(clean, 0, 0));
    lemma_b1_run_unit_event(clean, 0, 0);
}

/// **`execution::run::startup_ints_ok` for the concrete runs**: the load step's one integer entry
/// fact, that the prefix's page word is 0, holds at record 0's entry memory.
pub proof fn lemma_b1_rw_startup_ints_ok(clean: bool)
    ensures
        startup_ints_ok(b1_deployment(), b1_run_with(clean)),
{
    let d = b1_deployment();
    let r = b1_run_with(clean);
    lemma_b1_run_first_record(clean);
    let ent = entry_of(d, r, 0);
    let st = r.invocations[0];
    let n = b1_sidx(0, b1_ev_index(0, 0, 0));
    crate::prefix_word::lemma_prefix_holds(
        no_codecs(),
        clean,
        n >= 17,
        n >= 34,
        0,
        IMap::empty(),
        IMap::empty(),
    );
    assert(ent.len() == 7);
    assert forall|x: int| 0 <= x < ent.len() && !((#[trigger] ent[x]) is Stores) implies holds(
        no_codecs(),
        invocation_entry(st),
        st.args,
        IMap::empty(),
        ent[x],
        IMap::empty(),
    ) by {
        if x < 6 {
            assert(ent[x] == b1_weight_facts()[x]);
        } else {
            assert(ent[x] == b1_prefix_zero());
        }
    }
}

// ---------------------------------------------------------------- Reading one element
/// The point `(0, 0, e)` of a one-item, one-member view.
pub open spec fn b1_pt3(e: int) -> Point {
    seq![0int, 0int, e]
}

/// Element `e` of a dense view at the point `(0, 0, e)` decodes to what its two bytes hold.
pub proof fn lemma_b1_vec_scalar_at(m: Mem, s: nat, b: BufferId, len: nat, e: int, x: Scalar)
    requires
        b.0 < b1_nbuf(),
        0 <= e < len,
        b1_vec_elem_is(m, s, b, e, x),
    ensures
        point_ok(m, b1_args(s), b1_v_vec(b, len), b1_pt3(e)),
        view_scalar(b1_codecs(), m, b1_args(s), b1_v_vec(b, len), b1_pt3(e)) == Some(x),
{
    let (args, vw) = (b1_args(s), b1_v_vec(b, len));
    lemma_b1_args(s);
    let pt = b1_pt3(e);
    lemma_b1_vec_point(m, args, b, len, pt);
    lemma_b1_v_vec(b, len);
    lemma_b1_cell_at(m, args, b, pt);
    let a = addr_plus(b1_base(b, s), 2 * e);
    lemma_b1_read_two_bytes(m, a, x);
    assert(vw.cells[0] == b1_cell(b));
    assert(cell_value(m, args, pt, vw.cells[0]) == Some(
        seq![m.bytes[a], m.bytes[addr_plus(a, 1)]],
    ));
    assert(eval_linear(args, pt, b1_konst(0)) == Some(0int));
    lemma_b1_decode_one(m, args, pt, vw, a, x);
}

/// The current-step target at `(0, 0, e)` names step `s`'s value of `node`, element `e`.
pub proof fn lemma_b1_t_cur_at(m: Mem, s: nat, node: GraphNodeId, e: int)
    requires
        1 <= s <= 3,
    ensures
        target_id(m, b1_args(s), b1_names(s), b1_t_cur(node), b1_pt3(e)) == Some(
            (ValueId { step: StepId(s), node }, e),
        ),
{
    let args = b1_args(s);
    let pt = b1_pt3(e);
    lemma_b1_args(s);
    lemma_b1_names(s);
    lemma_b1_t_cur(node);
    lemma_b1_lin_pos(args, pt, 0);
    lemma_b1_lin_dim(args, pt, 0, 1, 2);
    assert(b1_pos_lin() == lin(0, seq![(1int, Var::Param(b1_p_pos()))]));
    assert(eval_linear(args, pt, b1_konst(0)) == Some(0int));
    assert(eval_affine(m, args, pt, aff(b1_konst(0), Seq::empty())) == Some(0int));
    assert(eval_affine(m, args, pt, aff(b1_pos_lin(), Seq::empty())) == Some(b1_pos(s)));
    let el = elem_affine();
    assert(el == aff(lin(0, seq![(1int, Var::Dim(DimId(2)))]), Seq::empty()));
    assert(lin(0, seq![(1int, Var::Dim(DimId(2)))]) == lin(0, seq![(1int, dim(2))]));
    assert(eval_affine(m, args, pt, el) == Some(e));
}

// --------------------------- What the run facts read of the optimized graph (from b1_expand_facts)
/// The nodes of the reference graph that the run's entry facts name: the token, the four weights,
/// the table and the KV node.
pub open spec fn b1_entry_node(b: nat) -> bool {
    b == 0 || b == 1 || b == 3 || b == 4 || b == 5 || b == 10 || b == 12
}

/// What the run facts read of the optimized graph: (a) every leaf node of the optimized graph (a
/// client input or a weight) is a sub-0 node; (b) the entry facts' target nodes are nodes of the
/// optimized graph with the reference graph's op. A consequence of `b1_expand_facts()`
/// (`lemma_b1_optimized_graph_entry_facts`), not a premise of its own.
#[verifier::opaque]
pub open spec fn b1_optimized_graph_entry_facts() -> bool {
    let g = optimized_graph(b1_deployment());
    &&& forall|m: GraphNodeId| #[trigger]
        g.nodes.contains_key(m) && g.kinds.contains_key(g.nodes[m].op) && (
        g.kinds[g.nodes[m].op] is ClientInput || g.kinds[g.nodes[m].op] is Weight) ==> m.sub == 0
    &&& forall|b: nat|
        b1_entry_node(b) ==> #[trigger] g.nodes.contains_key(b1_nid(b)) && g.nodes[b1_nid(b)].op
            == b1_node_of(b).op
}

pub proof fn lemma_b1_optimized_graph_leaf(m: GraphNodeId)
    requires
        b1_optimized_graph_entry_facts(),
        optimized_graph(b1_deployment()).nodes.contains_key(m),
        optimized_graph(b1_deployment()).kinds.contains_key(
            optimized_graph(b1_deployment()).nodes[m].op,
        ),
        optimized_graph(b1_deployment()).kinds[optimized_graph(
            b1_deployment(),
        ).nodes[m].op] is ClientInput || optimized_graph(b1_deployment()).kinds[optimized_graph(
            b1_deployment(),
        ).nodes[m].op] is Weight,
    ensures
        m.sub == 0,
{
    reveal(b1_optimized_graph_entry_facts);
}

/// An entry node of the optimized graph: present, the reference graph's op, and that op's kind.
pub proof fn lemma_b1_optimized_graph_node(b: nat)
    requires
        b1_optimized_graph_entry_facts(),
        b1_entry_node(b),
    ensures
        optimized_graph(b1_deployment()).nodes.contains_key(b1_nid(b)),
        optimized_graph(b1_deployment()).nodes[b1_nid(b)].op == b1_node_of(b).op,
        optimized_graph(b1_deployment()).kinds.contains_key(b1_node_of(b).op),
        optimized_graph(b1_deployment()).kinds[b1_node_of(b).op] == b1_kind_of_op(b1_node_of(b).op),
{
    reveal(b1_node_of);
    reveal(b1_optimized_graph_entry_facts);
    lemma_b1_deployment();
    lemma_b1_reference_graph_kind(b1_node_of(b).op);
}

/// What the run reads of the optimized graph, from `b1_expand_facts`.
pub proof fn lemma_b1_optimized_graph_entry_facts()
    requires
        b1_expand_facts(),
    ensures
        b1_optimized_graph_entry_facts(),
{
    reveal(b1_kind_of_op);
    reveal(b1_expand_facts);
    reveal(b1_node_of);
    reveal(b1_optimized_graph_entry_facts);
    reveal(b1_optimized_graph_node);
    lemma_b1_deployment();
    lemma_b1_optimized_graph_shape_from_expand();
    let (g1, c) = (b1_reference_graph(), b1_cert());
    let g = optimized_graph(b1_deployment());
    assert(g == derive(g1, c));
    assert forall|m: GraphNodeId| #[trigger]
        g.nodes.contains_key(m) && g.kinds.contains_key(g.nodes[m].op) && (
        g.kinds[g.nodes[m].op] is ClientInput || g.kinds[g.nodes[m].op] is Weight) implies m.sub
        == 0 by {
        let bm = base_id(m);
        lemma_b1_reference_graph_node(bm);
        assert(g1.nodes.contains_key(bm) && expand(g1, c, bm).contains_key(m));
        assert(bm == b1_nid(m.base));
        assert(expand(g1, c, b1_nid(m.base)) == b1_expansion(m.base));
        assert(b1_optimized_graph_id(m));
        lemma_b1_optimized_graph_at(g, m);
        if m.sub != 0 {
            let o = g.nodes[m].op;
            if m.base == 11 {
                assert(o == b1_op_mlp_part((m.sub - 1) as nat));
            } else {
                assert(m.base == 2);
                assert(o == b1_node_of(2).op);
            }
            lemma_b1_optimized_graph_kind(g, o);
        }
    }
    assert forall|b: nat| b1_entry_node(b) implies #[trigger] g.nodes.contains_key(b1_nid(b))
        && g.nodes[b1_nid(b)].op == b1_node_of(b).op by {
        assert(b1_optimized_graph_id(b1_nid(b)));
        lemma_b1_optimized_graph_at(g, b1_nid(b));
    }
}

/// The optimized graph has no padding stage, so no step of a run is a padding step.
pub proof fn lemma_b1_optimized_graph_no_pad()
    ensures
        optimized_graph(b1_deployment()).padding.pad is None,
        forall|step_graph: StepGraph, st: StepId|
            !#[trigger] is_pad(optimized_graph(b1_deployment()), step_graph, st),
{
    lemma_b1_deployment();
    reveal(b1_reference_graph);
}

// ---------------------------------------------------------------- Leaf values
/// The optimized graph's stages instantiate a sub-0 node exactly where the reference graph's do
/// (once the node is in the optimized graph).
pub proof fn lemma_b1_optimized_graph_inst(s: nat, b: nat)
    requires
        b1_optimized_graph_entry_facts(),
        b1_entry_node(b),
        s < 4,
    ensures
        instantiated(
            optimized_graph(b1_deployment()),
            b1_step_graph(),
            ValueId { step: StepId(s), node: b1_nid(b) },
        ) == b1_reference_graph().stages[b1_step_graph().steps[s as int].stage].contains(b1_nid(b)),
{
    lemma_b1_optimized_graph_node(b);
    lemma_b1_deployment();
    let st = b1_step_graph().steps[s as int].stage;
    lemma_b1_reference_graph_stage(st, b1_nid(b));
    assert(base_id(b1_nid(b)) == b1_nid(b));
}

/// Step `s`'s token is a leaf value of a concrete run.
pub proof fn lemma_b1_rw_leaf_tok(clean: bool, s: nat)
    requires
        b1_optimized_graph_entry_facts(),
        1 <= s <= 3,
    ensures
        leaf_env(b1_deployment(), b1_run_with(clean)).contains_key(
            ValueId { step: StepId(s), node: b1_n_tok() },
        ),
        leaf_env(b1_deployment(), b1_run_with(clean))[(ValueId {
            step: StepId(s),
            node: b1_n_tok(),
        })] == Outcome::Ok(b1_tok_real(clean, s)),
{
    reveal(b1_kind_of_op);
    reveal(b1_node_of);
    lemma_b1_optimized_graph_no_pad();
    lemma_b1_run_with(clean);
    lemma_b1_optimized_graph_node(0);
    lemma_b1_optimized_graph_inst(s, 0);
    let st = b1_step_graph().steps[s as int].stage;
    lemma_b1_reference_graph_stage(st, b1_nid(0));
    assert(b1_node_of(0).op == b1_op_in());
}

/// Weight `b` (at the load step) is a leaf value of a concrete run.
pub proof fn lemma_b1_rw_leaf_w(clean: bool, b: nat)
    requires
        b1_optimized_graph_entry_facts(),
        b1_is_weight(b),
    ensures
        leaf_env(b1_deployment(), b1_run_with(clean)).contains_key(
            ValueId { step: StepId(0), node: b1_nid(b) },
        ),
        leaf_env(b1_deployment(), b1_run_with(clean))[(ValueId {
            step: StepId(0),
            node: b1_nid(b),
        })] == Outcome::Ok(b1_weights()[b1_nid(b)]),
{
    reveal(b1_kind_of_op);
    reveal(b1_node_of);
    lemma_b1_optimized_graph_no_pad();
    lemma_b1_run_with(clean);
    lemma_b1_optimized_graph_node(b);
    lemma_b1_optimized_graph_inst(0, b);
    lemma_b1_reference_graph_stage(b1_stage_load(), b1_nid(b));
    assert(b1_node_of(b).op == b1_op_weight());
}

/// `ingress_ok`'s first clause: every leaf value has its length in the optimized graph.
pub proof fn lemma_b1_rw_leaf_lens(clean: bool)
    requires
        b1_optimized_graph_entry_facts(),
    ensures
        forall|id: ValueId| #[trigger]
            leaf_env(b1_deployment(), b1_run_with(clean)).contains_key(id) ==> ok_value(
                leaf_env(b1_deployment(), b1_run_with(clean))[id],
            ).len() == (optimized_graph(b1_deployment()).lens)(id),
{
    lemma_b1_optimized_graph_no_pad();
    lemma_b1_run_with(clean);
    lemma_b1_leaf_lens();
    lemma_b1_deployment();
    lemma_b1_reference_graph_lens();
    let d = b1_deployment();
    let r = b1_run_with(clean);
    assert forall|id: ValueId| #[trigger] leaf_env(d, r).contains_key(id) implies ok_value(
        leaf_env(d, r)[id],
    ).len() == (optimized_graph(d).lens)(id) by {
        lemma_b1_optimized_graph_leaf(id.node);
    }
}

// ---------------------------------------------------------------- Holding a dense Stores fact
/// The load-key target at `(0, 0, e)` names the load step's value of `node`, element `e`.
pub proof fn lemma_b1_t_load_at(m: Mem, s: nat, node: GraphNodeId, e: int)
    ensures
        target_id(m, b1_args(s), b1_names(s), b1_t_load(node), b1_pt3(e)) == Some(
            (ValueId { step: StepId(0), node }, e),
        ),
{
    let args = b1_args(s);
    let pt = b1_pt3(e);
    lemma_b1_names(s);
    lemma_b1_t_load(node);
    lemma_b1_lin_dim(args, pt, 0, 1, 2);
    assert(eval_linear(args, pt, b1_konst(-1)) == Some(-1int));
    assert(eval_linear(args, pt, b1_konst(0)) == Some(0int));
    let el = elem_affine();
    assert(el == aff(lin(0, seq![(1int, Var::Dim(DimId(2)))]), Seq::empty()));
    assert(lin(0, seq![(1int, Var::Dim(DimId(2)))]) == lin(0, seq![(1int, dim(2))]));
    assert(eval_affine(m, args, pt, el) == Some(e));
    assert(b1_load_key() == ItemKey { group: -1, index: 0 });
}

/// A dense `Stores` fact holds when its target names `id`, element `e`, at every point `(0, 0, e)`,
/// and the bytes decode to `env[id]`'s elements.
pub proof fn lemma_b1_holds_vec(
    m: Mem,
    s: nat,
    b: BufferId,
    len: nat,
    t: TargetName,
    env: Env,
    id: ValueId,
    vals: Tensor,
)
    requires
        b.0 < b1_nbuf(),
        vals.len() == len,
        forall|e: int|
            0 <= e < len ==> #[trigger] b1_vec_elem_is(m, s, b, e, Scalar::Finite(vals[e])),
        forall|e: int|
            0 <= e < len ==> #[trigger] target_id(m, b1_args(s), b1_names(s), t, b1_pt3(e)) == Some(
                (id, e),
            ),
        env.contains_key(id),
        env[id] == Outcome::Ok(vals),
    ensures
        holds(
            b1_codecs(),
            m,
            b1_args(s),
            b1_names(s),
            MemAssert::Stores { view: b1_v_vec(b, len), target: t },
            env,
        ),
{
    let args = b1_args(s);
    let v = b1_v_vec(b, len);
    lemma_b1_v_vec_units(b, len);
    assert forall|pt: Point| #[trigger] in_box(args, pt, v.rank, v.bounds) implies guards_defined(
        m,
        args,
        pt,
        v.guards,
    ) && (guards_hold(m, args, pt, v.guards) ==> stores_at(
        b1_codecs(),
        m,
        args,
        b1_names(s),
        v,
        t,
        env,
        pt,
    )) by {
        lemma_b1_vec_point(m, args, b, len, pt);
        let e = pt[2];
        lemma_b1_pt3_eq(pt, b1_pt3(e));
        assert(b1_vec_elem_is(m, s, b, e, Scalar::Finite(vals[e])));
        lemma_b1_vec_scalar_at(m, s, b, len, e, Scalar::Finite(vals[e]));
        assert(target_id(m, args, b1_names(s), t, b1_pt3(e)) == Some((id, e)));
    }
}

// ---------------------------------------------------------------- The leaf facts that arrive
/// The token patterns decode to the tokens.
pub proof fn lemma_b1_tok_dec(clean: bool, s: nat, e: int)
    requires
        1 <= s <= 3,
        0 <= e < 2,
    ensures
        b1_tok_real(clean, s).len() == 2,
        b1_dec(b1_tok_bits(clean, s, e as nat)) == Scalar::Finite(b1_tok_real(clean, s)[e]),
{
    reveal(b1_tok_bits);
    if s == 2 && !clean {
        if e == 0 {
            lemma_b1_dec_2p67();
        } else {
            lemma_b1_dec_one();
        }
    } else if s == 3 {
        if e == 0 {
            lemma_b1_dec_half();
        } else {
            lemma_b1_dec_one();
        }
    } else {
        if e == 0 {
            lemma_b1_dec_one();
        } else {
            lemma_b1_dec_half();
        }
    }
}

/// The buffer kind that holds weight `bw`.
#[verifier::opaque]
pub open spec fn b1_w_kind(bw: nat) -> nat {
    if bw == 1 {
        kind_w_norm()
    } else if bw == 3 {
        kind_w_attn()
    } else if bw == 10 {
        kind_w_mlp()
    } else {
        kind_w_head()
    }
}

/// The weight patterns decode to the pinned weights (any run, flags or rank).
pub proof fn lemma_b1_w_dec(clean: bool, done: bool, bw: nat, r: nat, e: int)
    requires
        b1_is_weight(bw),
        0 <= e < b1_width_of(bw),
    ensures
        b1_weights()[b1_nid(bw)].len() == b1_width_of(bw),
        b1_dec(b1_val(clean, done, b1_w_kind(bw), r, SlotNo(0), e as nat)) == Scalar::Finite(
            b1_weights()[b1_nid(bw)][e],
        ),
{
    reveal(b1_val);
    reveal(b1_w_kind);
    reveal(b1_width_of);
    if bw == 1 || e == 0 || e == 3 {
        lemma_b1_dec_one();
    } else {
        lemma_b1_dec_zero();
    }
}

/// Step `s`'s token on rank `r` holds at the record's entry.
// verus-lint: allow(spinoff-prover-cap): rlimit 1991109 -> 428707 with the spinoff; the rest of its module raises its cost, and opaque definitions and hides did not lower it
#[verifier::spinoff_prover]
pub proof fn lemma_b1_rw_tok_holds(clean: bool, s: nat, r: nat)
    requires
        b1_optimized_graph_entry_facts(),
        1 <= s <= 3,
        r < 2,
    ensures
        holds(
            b1_codecs(),
            invocation_entry(b1_run_record(clean, s)),
            b1_args(s),
            b1_names(s),
            MemAssert::Stores { view: b1_v_tok(r, 2), target: b1_t_cur(b1_n_tok()) },
            leaf_env(b1_deployment(), b1_run_with(clean)),
        ),
{
    reveal(b1_val);
    lemma_b1_rw_rec(clean, s);
    let n = b1_sidx(s, 0);
    let m = b1_mem_at(clean, n);
    let b = b1_b_tok(r);
    assert(b1_kind(b) == kind_tok() && b1_rank(b) == r && b1_slot(b, s) == s);
    let vals = b1_tok_real(clean, s);
    let id = ValueId { step: StepId(s), node: b1_n_tok() };
    assert forall|e: int| 0 <= e < 2 implies #[trigger] b1_vec_elem_is(
        m,
        s,
        b,
        e,
        Scalar::Finite(vals[e]),
    ) by {
        lemma_b1_img_dense(clean, n >= 17, n >= 34, b, s, e);
        lemma_b1_tok_dec(clean, s, e);
    }
    assert forall|e: int| 0 <= e < 2 implies #[trigger] target_id(
        m,
        b1_args(s),
        b1_names(s),
        b1_t_cur(b1_n_tok()),
        b1_pt3(e),
    ) == Some((id, e)) by {
        lemma_b1_t_cur_at(m, s, b1_n_tok(), e);
    }
    lemma_b1_tok_dec(clean, s, 0);
    lemma_b1_rw_leaf_tok(clean, s);
    lemma_b1_holds_vec(
        m,
        s,
        b,
        2,
        b1_t_cur(b1_n_tok()),
        leaf_env(b1_deployment(), b1_run_with(clean)),
        id,
        vals,
    );
}

/// Weight `w` (base `bw`, buffer kind `kind` on rank `r`) holds at the load record's entry.
pub proof fn lemma_b1_rw_w_holds(clean: bool, bw: nat, kind: nat, r: nat)
    requires
        b1_optimized_graph_entry_facts(),
        b1_is_weight(bw),
        r < 2,
        kind == b1_w_kind(bw),
    ensures
        holds(
            b1_codecs(),
            invocation_entry(b1_run_record(clean, 0)),
            b1_args(0),
            b1_names(0),
            MemAssert::Stores {
                view: b1_v_vec(b1_buf(kind, r), b1_width_of(bw)),
                target: b1_t_load(b1_nid(bw)),
            },
            leaf_env(b1_deployment(), b1_run_with(clean)),
        ),
{
    reveal(b1_sidx);
    reveal(b1_w_kind);
    reveal(b1_width_of);
    lemma_b1_rw_rec(clean, 0);
    let m = b1_mem_at(clean, 0);
    let b = b1_buf(kind, r);
    let len = b1_width_of(bw);
    assert(b1_kind(b) == kind && b1_rank(b) == r && b1_slot(b, 0) == 0);
    let vals = b1_weights()[b1_nid(bw)];
    let id = ValueId { step: StepId(0), node: b1_nid(bw) };
    assert forall|e: int| 0 <= e < len implies #[trigger] b1_vec_elem_is(
        m,
        0,
        b,
        e,
        Scalar::Finite(vals[e]),
    ) by {
        lemma_b1_img_dense(clean, false, false, b, 0, e);
        lemma_b1_w_dec(clean, b1_done(false, false, SlotNo(0)), bw, r, e);
    }
    assert forall|e: int| 0 <= e < len implies #[trigger] target_id(
        m,
        b1_args(0),
        b1_names(0),
        b1_t_load(b1_nid(bw)),
        b1_pt3(e),
    ) == Some((id, e)) by {
        lemma_b1_t_load_at(m, 0, b1_nid(bw), e);
    }
    lemma_b1_w_dec(clean, false, bw, r, 0);
    lemma_b1_rw_leaf_w(clean, bw);
    lemma_b1_holds_vec(
        m,
        0,
        b,
        len,
        b1_t_load(b1_nid(bw)),
        leaf_env(b1_deployment(), b1_run_with(clean)),
        id,
        vals,
    );
}

// ---------------------------------------------------------------- ingress_ok
/// The plans' entry facts by index.
pub proof fn lemma_b1_entries()
    ensures
        b1_load_entry().len() == 7,
        b1_load_entry()[6] == b1_prefix_zero(),
        b1_prefill_entry().len() == 4,
        b1_prefill_entry()[3] == b1_prefix_zero(),
        b1_decode_entry().len() == 11,
        b1_decode_entry()[10] == b1_prefix_zero(),
        forall|y: int| 0 <= y < 6 ==> #[trigger] b1_load_entry()[y] == b1_weight_facts()[y],
        forall|y: int| 0 <= y < 6 ==> #[trigger] b1_decode_entry()[2 + y] == b1_weight_facts()[y],
        b1_decode_entry()[0] == b1_stores(b1_v_tok(0, 2), b1_t_cur(b1_n_tok())),
        b1_decode_entry()[1] == b1_stores(b1_v_tok(1, 2), b1_t_cur(b1_n_tok())),
        b1_decode_entry()[8] == b1_table_fact(),
        b1_decode_entry()[9] == b1_stores(b1_v_kv_page(0, 2, PageNo(0)), b1_t_prefix(b1_n_kv())),
        b1_prefill_entry()[0] == b1_stores(b1_v_tok(0, 2), b1_t_cur(b1_n_tok())),
        b1_prefill_entry()[1] == b1_stores(b1_v_w_norm(0, 2), b1_t_load(b1_n_w_norm())),
        b1_prefill_entry()[2] == b1_stores(b1_v_w_attn(0, 4), b1_t_load(b1_n_w_attn())),
{
    let a = seq![
        b1_stores(b1_v_tok(0, 2), b1_t_cur(b1_n_tok())),
        b1_stores(b1_v_tok(1, 2), b1_t_cur(b1_n_tok())),
    ];
    let w = b1_weight_facts();
    let c = seq![
        b1_table_fact(),
        b1_stores(b1_v_kv_page(0, 2, PageNo(0)), b1_t_prefix(b1_n_kv())),
        b1_prefix_zero(),
    ];
    assert(b1_decode_entry() == a + w + c);
    assert((a + w).len() == 8);
    assert forall|y: int| 0 <= y < 6 implies #[trigger] b1_decode_entry()[2 + y]
        == b1_weight_facts()[y] by {
        assert((a + w + c)[2 + y] == (a + w)[2 + y]);
        assert((a + w)[2 + y] == w[y]);
    }
    assert((a + w + c)[8] == c[0] && (a + w + c)[9] == c[1] && (a + w + c)[10] == c[2]);
    assert((a + w + c)[0] == (a + w)[0] && (a + w)[0] == a[0]);
    assert((a + w + c)[1] == (a + w)[1] && (a + w)[1] == a[1]);
}

/// The graph node base of the weight in the plans' weight fact `y`.
#[verifier::opaque]
pub open spec fn b1_wf_base(y: int) -> nat {
    if y <= 1 {
        1
    } else if y == 2 {
        3
    } else if y <= 4 {
        10
    } else {
        12
    }
}

pub open spec fn b1_wf_rank(y: int) -> nat {
    if y == 1 || y == 4 {
        1
    } else {
        0
    }
}

pub proof fn lemma_b1_weight_fact(y: int)
    requires
        0 <= y < 6,
    ensures
        b1_weight_facts()[y] == b1_stores(
            b1_v_vec(b1_buf(b1_w_kind(b1_wf_base(y)), b1_wf_rank(y)), b1_width_of(b1_wf_base(y))),
            b1_t_load(b1_nid(b1_wf_base(y))),
        ),
        b1_is_weight(b1_wf_base(y)),
        b1_wf_rank(y) < 2,
{
    reveal(b1_w_kind);
    reveal(b1_wf_base);
    reveal(b1_width_of);
}

/// Record `k`'s entry facts are its plan's.
pub proof fn lemma_b1_rw_entry_of(clean: bool, k: int)
    requires
        0 <= k < 4,
    ensures
        b1_run_with(clean).invocations[k] == b1_run_record(clean, k as nat),
        entry_of(b1_deployment(), b1_run_with(clean), k) == (if k == 0 {
            b1_load_entry()
        } else if k == 1 {
            b1_prefill_entry()
        } else {
            b1_decode_entry()
        }),
{
    lemma_b1_rw_step(clean, k);
    lemma_b1_deployment();
    let d = b1_deployment();
    assert(d.plans[0] == b1_plan_load() && d.plans[1] == b1_plan_prefill() && d.plans[2]
        == b1_plan_decode());
}

/// Load record: weight fact `x` holds.
pub proof fn lemma_b1_rw_entry_load(clean: bool, x: int)
    requires
        b1_optimized_graph_entry_facts(),
        0 <= x < 6,
    ensures
        holds(
            b1_codecs(),
            invocation_entry(b1_run_record(clean, 0)),
            b1_args(0),
            b1_names(0),
            b1_load_entry()[x],
            leaf_env(b1_deployment(), b1_run_with(clean)),
        ),
{
    lemma_b1_entries();
    lemma_b1_weight_fact(x);
    lemma_b1_rw_w_holds(clean, b1_wf_base(x), b1_w_kind(b1_wf_base(x)), b1_wf_rank(x));
}

/// A weight fact outside the load record does not arrive.
pub proof fn lemma_b1_rw_weight_noarr(clean: bool, k: int, y: int)
    requires
        b1_optimized_graph_entry_facts(),
        1 <= k < 4,
        0 <= y < 6,
    ensures
        !arrives(b1_deployment(), b1_run_with(clean), k, b1_wfact(y)),
{
    reveal(b1_kind_of_op);
    reveal(b1_node_of);
    reveal(b1_wfact);
    let d = b1_deployment();
    let a = b1_weight_facts()[y];
    lemma_b1_weight_fact(y);
    lemma_b1_optimized_graph_node(b1_wf_base(y));
    lemma_b1_t_load(b1_nid(b1_wf_base(y)));
    assert(b1_node_of(b1_wf_base(y)).op == b1_op_weight());
    assert(a->Stores_target.node == b1_nid(b1_wf_base(y)));
    assert(!(optimized_graph(d).kinds[optimized_graph(
        d,
    ).nodes[a->Stores_target.node].op] is ClientInput));
}

/// The table and the prefix KV page store no leaf.
pub proof fn lemma_b1_rw_nonleaf()
    requires
        b1_optimized_graph_entry_facts(),
    ensures
        !is_ingress_assert(b1_deployment(), b1_table_fact()),
        !is_ingress_assert(
            b1_deployment(),
            b1_stores(b1_v_kv_page(0, 2, PageNo(0)), b1_t_prefix(b1_n_kv())),
        ),
{
    reveal(b1_kind_of_op);
    reveal(b1_node_of);
    lemma_b1_optimized_graph_node(5);
    lemma_b1_optimized_graph_node(4);
    lemma_b1_t_load(b1_n_table());
    lemma_b1_t_prefix(b1_n_kv());
}

/// Entry facts of the load record (the weights) hold.
pub proof fn lemma_b1_rw_entry_ok_load(clean: bool, k: int, x: int)
    requires
        b1_optimized_graph_entry_facts(),
        k == 0,
        0 <= x < 6,
    ensures
        holds(
            b1_codecs(),
            invocation_entry(b1_run_with(clean).invocations[k]),
            b1_run_with(clean).invocations[k].args,
            b1_run_with(clean).invocations[k].names,
            entry_of(b1_deployment(), b1_run_with(clean), k)[x],
            leaf_env(b1_deployment(), b1_run_with(clean)),
        ),
{
    lemma_b1_rw_entry_of(clean, k);
    lemma_b1_run_record_fields(clean, 0);
    lemma_b1_rw_entry_load(clean, x);
}

/// A token entry fact of a later record holds.
pub proof fn lemma_b1_rw_entry_ok_tok(clean: bool, k: int, x: int)
    requires
        b1_optimized_graph_entry_facts(),
        1 <= k < 4,
        x == 0 || (k >= 2 && x == 1),
    ensures
        holds(
            b1_codecs(),
            invocation_entry(b1_run_with(clean).invocations[k]),
            b1_run_with(clean).invocations[k].args,
            b1_run_with(clean).invocations[k].names,
            entry_of(b1_deployment(), b1_run_with(clean), k)[x],
            leaf_env(b1_deployment(), b1_run_with(clean)),
        ),
{
    lemma_b1_rw_entry_of(clean, k);
    lemma_b1_entries();
    lemma_b1_run_record_fields(clean, k as nat);
    let rr: nat = if x == 0 {
        0
    } else {
        1
    };
    lemma_b1_rw_tok_holds(clean, k as nat, rr);
}

/// Weight fact `y`. Opaque, so callers never see the six-fact literal.
#[verifier::opaque]
pub open spec fn b1_wfact(y: int) -> MemAssert {
    b1_weight_facts()[y]
}

/// Which weight fact entry `x` of later record `k` is.
pub open spec fn b1_wy(k: int, x: int) -> int {
    if k == 1 {
        if x == 1 {
            0
        } else {
            2
        }
    } else {
        x - 2
    }
}

/// Entry `x` of later record `k` is weight fact `b1_wy(k, x)`.
pub proof fn lemma_b1_rw_entry_w_eq(clean: bool, k: int, x: int)
    requires
        1 <= k < 4,
        if k == 1 {
            x == 1 || x == 2
        } else {
            2 <= x <= 7
        },
    ensures
        entry_of(b1_deployment(), b1_run_with(clean), k)[x] == b1_wfact(b1_wy(k, x)),
{
    reveal(b1_wfact);
    lemma_b1_rw_entry_of(clean, k);
    lemma_b1_entries();
    if k >= 2 {
        assert(b1_decode_entry()[2 + (x - 2)] == b1_weight_facts()[x - 2]);
    }
}

/// Weight entry facts of later records never arrive.
pub proof fn lemma_b1_rw_entry_ok_w(clean: bool, k: int, x: int)
    requires
        b1_optimized_graph_entry_facts(),
        1 <= k < 4,
        if k == 1 {
            x == 1 || x == 2
        } else {
            2 <= x <= 7
        },
    ensures
        !arrives(
            b1_deployment(),
            b1_run_with(clean),
            k,
            entry_of(b1_deployment(), b1_run_with(clean), k)[x],
        ),
{
    lemma_b1_rw_entry_w_eq(clean, k, x);
    lemma_b1_rw_weight_noarr(clean, k, b1_wy(k, x));
}

/// The table and KV entry facts of the decode records are not ingress facts.
pub proof fn lemma_b1_rw_entry_ok_nl(clean: bool, k: int, x: int)
    requires
        b1_optimized_graph_entry_facts(),
        2 <= k < 4,
        x == 8 || x == 9,
    ensures
        !is_ingress_assert(b1_deployment(), entry_of(b1_deployment(), b1_run_with(clean), k)[x]),
{
    lemma_b1_rw_entry_of(clean, k);
    lemma_b1_entries();
    lemma_b1_rw_nonleaf();
}

/// One entry fact of one record: if it stores a leaf and arrives there, it holds at the record's
/// entry.
pub proof fn lemma_b1_rw_entry_ok(clean: bool, k: int, x: int)
    requires
        b1_optimized_graph_entry_facts(),
        0 <= k < 4,
        0 <= x < entry_of(b1_deployment(), b1_run_with(clean), k).len(),
        is_ingress_assert(b1_deployment(), entry_of(b1_deployment(), b1_run_with(clean), k)[x]),
        arrives(
            b1_deployment(),
            b1_run_with(clean),
            k,
            entry_of(b1_deployment(), b1_run_with(clean), k)[x],
        ),
    ensures
        holds(
            b1_codecs(),
            invocation_entry(b1_run_with(clean).invocations[k]),
            b1_run_with(clean).invocations[k].args,
            b1_run_with(clean).invocations[k].names,
            entry_of(b1_deployment(), b1_run_with(clean), k)[x],
            leaf_env(b1_deployment(), b1_run_with(clean)),
        ),
{
    lemma_b1_rw_entry_of(clean, k);
    lemma_b1_entries();
    if (k == 0 && x == 6) || (k == 1 && x == 3) || (k >= 2 && x == 10) {
        crate::prefix_word::lemma_prefix_uses();
        assert(entry_of(b1_deployment(), b1_run_with(clean), k)[x] == b1_prefix_zero());
    } else if k == 0 {
        lemma_b1_rw_entry_ok_load(clean, k, x);
    } else if x == 0 || (k >= 2 && x == 1) {
        lemma_b1_rw_entry_ok_tok(clean, k, x);
    } else if k == 1 || x <= 7 {
        lemma_b1_rw_entry_ok_w(clean, k, x);
    } else {
        lemma_b1_rw_entry_ok_nl(clean, k, x);
    }
}

/// **`execution::run::ingress_ok` for the concrete runs**, no premise: the undivided form
/// (`ingress_whole`) and core's `lemma_ingress_parts`, which splits it into the client and engine
/// halves.
pub proof fn lemma_b1_rw_ingress_ok(clean: bool)
    ensures
        ingress_ok(b1_codecs(), b1_deployment(), b1_run_with(clean)),
{
    lemma_b1_expand_facts();
    lemma_b1_optimized_graph_entry_facts();
    let d = b1_deployment();
    let r = b1_run_with(clean);
    lemma_b1_rw_leaf_lens(clean);
    lemma_b1_run_with(clean);
    assert forall|k: int, x: int|
        0 <= k < r.invocations.len() && 0 <= x < entry_of(d, r, k).len() && is_ingress_assert(
            d,
            #[trigger] entry_of(d, r, k)[x],
        ) && arrives(d, r, k, entry_of(d, r, k)[x]) implies holds(
        b1_codecs(),
        invocation_entry(#[trigger] r.invocations[k]),
        r.invocations[k].args,
        r.invocations[k].names,
        entry_of(d, r, k)[x],
        leaf_env(d, r),
    ) by {
        lemma_b1_rw_entry_ok(clean, k, x);
    }
    assert(ingress_whole(b1_codecs(), d, r));
    lemma_ingress_parts(b1_codecs(), d, r);
}

} // verus!
