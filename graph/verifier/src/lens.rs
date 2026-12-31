//! Value lengths (rule `ExactLens`) and padding (rule `PadSlices`).
//!
//! `check_exact_lens` makes one pass over the reference graph's nodes. For every node whose op is
//! not a leaf it asks the linked operators what length the op's exact result has at the node's
//! input lengths (`specs::out_len`) and refuses unless that is the length the reference graph gives
//! the node. What it proves, `exact_lens_data`, holds at every window member count and a value's
//! length in the data is the same at every step, so it gives the core's `exact_lens_ok` for every
//! step graph (`lemma_exact_lens_ok`).
//!
//! `check_pad_slices` refuses a graph with a padding stage by name. With no padding stage no step
//! is padding, so the core's `pad_slices_ok` holds with nothing to check (`lemma_pad_slices_ok`).
use coral_graph_ir::data::*;
use coral_graph_ir::ids::NodeIx;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::law::operator_semantics_of;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::members_have;
use coral_graph_ir::plugin::op::OpList;
use coral_graph_ir::plugin::specs::*;
use coral_graph_ir::refusal::*;
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::*;
use vstd::prelude::*;

verus! {

/// `check_exact_lens`: the library has no length rule for the node's op at its input lengths.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_NO_LEN_RULE: &'static str = "the op has no length rule at the node's input lengths";

/// `check_exact_lens`: the library's length rule gives another length than the reference graph's
/// (values: the rule's, then the reference graph's).
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_LEN_MISMATCH: &'static str =
    "the op's length rule gives another length than G1 gives the node";

/// `check_pad_slices`: the graph has a padding stage.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const FEATURE_PADDING: &'static str = "a padding stage";

/// The length the data gives the value of node `base`, the same at every step (core
/// `OperatorGraph::lens` of `den`).
// verus-lint: allow(no-new-open-spec): the data's length table as a function; the soundness lemma unfolds it against den
pub open spec fn len_at(g: GraphData, base: nat) -> nat {
    if base < g.lens@.len() {
        g.lens@[base as int] as nat
    } else {
        0
    }
}

/// The length of the value input `x` reads (every window member has it).
// verus-lint: allow(no-new-open-spec): one entry of node_in_lens; unfolded with it
pub open spec fn src_len(g: GraphData, x: InputData) -> u64 {
    if x.source.base.0 < g.lens@.len() {
        g.lens@[x.source.base.0 as int]
    } else {
        0
    }
}

/// The input lengths of node `n`: per input, the length of every member of its window.
// verus-lint: allow(no-new-open-spec): the lengths the check passes the library, stated so the loop can build them
pub open spec fn node_in_lens(g: GraphData, n: int) -> Seq<u64> {
    g.nodes@[n].inputs@.map_values(|x: InputData| src_len(g, x))
}

/// Op `op` is a leaf in the data (core `is_leaf` of `den`): its value comes from ingress, not from
/// the policy.
// verus-lint: allow(no-new-open-spec): core is_leaf on the data; the soundness lemma unfolds it against den
pub open spec fn leaf_data(g: GraphData, op: u64) -> bool {
    op < g.kinds@.len() && (g.kinds@[op as int] is ClientInput || g.kinds@[op as int] is Weight)
}

/// Node `n` has the reference graph's length under the policy: a leaf, or every exact result of its
/// op at its input lengths (any member count) has the length the reference graph gives it, and some
/// input of those lengths has a result (so the reference has a value).
// verus-lint: allow(no-new-open-spec): one node of exact_lens_data, the loop invariant's unit
pub open spec fn node_lens_ok(p: OperatorSemantics, g: GraphData, n: int) -> bool {
    ||| leaf_data(g, g.nodes@[n].op)
    ||| exact_len_is(p, OpId(g.nodes@[n].op as nat), node_in_lens(g, n), len_at(g, n as nat))
        && exact_defined(p, OpId(g.nodes@[n].op as nat), node_in_lens(g, n), len_at(g, n as nat))
}

/// **What `check_exact_lens` proves:** every node of the data has the reference graph's length
/// under the policy. It gives the core's `exact_lens_ok` for every step graph
/// (`lemma_exact_lens_ok`).
// verus-lint: allow(no-new-open-spec): the ensures of check_exact_lens, read by verify_plan and the bridge to the core
#[verifier::opaque]
pub open spec fn exact_lens_data(p: OperatorSemantics, g: GraphData) -> bool {
    forall|n: int| 0 <= n < g.nodes@.len() ==> #[trigger] node_lens_ok(p, g, n)
}

/// A length as a refusal value (saturates at `i64::MAX`; diagnostic only).
fn diag(x: u64) -> i64 {
    if x > i64::MAX as u64 {
        i64::MAX
    } else {
        x as i64
    }
}

/// The lengths of node `n`'s inputs (`node_in_lens`).
fn in_lens(g: &GraphData, n: usize) -> (r: Vec<u64>)
    requires
        n < g.nodes@.len(),
    ensures
        r@ == node_in_lens(*g, n as int),
{
    let inputs = &g.nodes[n].inputs;
    let mut lens: Vec<u64> = Vec::new();
    let mut i: usize = 0;
    while i < inputs.len()
        invariant
            *inputs == g.nodes@[n as int].inputs,
            i <= inputs@.len(),
            lens@.len() == i,
            forall|k: int| 0 <= k < i ==> lens@[k] == #[trigger] src_len(*g, inputs@[k]),
        decreases inputs@.len() - i,
    {
        let b = inputs[i].source.base.0;
        let l = if b < g.lens.len() as u64 {
            g.lens[b as usize]
        } else {
            0
        };
        lens.push(l);
        i += 1;
    }
    assert(lens@ =~= node_in_lens(*g, n as int));
    lens
}

/// **Rule `ExactLens`.** Every non-leaf node of the reference graph has, under the length rule of
/// its operator (spec `ops[op]`, in the list `O`) at its input lengths, the length the reference
/// graph gives it. Refuses at the node with `CAUSE_NO_LEN_RULE` (no values) or `CAUSE_LEN_MISMATCH`
/// (the rule's length, then the reference graph's). Adds one step per node and one per input to
/// `steps`.
#[allow(clippy::vec_init_then_push, reason = "Verus has no vec! literal; the refusal values are built by push")]
pub fn check_exact_lens<O: OpList>(g: &GraphData, ops: &[RegisteredSpec], steps: &mut u64) -> (r:
    Result<(), GraphRefusal>)
    ensures
        r is Ok ==> exact_lens_data(operator_semantics_of::<O>(ops@), *g),
{
    let ghost p = operator_semantics_of::<O>(ops@);
    let mut n: usize = 0;
    while n < g.nodes.len()
        invariant
            p == operator_semantics_of::<O>(ops@),
            n <= g.nodes@.len(),
            forall|k: int| 0 <= k < n ==> #[trigger] node_lens_ok(p, *g, k),
        decreases g.nodes@.len() - n,
    {
        let op = g.nodes[n].op;
        let leaf = op < g.kinds.len() as u64
            && matches!(g.kinds[op as usize], OpKindData::ClientInput | OpKindData::Weight);
        *steps = steps.saturating_add(1).saturating_add(g.nodes[n].inputs.len() as u64);
        if !leaf {
            let lens = in_lens(g, n);
            let own = if n < g.lens.len() {
                g.lens[n]
            } else {
                0
            };
            match out_len::<O>(ops, op, lens.as_slice()) {
                None => {
                    return Err(
                        GraphRefusal::Failed {
                            rule: GraphRule::ExactLens,
                            cause: CAUSE_NO_LEN_RULE,
                            node: Some(NodeIx(n as u64)),
                            values: Vec::new(),
                        },
                    );
                },
                Some(m) => {
                    if m != own {
                        let mut values: Vec<i64> = Vec::new();
                        values.push(diag(m));
                        values.push(diag(own));
                        return Err(
                            GraphRefusal::Failed {
                                rule: GraphRule::ExactLens,
                                cause: CAUSE_LEN_MISMATCH,
                                node: Some(NodeIx(n as u64)),
                                values,
                            },
                        );
                    }
                },
            }
            assert(node_lens_ok(p, *g, n as int));
        }
        n += 1;
    }
    proof {
        reveal(exact_lens_data);
    }
    Ok(())
}

/// **Rule `PadSlices`.** A graph with a padding stage is refused by name (`FEATURE_PADDING`): no
/// check here covers the slices of padded sources. Without one, no step is padding.
pub fn check_pad_slices(g: &GraphData) -> (r: Result<(), GraphRefusal>)
    ensures
        r is Ok ==> g.padding.pad is None,
{
    match g.padding.pad {
        Some(_) => Err(GraphRefusal::Unsupported(FEATURE_PADDING)),
        None => Ok(()),
    }
}

/// **Soundness of `ExactLens`:** the data form gives the core's `exact_lens_ok` for every step
/// graph. A reference-shaped input tuple has, per input, members of the length the data gives the
/// input's source, whatever the step, so it fits the lengths `check_exact_lens` passed the library.
pub proof fn lemma_exact_lens_ok(p: OperatorSemantics, g: GraphData, step_graph: StepGraph)
    requires
        exact_lens_data(p, g),
    ensures
        exact_lens_ok(p, g.den(), step_graph),
{
    let g1 = g.den();
    reveal(GraphData::den);
    reveal(exact_lens_data);
    reveal(exact_len_is);
    reveal(members_have);
    assert forall|v: ValueId, ins: Seq<Seq<Tensor>>|
        g1.nodes.contains_key(v.node) && instantiated(g1, step_graph, v) && !is_pad(
            g1,
            step_graph,
            v.step,
        ) && !is_leaf(g1, g1.nodes[v.node].op) && #[trigger] inputs_have_graph_lengths(
            g1,
            step_graph,
            v,
            ins,
        ) && #[trigger] (p.exact)(g1.nodes[v.node].op, ins) is Some implies (p.exact)(
        g1.nodes[v.node].op,
        ins,
    )->Some_0.len() == (g1.lens)(v) by {
        let n = v.node.base as int;
        let nd = g.nodes@[n];
        assert(g1.nodes[v.node] == nd.den());
        assert(!leaf_data(g, nd.op));
        assert(node_lens_ok(p, g, n));
        let ids = input_ids(g1, step_graph, v);
        let lens = node_in_lens(g, n);
        assert forall|i: int, j: int| 0 <= i < ins.len() && 0 <= j < ins[i].len() implies (
        #[trigger] ins[i][j]).len() == lens[i] as nat by {
            assert(ids[i][j].node == nd.inputs@[i].den().source);
        }
        assert(members_have(ins, lens));
    }
}

/// **Soundness of `PadSlices`:** with no padding stage, the core's `pad_slices_ok` holds for every
/// certificate and step step graph (no step is padding).
pub proof fn lemma_pad_slices_ok(
    p: OperatorSemantics,
    g: GraphData,
    cert: RewriteCert,
    step_graph: StepGraph,
)
    requires
        g.padding.pad is None,
    ensures
        pad_slices_ok(p, g.den(), cert, step_graph),
{
    reveal(GraphData::den);
    assert(g.den().padding.pad is None);
}

} // verus!
