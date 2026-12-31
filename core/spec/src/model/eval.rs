//! Value environment, outcomes, the operator policy and the codec environment.
//!
//! `Env` maps each value to `Ok(tensor)` or `Fault`. The fault set a valuation is checked against
//! is a parameter of `node_ok` here. The run fixes it (`execution::run::run_taint`): its faults,
//! read from memory (`execution::run::run_faults`), and its misses, read with the values that the
//! run says its items computed (`execution::run::run_misses`). No proof of the claim chooses it.
//!
//! Why the types are as they are:
//! - `Tensor = Seq<real>`, flat. A real is always finite, so an `Ok` tensor holds finite scalars
//!   only. Shapes are static facts the operator relation and the port bounds agree on.
//! - The operator meaning (relation and exact function) and the codec meaning come from externally
//!   supplied environments (`OperatorSemantics`, `CodecEnv`). The core never matches on an op id or
//!   codec id.
use crate::model::graph::*;
#[cfg(verus_keep_ghost)]
use crate::execution::memory::same_shape;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use crate::optimization::preservation::inputs_have_graph_lengths;
pub use variants::{Outcome, Scalar};

verus! {

/// A tensor's elements in row-major order, as reals (its shape is the graph's value length).
pub type Tensor = Seq<real>;

/// A valuation: an outcome for each value it names.
pub type Env = IMap<ValueId, Outcome>;

/// The external codec environment: how the bytes of a view's cells decode into one logical element
/// at a lane (BF16, FP8 code and scale, a 4-bit lane of a packed byte; lane 0 for ordinary
/// formats). Trusted: physical number formats. `float`: the ids whose entry of the codec table is a
/// floating-point format; a format that always yields a number is never among them (`codecs_ok`).
pub struct CodecEnv {
    /// `decode(codec, lane, cells)`: the element that the cells' bytes hold at `lane` under
    /// `codec`.
    pub decode: spec_fn(CodecId, int, Seq<Seq<u8>>) -> Scalar,
    /// The codecs that decode a float format.
    pub float: ISet<CodecId>,
}

/// Codec `c` reads some cells as a number, and other cells of the same shape, at the same lane, as
/// a NaN or an infinity. Every float format does. A format that always yields a number for cells of
/// its shape never does; that an integer format decodes every value of its cells is the codec
/// library's duty.
#[verifier::opaque]
pub open spec fn float_format(cx: CodecEnv, c: CodecId) -> bool {
    exists|lane: int, a: Seq<Seq<u8>>, b: Seq<Seq<u8>>|
        #![trigger (cx.decode)(c, lane, a), (cx.decode)(c, lane, b)]
        same_shape(a, b) && (cx.decode)(c, lane, a) is Finite && (cx.decode)(
            c,
            lane,
            b,
        ) is NonFinite
}

/// **A format that always yields a number may not count as float.** That a kernel keeps the numbers
/// at a port of a float codec in range is trusted, and at a port of an integer codec it is proved;
/// so an integer format in the float set would turn a proved bound into a trusted one.
#[verifier::opaque]
pub open spec fn codecs_ok(cx: CodecEnv) -> bool {
    forall|c: CodecId| #[trigger] cx.float.contains(c) ==> float_format(cx, c)
}

/// Names one entry of the codec table.
pub struct CodecId(
    /// The entry's index.
    pub nat,
);

/// A codec environment that decodes nothing (for worlds and integer assertions that never decode).
pub open spec fn no_codecs() -> CodecEnv {
    CodecEnv {
        decode: |c: CodecId, lane: int, bs: Seq<Seq<u8>>| Scalar::NonFinite,
        float: ISet::empty(),
    }
}

/// The external operator environment, fixed by the reference graph before any certificate is
/// chosen. `rel(op, ins, out)`: `out` is an acceptable result of `op` on `ins` (per graph input,
/// per window member). `exact(op, ins)`: the exact reference function (the reference graph's
/// meaning), `None` where undefined.
pub struct OperatorSemantics {
    /// `rel(op, ins, out)`: `out` is an acceptable result of `op` on `ins`.
    pub rel: spec_fn(OpId, Seq<Seq<Tensor>>, Tensor) -> bool,
    /// `exact(op, ins)`: the exact reference result, `None` where undefined.
    pub exact: spec_fn(OpId, Seq<Seq<Tensor>>) -> Option<Tensor>,
}

/// The semantic environment a kernel contract is judged against
/// (`execution::kernel_contract::meets`).
pub struct Sem {
    /// The operator policy.
    pub policy: OperatorSemantics,
    /// The codec environment.
    pub codecs: CodecEnv,
}

/// What a valuation is checked against: a graph (the reference graph or the optimized graph, which
/// carries the value lengths), the step graph, the policy, the codecs, and the leaf values that
/// came in from outside (client inputs per value, pinned weights per node).
pub struct EvaluationContext {
    /// The graph (the reference graph or the optimized graph); it carries the value lengths.
    pub operator_graph: OperatorGraph,
    /// The step graph the values are instantiated over.
    pub step_graph: StepGraph,
    /// The operator policy.
    pub policy: OperatorSemantics,
    /// The codec environment.
    pub codecs: CodecEnv,
    /// The client input of each client-input value.
    pub ingress: IMap<ValueId, Tensor>,
    /// The pinned tensor of each weight node.
    pub weights: IMap<GraphNodeId, Tensor>,
}

/// The semantic environment of a world: its policy and codecs.
pub open spec fn sem_of(w: EvaluationContext) -> Sem {
    Sem { policy: w.policy, codecs: w.codecs }
}

/// Every value `ids` names is `Ok` in `env`.
pub open spec fn all_ok(env: Env, ids: Seq<Seq<ValueId>>) -> bool {
    forall|i: int, j: int|
        0 <= i < ids.len() && 0 <= j < ids[i].len() ==> (#[trigger] env[ids[i][j]]) is Ok
}

/// The tensor of an `Ok` outcome (the empty tensor for `Fault`).
pub open spec fn ok_value(o: Outcome) -> Tensor {
    match o {
        Outcome::Ok(t) => t,
        Outcome::Fault => Seq::empty(),
    }
}

/// The tensors `env` gives the values `ids` names, one input after the other.
pub open spec fn ok_values(env: Env, ids: Seq<Seq<ValueId>>) -> Seq<Seq<Tensor>> {
    ids.map_values(|one: Seq<ValueId>| one.map_values(|x: ValueId| ok_value(env[x])))
}

/// The zero tensor of `n` elements.
pub open spec fn zero_tensor(n: nat) -> Tensor {
    Seq::new(n, |k: int| 0real)
}

/// Local validity of one value. A value at a padding step is the zero tensor of its length,
/// whatever its node. Leaves equal their ingress value (the anchoring to actual client inputs and
/// pinned weights). An `Ok` value has its value length. An operator value with all inputs `Ok` is
/// `Ok(t)` with `rel(op, ins, t)`, or `Fault` only if it is in `faults`; with any input `Fault` it
/// is `Fault`. Only `id`'s own inputs are mentioned, so a neighbor's fault never touches it.
pub open spec fn node_ok(
    w: EvaluationContext,
    faults: ISet<ValueId>,
    env: Env,
    id: ValueId,
) -> bool {
    let n = w.operator_graph.nodes[id.node];
    let ids = input_ids(w.operator_graph, w.step_graph, id);
    &&& instantiated(w.operator_graph, w.step_graph, id)
    &&& env.contains_key(id)
    &&& (env[id] is Ok ==> ok_value(env[id]).len() == (w.operator_graph.lens)(id))
    &&& w.operator_graph.kinds.contains_key(n.op)
    &&& if is_pad(w.operator_graph, w.step_graph, id.step) {
        env[id] == Outcome::Ok(zero_tensor((w.operator_graph.lens)(id)))
    } else {
        match w.operator_graph.kinds[n.op] {
            OpKind::ClientInput => w.ingress.contains_key(id) && env[id] == Outcome::Ok(
                w.ingress[id],
            ),
            OpKind::Weight => w.weights.contains_key(id.node) && env[id] == Outcome::Ok(
                w.weights[id.node],
            ),
            _ => {
                &&& forall|i: int, j: int|
                    0 <= i < ids.len() && 0 <= j < ids[i].len() ==> env.contains_key(
                        #[trigger] ids[i][j],
                    )
                &&& if all_ok(env, ids) {
                    ||| (env[id] is Ok && (w.policy.rel)(
                        n.op,
                        ok_values(env, ids),
                        ok_value(env[id]),
                    ))
                    ||| (env[id] is Fault && faults.contains(id))
                } else {
                    env[id] is Fault
                }
            },
        }
    }
}

/// `env` explains the graph against `faults`: every value it names is locally valid (so its inputs
/// are named too).
pub open spec fn explains(w: EvaluationContext, faults: ISet<ValueId>, env: Env) -> bool {
    forall|id: ValueId| #[trigger] env.contains_key(id) ==> node_ok(w, faults, env, id)
}

/// `s` is closed under taking inputs.
pub open spec fn ancestor_closed(w: EvaluationContext, s: ISet<ValueId>) -> bool {
    forall|x: ValueId, i: int, j: int|
        #![trigger s.contains(x), input_ids(w.operator_graph, w.step_graph, x)[i][j]]
        s.contains(x) && 0 <= i < input_ids(w.operator_graph, w.step_graph, x).len() && 0 <= j
            < input_ids(w.operator_graph, w.step_graph, x)[i].len() ==> s.contains(
            input_ids(w.operator_graph, w.step_graph, x)[i][j],
        )
}

/// The dependency cone of `id` holds no value of `faults`: some input-closed set containing `id`
/// has none of them. Depends on the graph and the set only, never on a valuation. The claim asks it
/// of the values that faulted or missed: of the whole run (`run_taint`), or before one call
/// (`tainted_before`).
pub open spec fn clean(w: EvaluationContext, faults: ISet<ValueId>, id: ValueId) -> bool {
    let said = {
        exists|s: ISet<ValueId>|
            s.contains(id) && ancestor_closed(w, s) && forall|x: ValueId| #[trigger]
                s.contains(x) ==> !faults.contains(x)
    };
    said
}

// ---------------------------------------------------------------- Exact reference
/// The policy is exact: the relation is the exact function.
pub open spec fn exact_policy(p: OperatorSemantics) -> bool {
    forall|op: OpId, ins: Seq<Seq<Tensor>>, t: Tensor| #[trigger]
        (p.rel)(op, ins, t) <==> (p.exact)(op, ins) == Some(t)
}

/// The exact policy of `p`'s reference functions.
pub open spec fn exact_only_policy(p: OperatorSemantics) -> OperatorSemantics {
    OperatorSemantics {
        rel: |op: OpId, ins: Seq<Seq<Tensor>>, t: Tensor| (p.exact)(op, ins) == Some(t),
        exact: p.exact,
    }
}

/// What the reference takes at an operator whose result the model leaves open (which experts score
/// best, a drawn token): a result for each operator and its inputs, `None` where it takes none. One
/// function for the reference graph and the optimized graph, so both see one choice for the same
/// inputs.
pub type Choices = spec_fn(OpId, Seq<Seq<Tensor>>) -> Option<Tensor>;

/// `pick` is one of the ways to settle what the model leaves open: it answers only at a decision (a
/// `Discrete` operator of the reference graph), only where the model gives no exact result, with a
/// result that the policy accepts, of the length that the reference graph gives the value.
#[verifier::opaque]
pub open spec fn choices_valid(p: OperatorSemantics, g1: OperatorGraph, pick: Choices) -> bool {
    &&& forall|op: OpId, ins: Seq<Seq<Tensor>>|
        (#[trigger] pick(op, ins)) matches Some(t) ==> {
            &&& g1.kinds.contains_key(op) && g1.kinds[op] is Discrete
            &&& (p.exact)(op, ins) is None && (p.rel)(op, ins, t)
        }
    &&& choice_lengths_valid(g1, pick)
}

/// The results of `pick` have the reference graph's lengths.
#[verifier::opaque]
pub open spec fn choice_lengths_valid(g1: OperatorGraph, pick: Choices) -> bool {
    forall|step_graph: StepGraph, v: ValueId, ins: Seq<Seq<Tensor>>|
        #![trigger inputs_have_graph_lengths(g1, step_graph, v, ins), pick(g1.nodes[v.node].op, ins)]
        step_graph_wf(step_graph) && g1.nodes.contains_key(v.node) && instantiated(
            g1,
            step_graph,
            v,
        ) && !is_pad(g1, step_graph, v.step) && inputs_have_graph_lengths(g1, step_graph, v, ins)
            ==> (pick(g1.nodes[v.node].op, ins) matches Some(t) ==> t.len() == (g1.lens)(v))
}

/// The exact policy of `p`, its open results settled by `pick`: an exact result where the model has
/// one, `pick`'s where it has none.
pub open spec fn decided(p: OperatorSemantics, pick: Choices) -> OperatorSemantics {
    let exact = |op: OpId, ins: Seq<Seq<Tensor>>|
        if (p.exact)(op, ins) is Some {
            (p.exact)(op, ins)
        } else {
            pick(op, ins)
        };
    OperatorSemantics {
        rel: |op: OpId, ins: Seq<Seq<Tensor>>, t: Tensor| exact(op, ins) == Some(t),
        exact,
    }
}

/// `env` is (part of) the exact reference rollout of the reference graph on the given step graph,
/// client inputs and pinned weights: every value is exact and none is a fault. Deterministic, so
/// any two such valuations agree where both are defined.
pub open spec fn reference_env(
    p: OperatorSemantics,
    g1: OperatorGraph,
    step_graph: StepGraph,
    ingress: IMap<ValueId, Tensor>,
    weights: IMap<GraphNodeId, Tensor>,
    env: Env,
) -> bool {
    explains(
        EvaluationContext {
            operator_graph: g1,
            step_graph,
            policy: exact_only_policy(p),
            codecs: no_codecs(),
            ingress,
            weights,
        },
        ISet::empty(),
        env,
    )
}

} // verus!
/// The enums whose variants carry data, apart so that the lint exception below covers only the
/// accessors Verus generates for them; plain cargo, which has no accessors, still denies a missing
/// variant or field doc.
mod variants {
    #![cfg_attr(
        verus_keep_ghost,
        allow(
            missing_docs,
            reason = "Verus adds undocumented accessors for the data of each variant"
        )
    )]
    use crate::model::eval::*;
    #[cfg(verus_keep_ghost)]
    use vstd::prelude::*;

    verus! {

/// What a valuation gives a value: its tensor, or `Fault` when the value is of the fault set
/// that the valuation is checked against, or an input of it is `Fault` (`node_ok`).
pub enum Outcome {
    /// The value's tensor.
    Ok(Tensor),
    /// The value is faulted.
    Fault,
}

/// One decoded element: a finite real, or NaN/Inf.
pub enum Scalar {
    /// A finite element, as a real.
    Finite(real),
    /// NaN or an infinity.
    NonFinite,
}

} // verus!
}
