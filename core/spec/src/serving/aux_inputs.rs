//! **The auxiliary inputs of a request**, such as its pictures: at which tokens of its prompt each
//! stands, which step of the graph holds it, and that each token reads this request's own one and
//! no other. A kind of value is data of a rule's links (`GhostAuxiliaryInputKind`); nothing here
//! names one. With no kind (`aux_input_kinds` empty) `reads_own_aux_inputs` holds of every step,
//! and `aux_inputs_fit` says that the request has no tensor beside its prompt.
//!
//! A step that holds a value is found by the value's bytes and never by a number or an owner: two
//! requests with one picture may read one step.
use crate::model::eval::{CodecEnv, Tensor};
#[cfg(verus_keep_ghost)]
use crate::model::graph::{OpKind, StepId, is_pad, kind_of, parent, reads_group, stage_looks_back};
use crate::model::graph::{EdgeId, OperatorGraph, GraphNodeId, StageId, StepGraph, ValueId};
#[cfg(verus_keep_ghost)]
use crate::serving::links::LinksV;
#[cfg(verus_keep_ghost)]
use crate::serving::request::{ReqInput, input_tokens};
use crate::model::value::TensorCodec;
#[cfg(verus_keep_ghost)]
use crate::model::value::{GhostNamedTensor, TensorDataV};
use vstd::prelude::*;

verus! {

/// The words that stand for a value in a prompt: word `first + k` is its place `k`.
pub ghost struct PlaceholderTokens {
    /// The word of place 0.
    pub first: nat,
    /// How many tokens of the prompt a value has, one a place.
    pub tokens: nat,
    /// The tokens of one value are computed together, so each reads those after it too.
    pub together: bool,
}

/// A kind of auxiliary input of a request.
pub ghost struct GhostAuxiliaryInputKind {
    /// The name of its tensors in the request.
    pub name: Seq<char>,
    /// Their number format.
    pub codec: TensorCodec,
    /// Their dimensions.
    pub shape: Seq<nat>,
    /// The edge over which a token reads the step that holds its value.
    pub edge: EdgeId,
    /// The stage of that step.
    pub stage: StageId,
    /// The leaf at which that step takes the value in.
    pub leaf: GraphNodeId,
    /// The words that stand for its places. `None`: it is for the whole request.
    pub places: Option<PlaceholderTokens>,
}

/// Steps as somebody saw them: the graph that they were computed by, what the bytes of a number
/// format mean, the graph of steps, and the values that came in from outside.
pub ghost struct StepContext {
    /// The graph.
    pub g: OperatorGraph,
    /// What bytes mean.
    pub cx: CodecEnv,
    /// The graph of steps.
    pub d: StepGraph,
    /// The values from outside.
    pub ing: IMap<ValueId, Tensor>,
}

// ---------------------------------------------------------------- Where a value stands in the
// prompt
/// The token id that token `i` of the prompt is.
pub open spec fn prompt_token_at(q: ReqInput, i: int) -> int {
    input_tokens(q)[i].words()[0]
}

/// Token `i` of the prompt stands for this place of a value of kind `b`.
pub open spec fn place_at(b: GhostAuxiliaryInputKind, q: ReqInput, i: int) -> Option<nat> {
    match b.places {
        Some(p) => if 0 <= i < input_tokens(q).len() && p.first <= prompt_token_at(q, i) < p.first
            + p.tokens {
            Some((prompt_token_at(q, i) - p.first) as nat)
        } else {
            None
        },
        None => None,
    }
}

/// How many values of kind `b` begin at tokens `0..=i`.
// verus-lint: allow(closed-by-default-owed): heavy, and each proof that uses it reads its body
pub open spec fn begun(b: GhostAuxiliaryInputKind, q: ReqInput, i: int) -> nat
    decreases i + 1,
{
    if i < 0 {
        0
    } else {
        begun(b, q, i - 1) + if place_at(b, q, i) == Some(0nat) {
            1nat
        } else {
            0
        }
    }
}

/// How many of the tensors from place `from` on have the name `name`.
// verus-lint: allow(closed-by-default-owed): heavy, and each proof that uses it reads its body
pub open spec fn named_from(s: Seq<GhostNamedTensor>, name: Seq<char>, from: nat) -> nat
    decreases s.len() - from,
{
    if from >= s.len() {
        0
    } else {
        named_from(s, name, from + 1) + if s[from as int].name == name {
            1nat
        } else {
            0
        }
    }
}

/// How many auxiliary inputs named `name` the request has; `inputs[0]` is the prompt.
pub open spec fn count_named(q: ReqInput, name: Seq<char>) -> nat {
    named_from(q.inputs, name, 1)
}

/// The place of the `r`-th tensor named `name` from place `from` on, counted from 0.
// verus-lint: allow(closed-by-default-owed): heavy, and each proof that uses it reads its body
pub open spec fn nth_named(s: Seq<GhostNamedTensor>, name: Seq<char>, r: nat, from: nat) -> Option<
    nat,
>
    decreases s.len() - from,
{
    if from >= s.len() {
        None
    } else if s[from as int].name != name {
        nth_named(s, name, r, from + 1)
    } else if r == 0 {
        Some(from)
    } else {
        nth_named(s, name, (r - 1) as nat, from + 1)
    }
}

/// The place in `inputs` of the `r`-th value named `name`, counted from 0; `inputs[0]` is the
/// prompt.
pub open spec fn value_at(q: ReqInput, name: Seq<char>, r: nat) -> Option<nat> {
    nth_named(q.inputs, name, r, 1)
}

/// **Which value token `i` of the prompt reads**: of a kind with places the one whose run the token
/// stands in, of a kind for the whole request its one value. It means something only of a request
/// that `aux_inputs_fit` allows: in another prompt a place can stand before any run has begun, and
/// then there is no run to count.
pub open spec fn uses(b: GhostAuxiliaryInputKind, q: ReqInput, i: int) -> Option<nat> {
    match b.places {
        Some(_) => if place_at(b, q, i) is Some {
            value_at(q, b.name, (begun(b, q, i) - 1) as nat)
        } else {
            None
        },
        None => value_at(q, b.name, 0),
    }
}

/// Token `i` stands for a place of a value of kind `k`, whose tokens are computed together.
pub open spec fn in_placeholder_run(l: LinksV, q: ReqInput, i: int, k: int) -> bool {
    0 <= k < l.aux_input_kinds.len() && (l.aux_input_kinds[k].places matches Some(p) && p.together)
        && place_at(l.aux_input_kinds[k], q, i) is Some
}

/// The last token that is computed together with token `i`: the end of its run, and of a token that
/// is computed alone the token itself.
// verus-lint: allow(closed-by-default-owed): heavy, and each proof that uses it reads its body
pub open spec fn together_end(l: LinksV, q: ReqInput, i: int) -> int {
    if exists|k: int| #[trigger] in_placeholder_run(l, q, i, k) {
        let b = l.aux_input_kinds[choose|k: int| #[trigger] in_placeholder_run(l, q, i, k)];
        i + (b.places->Some_0.tokens - 1 - place_at(b, q, i)->Some_0)
    } else {
        i
    }
}

/// Token `i` stands for no place of a value, of any kind: it is a word of the text, or there is no
/// such token.
// verus-lint: allow(closed-by-default-owed): heavy, and each proof that uses it reads its body
pub open spec fn text_at(l: LinksV, q: ReqInput, i: int) -> bool {
    forall|k: int|
        0 <= k < l.aux_input_kinds.len() ==> place_at(#[trigger] l.aux_input_kinds[k], q, i) is None
}

/// Token `i`, which stands for place `k` of a value of kind `b`, is in a whole run: the token
/// before is place `k - 1`, or for `k == 0` text or nothing; the token after is place `k + 1`, or
/// after the last place text, and there is one. So runs are whole, in order and never touch,
/// whatever their kinds, and the last token of a prompt is a word of its text.
// verus-lint: allow(closed-by-default-owed): heavy, and each proof that uses it reads its body
pub open spec fn run_whole(
    l: LinksV,
    b: GhostAuxiliaryInputKind,
    q: ReqInput,
    i: int,
    k: nat,
) -> bool {
    &&& if k == 0 {
        text_at(l, q, i - 1)
    } else {
        place_at(b, q, i - 1) == Some((k - 1) as nat)
    }
    &&& i + 1 < input_tokens(q).len()
    &&& if k + 1 == b.places->Some_0.tokens {
        text_at(l, q, i + 1)
    } else {
        place_at(b, q, i + 1) == Some(k + 1)
    }
}

/// `x` is a value of kind `b`: of its name, its format and its dimensions, and whole.
pub open spec fn of_kind(b: GhostAuxiliaryInputKind, x: GhostNamedTensor) -> bool {
    x.name == b.name && x.data.codec == b.codec && x.data.shape == b.shape && x.data.wf()
}

/// The values of kind `b` fit the prompt: each run of places has its value and each value its run;
/// of a kind for the whole request there is one at most.
// verus-lint: allow(closed-by-default-owed): heavy, and each proof that uses it reads its body
pub open spec fn kind_fits(l: LinksV, b: GhostAuxiliaryInputKind, q: ReqInput) -> bool {
    match b.places {
        Some(_) => begun(b, q, input_tokens(q).len() - 1) == count_named(q, b.name) && forall|
            i: int,
        |
            (#[trigger] place_at(b, q, i)) matches Some(k) ==> run_whole(l, b, q, i, k),
        None => count_named(q, b.name) <= 1,
    }
}

/// `x` is a value of a kind of the rule.
// verus-lint: allow(closed-by-default-owed): heavy, and each proof that uses it reads its body
pub open spec fn of_some_kind(l: LinksV, x: GhostNamedTensor) -> bool {
    exists|k: int| 0 <= k < l.aux_input_kinds.len() && of_kind(#[trigger] l.aux_input_kinds[k], x)
}

/// **The auxiliary inputs of the request fit its prompt**: each tensor beside the prompt is a value
/// of a kind of the rule, the values of each kind fit, and a request with a value has a prompt: it
/// is the tokens of the prompt that read a value, and each output reads what the last token does.
#[verifier::opaque]
pub open spec fn aux_inputs_fit(l: LinksV, q: ReqInput) -> bool {
    &&& (q.inputs.len() > 1 ==> input_tokens(q).len() > 0)
    &&& forall|j: int| 1 <= j < q.inputs.len() ==> of_some_kind(l, #[trigger] q.inputs[j])
    &&& forall|k: int|
        0 <= k < l.aux_input_kinds.len() ==> kind_fits(l, #[trigger] l.aux_input_kinds[k], q)
}

// ---------------------------------------------------------------- Which step holds a value
/// **Step `e` holds the value `v`**: it is of the kind's stage, alone, no padding, reads nothing
/// but itself and the load, and its leaf took in `v`.
#[verifier::opaque]
pub open spec fn step_holds_aux_input(
    x: StepContext,
    l: LinksV,
    b: GhostAuxiliaryInputKind,
    e: StepId,
    v: TensorDataV,
) -> bool {
    &&& e.0 < x.d.steps.len() && x.d.steps[e.0 as int].stage == b.stage
        && x.d.steps[e.0 as int].last == e && !is_pad(x.g, x.d, e)
    &&& forall|y: EdgeId| y != l.load_edge ==> #[trigger] parent(x.d, e, y) is None
    &&& x.ing.contains_key(ValueId { step: e, node: b.leaf }) && v.meaning(x.cx) == Some(
        x.ing[ValueId { step: e, node: b.leaf }],
    )
}

/// Step `s`, on token `i` of the prompt, reads this request's own value of kind `b` there, and none
/// where the prompt has none.
pub open spec fn uses_kind(
    x: StepContext,
    l: LinksV,
    b: GhostAuxiliaryInputKind,
    q: ReqInput,
    s: StepId,
    i: int,
) -> bool {
    match uses(b, q, i) {
        None => parent(x.d, s, b.edge) is None,
        Some(j) => 0 < j < q.inputs.len() && (parent(x.d, s, b.edge) matches Some(e)
            && step_holds_aux_input(x, l, b, e, q.inputs[j as int].data)),
    }
}

/// **Step `s`, on token `i` of the prompt, reads this request's own value of each kind there, and
/// none where the prompt has none.** It says whose value a token reads, not how often that is
/// computed: two tokens of one picture may read two steps, each computed from the picture's own
/// bytes.
#[verifier::opaque]
pub open spec fn reads_own_aux_inputs(
    x: StepContext,
    l: LinksV,
    q: ReqInput,
    s: StepId,
    i: int,
) -> bool {
    forall|k: int|
        0 <= k < l.aux_input_kinds.len() ==> uses_kind(
            x,
            l,
            #[trigger] l.aux_input_kinds[k],
            q,
            s,
            i,
        )
}

/// Step `e` holds an auxiliary input of `q`.
#[verifier::opaque]
pub open spec fn aux_input_step(x: StepContext, l: LinksV, q: ReqInput, e: StepId) -> bool {
    exists|k: int, j: int|
        0 <= k < l.aux_input_kinds.len() && 0 < j < q.inputs.len() && (#[trigger] q.inputs[j]).name
            == (#[trigger] l.aux_input_kinds[k]).name && step_holds_aux_input(
            x,
            l,
            l.aux_input_kinds[k],
            e,
            q.inputs[j].data,
        )
}

/// The value `v` is what came in at the leaf of a kind of value, at a step that holds an auxiliary
/// input of `q` of that very kind.
#[verifier::opaque]
pub open spec fn aux_input_leaf(x: StepContext, l: LinksV, q: ReqInput, v: ValueId) -> bool {
    exists|k: int, j: int|
        0 <= k < l.aux_input_kinds.len() && 0 < j < q.inputs.len() && (#[trigger] q.inputs[j]).name
            == (#[trigger] l.aux_input_kinds[k]).name && v.node == l.aux_input_kinds[k].leaf
            && step_holds_aux_input(x, l, l.aux_input_kinds[k], v.step, q.inputs[j].data)
}

/// On the edge of each kind of value, step `s` has the parent of step `p`.
#[verifier::opaque]
pub open spec fn keeps_aux_inputs(l: LinksV, d: StepGraph, s: StepId, p: StepId) -> bool {
    forall|k: int|
        0 <= k < l.aux_input_kinds.len() ==> parent(d, s, (#[trigger] l.aux_input_kinds[k]).edge)
            == parent(d, p, l.aux_input_kinds[k].edge)
}

/// Step `s` has no parent on the edge of any kind of value: it reads no auxiliary input of a
/// request.
#[verifier::opaque]
pub open spec fn reads_no_aux_input(l: LinksV, d: StepGraph, s: StepId) -> bool {
    forall|k: int|
        0 <= k < l.aux_input_kinds.len() ==> parent(
            d,
            s,
            (#[trigger] l.aux_input_kinds[k]).edge,
        ) is None
}

/// `e` is the edge of a kind of value.
// verus-lint: allow(closed-by-default-owed): heavy, and each proof that uses it reads its body
pub open spec fn aux_input_edge(l: LinksV, e: EdgeId) -> bool {
    exists|k: int| 0 <= k < l.aux_input_kinds.len() && (#[trigger] l.aux_input_kinds[k]).edge == e
}

/// `n` is the leaf at which a value is taken in.
// verus-lint: allow(closed-by-default-owed): heavy, and each proof that uses it reads its body
pub open spec fn aux_input_node(l: LinksV, n: GraphNodeId) -> bool {
    exists|k: int| 0 <= k < l.aux_input_kinds.len() && (#[trigger] l.aux_input_kinds[k]).leaf == n
}

// ---------------------------------------------------------------- What verified startup finds of
// the graph
/// Node `n` takes its value from outside, and is no weight.
pub open spec fn takes_in(g: OperatorGraph, n: GraphNodeId) -> bool {
    g.nodes.contains_key(n) && kind_of(g, g.nodes[n].op) == Some(OpKind::ClientInput)
}

/// The stage of kind `b` is its own: none of the rule's other stages, with nothing that it emits,
/// and it looks back at the load step alone.
// verus-lint: allow(closed-by-default-owed): heavy, and each proof that uses it reads its body
pub open spec fn value_stage_ok(g: OperatorGraph, l: LinksV, b: GhostAuxiliaryInputKind) -> bool {
    &&& g.stages.contains_key(b.stage) && !g.outputs.contains_key(b.stage)
    &&& b.stage != l.load_stage && b.stage != l.input_stage && b.stage != l.first_stage && b.stage
        != l.stage
    &&& forall|e: EdgeId| #[trigger] stage_looks_back(g, b.stage, e) ==> e == l.load_edge
}

/// The leaf of kind `b` is the one leaf of its stage from outside, stands at no other stage, and is
/// none that the rule gives a value.
// verus-lint: allow(closed-by-default-owed): heavy, and each proof that uses it reads its body
pub open spec fn value_leaf_ok(g: OperatorGraph, l: LinksV, b: GhostAuxiliaryInputKind) -> bool {
    &&& takes_in(g, b.leaf) && g.stages[b.stage].contains(b.leaf)
    &&& forall|n: GraphNodeId| #[trigger]
        takes_in(g, n) && g.stages[b.stage].contains(n) ==> n == b.leaf
    &&& forall|st: StageId|
        g.stages.contains_key(st) && #[trigger] g.stages[st].contains(b.leaf) ==> st == b.stage
    &&& b.leaf != l.input_node && !l.names(b.leaf)
}

/// The edge of kind `b` is one that the rule keeps, and has no other use.
pub open spec fn value_edge_ok(g: OperatorGraph, l: LinksV, b: GhostAuxiliaryInputKind) -> bool {
    &&& l.kept.contains(b.edge) && b.edge != l.across && b.edge != l.within && b.edge
        != l.input_edge && b.edge != l.load_edge
    &&& (l.feed matches Some(f) ==> f.edge != b.edge) && !g.padding.padded.contains_key(b.edge)
}

/// Two kinds share no name, no edge, no stage and no place word.
pub open spec fn kinds_apart(a: GhostAuxiliaryInputKind, b: GhostAuxiliaryInputKind) -> bool {
    &&& a.name != b.name && a.edge != b.edge && a.stage != b.stage
    &&& (a.places matches Some(x) ==> (b.places matches Some(y) ==> x.first + x.tokens <= y.first
        || y.first + y.tokens <= x.first))
}

/// Every two kinds of the rule are apart. So a token stands for a place of one kind at most, and
/// `together_end` has one answer.
// verus-lint: allow(closed-by-default-owed): heavy, and each proof that uses it reads its body
pub open spec fn aux_input_kinds_apart(l: LinksV) -> bool {
    forall|k: int, k2: int|
        0 <= k < k2 < l.aux_input_kinds.len() ==> kinds_apart(
            #[trigger] l.aux_input_kinds[k],
            #[trigger] l.aux_input_kinds[k2],
        )
}

/// **What verified startup finds of the graph**: each kind has a stage, a leaf and an edge of its
/// own, a value with places has one at least, and only on the input edge does a node read its whole
/// group. The load's stage is one of the graph's, so that no kind has its leaf there is said of a
/// stage that there is.
#[verifier::opaque]
pub open spec fn aux_input_kinds_ok(g: OperatorGraph, l: LinksV) -> bool {
    &&& g.stages.contains_key(l.load_stage)
    &&& forall|k: int|
        0 <= k < l.aux_input_kinds.len() ==> {
            let b = #[trigger] l.aux_input_kinds[k];
            value_stage_ok(g, l, b) && value_leaf_ok(g, l, b) && value_edge_ok(g, l, b) && (
            b.places matches Some(p) ==> p.tokens > 0)
        }
    &&& aux_input_kinds_apart(l)
    &&& forall|e: EdgeId| #[trigger] reads_group(g, e) ==> e == l.input_edge
}

} // verus!
