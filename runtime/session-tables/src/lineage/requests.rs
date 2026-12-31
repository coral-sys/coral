//! The ghost record of what every step of the run took in, which lineage keeps with its step graph.
//!
//! Lineage keeps one [`StepLine`] for every step that it ever linked, live or dropped, and one
//! [`ReqLine`] for each registered request. `requests_ok` is the invariant: a step's line says what
//! its chain took in, and a client step's chain holds client steps of its own request from its
//! line's `base` on. Linking keeps it one step at a time (`lemma_push`, `lemma_push_all`), and
//! registering keeps it (`lemma_register`).
//!
//! Three predicates tie the record to the run. `map_agrees`: the table that a session states
//! (`ReqSpec`s) names what the record has. `run_matches_log_inputs`: the run holds what the record
//! says, which the runner has to show. `record_step_graph_ok`: what lineage keeps over the step
//! graph. `lemma_request_map` in the module `map` shows `request_map_ok` from them.
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::request_map::*;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::links::LinksV;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{
    ReqSpec, Served, edge_chain, input_tokens, input_value, takes_input_token,
};
use coral_spec::serving::request::{ReqId, ReqInput};
use coral_spec::model::value::TensorDataV;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::CodecEnv;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{parent, Step, StepGraph};
use coral_spec::model::graph::{EdgeId, StageId, StepId};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::Run;
#[cfg(verus_keep_ghost)]
use super::keys::{lemma_token_of_key_none, value_links, token_of_key};
#[cfg(verus_keep_ghost)]
use values::held_step_input;
use super::keys::ValueLink;
use vstd::prelude::*;

mod behind;
pub mod cut;
pub mod step_graph;
pub mod keyed;
mod last;
pub mod learned;
pub mod map;
pub mod record_below;
pub mod value_pushed;
pub mod values;

verus! {

/// What one step of the run took in.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "only proofs read it"))]
pub ghost struct StepLine {
    /// Its request; `None`: a step of no request, such as a padding step.
    pub req: Option<ReqId>,
    /// The input token that it holds at the input node; `None`: it took in none.
    pub token: Option<TensorDataV>,
    /// The engine fed the input token, not a client.
    pub fed: bool,
    /// The input tokens that its chain on the input edge took in, first step first; `None`: a step
    /// of the chain took in none, or one that only the GPU has.
    pub took: Option<Seq<TensorDataV>>,
    /// For a client step: where its request's own client steps begin on its chain.
    pub base: StepId,
    /// The value that it holds, for a step of no request that computes the value of an auxiliary
    /// input.
    pub value: Option<HeldValue>,
}

/// A value that a step holds: its kind, the number that names its bytes, and the bytes.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "only proofs read it"))]
pub ghost struct HeldValue {
    /// The kind's place in the graph's list.
    pub kind: nat,
    /// The number of the bytes.
    pub number: nat,
    /// The bytes.
    pub data: TensorDataV,
}

impl StepLine {
    /// A step of request `q` that holds an input token that a client sent.
    // verus-lint: allow(no-new-open-spec): the request map reads a client step with it
    pub open spec fn client_of(self, q: ReqId) -> bool {
        self.req == Some(q) && self.token is Some && !self.fed
    }

    /// A step of some request that holds an input token that a client sent.
    // verus-lint: allow(no-new-open-spec): the request map reads a client step with it
    pub open spec fn is_client(self) -> bool {
        self.req is Some && self.client_of(self.req->0)
    }
}

/// Two lists of input tokens mean the same: they are equally long, and tokens at the same place
/// mean the same in every codec environment. A client's integers written in the input node's format
/// mean what the client sent.
// verus-lint: allow(no-new-open-spec): register's requires and req_ok are stated with it
#[verifier::opaque]
pub open spec fn input_tokens_mean_same(a: Seq<TensorDataV>, b: Seq<TensorDataV>) -> bool {
    &&& a.len() == b.len()
    &&& forall|i: int, cx: CodecEnv|
        0 <= i < a.len() ==> #[trigger] a[i].meaning(cx) == #[trigger] b[i].meaning(cx)
}

/// One registered request: what it asked for as admitted, its input tokens, and its last input step
/// once its chain has taken in all of them.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "only proofs read it"))]
pub ghost struct ReqLine {
    /// What it asked for, as admitted.
    pub input: ReqInput,
    /// The seed of its random choices, as admission resolved it.
    pub resolved_seed: u64,
    /// The input tokens of its input, each as its key. `keys::token_of_key` gives the token that a
    /// key stands for.
    pub tokens: Seq<TensorDataV>,
    /// Its last input step.
    pub last: Option<StepId>,
    /// What the numbers in its input tokens name, by kind and number: its auxiliary inputs.
    pub aux_inputs: Map<(nat, nat), TensorDataV>,
    /// For a later run of a request's text, the tokens that were delivered to its client before the
    /// run. Empty for every other request.
    pub delivered: Seq<TensorDataV>,
}

/// The record: one line per step of the step graph, in step order, and one per registered request.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "only proofs read it"))]
pub ghost struct LineageLog {
    /// Line `i` is step `i`'s.
    pub steps: Seq<StepLine>,
    /// The registered requests.
    pub reqs: Map<ReqId, ReqLine>,
}

/// What a new step takes in, as linking knows it.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "only proofs read it"))]
pub ghost struct PushedStep {
    /// Its request.
    pub req: Option<ReqId>,
    /// The input token that it holds.
    pub token: Option<TensorDataV>,
    /// The engine fed the input token.
    pub fed: bool,
    /// The input tokens that its chain took in.
    pub took: Option<Seq<TensorDataV>>,
    /// The value that it holds.
    pub value: Option<HeldValue>,
}

/// Step `s`'s line.
// verus-lint: allow(no-new-open-spec): the request map reads a step's line with it
pub open spec fn line(t: Seq<StepLine>, s: StepId) -> StepLine {
    t[s.0 as int]
}

/// The steps `c` hold exactly the input tokens `h`, in order.
pub closed spec fn held(t: Seq<StepLine>, c: Seq<StepId>, h: Seq<TensorDataV>) -> bool {
    &&& c.len() == h.len()
    &&& forall|i: int| 0 <= i < c.len() ==> (#[trigger] line(t, c[i])).token == Some(h[i])
}

/// Step `s`'s line is right: its chain holds the input tokens that the line says it took in, and
/// for a client step, every step of its chain from its `base` on is a client step of its request.
pub closed spec fn line_ok(t: Seq<StepLine>, d: StepGraph, e: EdgeId, s: StepId) -> bool {
    let l = line(t, s);
    let c = edge_chain(d, e, s);
    &&& l.took matches Some(h) ==> held(t, c, h)
    &&& l.is_client() ==> c.contains(l.base) && forall|i: int|
        0 <= i < c.len() && c[i].0 >= l.base.0 ==> (#[trigger] line(t, c[i])).client_of(l.req->0)
}

/// What a right line says of the steps that are its request's own.
pub(super) proof fn lemma_line_own(t: Seq<StepLine>, d: StepGraph, e: EdgeId, s: StepId)
    requires
        line_ok(t, d, e, s),
    ensures
        super::given::own_part_ok(t, d, e, s),
{
    reveal(super::given::own_part_ok);
}

/// Request `q`'s last input step, if it has one, is a client step of `q` whose chain took in
/// exactly `q`'s input tokens. That these are the tokens of its input is stated by
/// `values::reqs_keyed`.
// verus-lint: allow(no-new-open-spec): a named piece of requests_ok, read by the request map
pub open spec fn req_ok(t: LineageLog, q: ReqId) -> bool {
    t.reqs[q].last matches Some(l) ==> l.0 < t.steps.len() && line(t.steps, l).client_of(q) && line(
        t.steps,
        l,
    ).took == Some(t.reqs[q].tokens)
}

/// **The record is right** for the step graph `d` with input edge `e`.
#[verifier::opaque]
pub open spec fn requests_ok(t: LineageLog, d: StepGraph, e: EdgeId) -> bool {
    &&& t.steps.len() == d.steps.len()
    &&& forall|s: StepId| s.0 < d.steps.len() ==> #[trigger] line_ok(t.steps, d, e, s)
    &&& forall|q: ReqId| #[trigger] t.reqs.contains_key(q) ==> req_ok(t, q)
}

/// No step and no request.
// verus-lint: allow(no-new-open-spec): the record of no request, named for the session's start
pub open spec fn no_requests() -> LineageLog {
    LineageLog { steps: Seq::empty(), reqs: Map::empty() }
}

// ---------------------------------------------------------------- How the record grows
/// Where a new step's own client steps begin: where its parent's do, when the parent is a client
/// step of the same request, else at the new step.
// verus-lint: allow(no-new-open-spec): push_step states a new line with it
pub open spec fn base_after(t: LineageLog, p: Option<StepId>, n: PushedStep, s: StepId) -> StepId {
    match p {
        Some(p) => if n.req is Some && line(t.steps, p).client_of(n.req->0) {
            line(t.steps, p).base
        } else {
            s
        },
        None => s,
    }
}

/// The record with one more step, whose parent on the input edge is `p`. A client step whose chain
/// completes its request's input tokens becomes the request's last input step, unless the request
/// has one.
pub closed spec fn push_step(t: LineageLog, p: Option<StepId>, n: PushedStep) -> LineageLog {
    let s = StepId(t.steps.len());
    let l = StepLine {
        req: n.req,
        token: n.token,
        fed: n.fed,
        took: n.took,
        base: base_after(t, p, n, s),
        value: n.value,
    };
    let q = n.req->0;
    LineageLog {
        steps: t.steps.push(l),
        reqs: if l.is_client() && t.reqs.contains_key(q) && t.reqs[q].last is None && n.took
            == Some(t.reqs[q].tokens) {
            t.reqs.insert(q, ReqLine { last: Some(s), ..t.reqs[q] })
        } else {
            t.reqs
        },
    }
}

/// What linking must show of a new step: its chain took in what its parent's chain took in, and
/// then its own input token.
// verus-lint: allow(no-new-open-spec): what linking shows of a new step, read by push
pub open spec fn new_step_ok(t: LineageLog, p: Option<StepId>, n: PushedStep) -> bool {
    n.took matches Some(h) ==> n.token matches Some(x) && h.len() >= 1 && h.last() == x && match p {
        Some(p) => line(t.steps, p).took == Some(h.drop_last()),
        None => h.len() == 1,
    }
}

/// The record with request `q` registered, with tokens `tokens`, whose numbers name `aux_inputs`,
/// to whose client the tokens `delivered` went before, and no input step yet.
// verus-lint: allow(no-new-open-spec): register's ensures states the record with it
pub open spec fn register_req(
    t: LineageLog,
    q: ReqId,
    tokens: Seq<TensorDataV>,
    input: ReqInput,
    resolved_seed: u64,
    aux_inputs: Map<(nat, nat), TensorDataV>,
    delivered: Seq<TensorDataV>,
) -> LineageLog {
    LineageLog {
        steps: t.steps,
        reqs: t.reqs.insert(
            q,
            ReqLine { input, resolved_seed, tokens, last: None, aux_inputs, delivered },
        ),
    }
}

/// The empty record is right for the empty step graph.
pub proof fn lemma_empty(d: StepGraph, e: EdgeId)
    requires
        d.steps.len() == 0,
    ensures
        requests_ok(no_requests(), d, e),
{
    reveal(requests_ok);
}

/// A record of one step that took in nothing, and of no request, is right for a step graph of one
/// step.
pub proof fn lemma_one_step(d: StepGraph, e: EdgeId, l: StepLine)
    requires
        d.steps.len() == 1,
        l.req is None,
        l.token is None,
        l.took is None,
    ensures
        requests_ok(LineageLog { steps: seq![l], reqs: Map::empty() }, d, e),
{
    reveal(requests_ok);
}

/// Registering a request, with the input tokens and the input of `rl`, keeps the record right.
pub proof fn lemma_register(t: LineageLog, d: StepGraph, e: EdgeId, q: ReqId, rl: ReqLine)
    requires
        requests_ok(t, d, e),
    ensures
        requests_ok(
            register_req(t, q, rl.tokens, rl.input, rl.resolved_seed, rl.aux_inputs, rl.delivered),
            d,
            e,
        ),
{
    reveal(requests_ok);
    let t2 = register_req(t, q, rl.tokens, rl.input, rl.resolved_seed, rl.aux_inputs, rl.delivered);
    assert forall|s: StepId| s.0 < d.steps.len() implies #[trigger] line_ok(t2.steps, d, e, s) by {
        assert(line_ok(t.steps, d, e, s));
    }
    assert forall|q2: ReqId| #[trigger] t2.reqs.contains_key(q2) implies req_ok(t2, q2) by {
        if q2 != q {
            assert(req_ok(t, q2));
        }
    }
}

/// An old step keeps its line and its chain when one step is pushed.
proof fn lemma_old_line(
    t: LineageLog,
    d: StepGraph,
    d2: StepGraph,
    e: EdgeId,
    p: Option<StepId>,
    n: PushedStep,
    s: StepId,
)
    requires
        requests_ok(t, d, e),
        d2.steps == d.steps.push(d2.steps.last()),
        s.0 < d.steps.len(),
    ensures
        line_ok(push_step(t, p, n).steps, d2, e, s),
        edge_chain(d2, e, s) == edge_chain(d, e, s),
{
    reveal(requests_ok);
    let t2 = push_step(t, p, n);
    assert(d.steps.is_prefix_of(d2.steps));
    lemma_chain_extends(d, d2, e, s);
    lemma_chain_rises(d, e, s);
    let c = edge_chain(d, e, s);
    assert(line_ok(t.steps, d, e, s));
    assert forall|i: int| 0 <= i < c.len() implies #[trigger] line(t2.steps, c[i]) == line(
        t.steps,
        c[i],
    ) by {
        if i < c.len() - 1 {
            assert(c[i].0 < c[c.len() - 1].0);
        }
    }
    assert(line(t2.steps, s) == line(t.steps, s));
}

/// The step graph `d` with step `st` appended.
// verus-lint: allow(no-new-open-spec): push states the grown step graph with it
pub open spec fn step_graph_push(d: StepGraph, st: Step) -> StepGraph {
    StepGraph { steps: d.steps.push(st), ..d }
}

/// The new step's parent `pp` is an old step whose chain, in the grown step graph, is its old
/// chain; the new step's chain is that chain, then the new step; and the steps of that chain keep
/// their lines.
proof fn lemma_new_chain(
    t: LineageLog,
    d: StepGraph,
    e: EdgeId,
    st: Step,
    n: PushedStep,
    pp: StepId,
)
    requires
        requests_ok(t, d, e),
        parent(step_graph_push(d, st), StepId(d.steps.len()), e) == Some(pp),
    ensures
        pp.0 < d.steps.len(),
        line_ok(t.steps, d, e, pp),
        edge_chain(step_graph_push(d, st), e, StepId(d.steps.len())) == edge_chain(d, e, pp).push(
            StepId(d.steps.len()),
        ),
        forall|i: int|
            0 <= i < edge_chain(d, e, pp).len() ==> #[trigger] line(
                push_step(t, Some(pp), n).steps,
                edge_chain(d, e, pp)[i],
            ) == line(t.steps, edge_chain(d, e, pp)[i]),
        forall|i: int|
            0 <= i < edge_chain(d, e, pp).len() ==> (#[trigger] edge_chain(d, e, pp)[i]).0 < pp.0
                + 1,
{
    reveal(requests_ok);
    let d2 = step_graph_push(d, st);
    let s = StepId(d.steps.len());
    let t2 = push_step(t, Some(pp), n);
    lemma_chain_step(d2, e, s, pp);
    assert(d.steps.is_prefix_of(d2.steps));
    lemma_chain_extends(d, d2, e, pp);
    lemma_chain_rises(d, e, pp);
    let cp = edge_chain(d, e, pp);
    assert forall|i: int| 0 <= i < cp.len() implies (#[trigger] cp[i]).0 < pp.0 + 1 by {
        if i < cp.len() - 1 {
            assert(cp[i].0 < cp[cp.len() - 1].0);
        }
    }
    assert forall|i: int| 0 <= i < cp.len() implies #[trigger] line(t2.steps, cp[i]) == line(
        t.steps,
        cp[i],
    ) by {
        assert(cp[i].0 < pp.0 + 1);
    }
    assert(line_ok(t.steps, d, e, pp));
}

/// The new step's line holds what its chain took in.
proof fn lemma_new_took(t: LineageLog, d: StepGraph, e: EdgeId, st: Step, n: PushedStep)
    requires
        requests_ok(t, d, e),
        new_step_ok(t, parent(step_graph_push(d, st), StepId(d.steps.len()), e), n),
        n.took is Some,
    ensures
        held(
            push_step(t, parent(step_graph_push(d, st), StepId(d.steps.len()), e), n).steps,
            edge_chain(step_graph_push(d, st), e, StepId(d.steps.len())),
            n.took->0,
        ),
{
    reveal(requests_ok);
    let d2 = step_graph_push(d, st);
    let s = StepId(d.steps.len());
    let p = parent(d2, s, e);
    let t2 = push_step(t, p, n);
    let h = n.took->0;
    let c2 = edge_chain(d2, e, s);
    match p {
        Some(pp) => {
            lemma_new_chain(t, d, e, st, n, pp);
            let cp = edge_chain(d, e, pp);
            assert(held(t.steps, cp, h.drop_last()));
            assert forall|i: int| 0 <= i < c2.len() implies (#[trigger] line(t2.steps, c2[i])).token
                == Some(h[i]) by {
                if i < cp.len() {
                    assert(c2[i] == cp[i]);
                    assert(line(t.steps, cp[i]).token == Some(h.drop_last()[i]));
                }
            }
        },
        None => {
            lemma_chain_first(d2, e, s);
            assert(c2[0] == s);
        },
    }
}

/// A new client step's chain holds client steps of its request from its `base` on.
proof fn lemma_new_client(t: LineageLog, d: StepGraph, e: EdgeId, st: Step, n: PushedStep)
    requires
        requests_ok(t, d, e),
        line(
            push_step(t, parent(step_graph_push(d, st), StepId(d.steps.len()), e), n).steps,
            StepId(d.steps.len()),
        ).is_client(),
    ensures
        ({
            let t2 = push_step(t, parent(step_graph_push(d, st), StepId(d.steps.len()), e), n);
            let l = line(t2.steps, StepId(d.steps.len()));
            let c2 = edge_chain(step_graph_push(d, st), e, StepId(d.steps.len()));
            c2.contains(l.base) && forall|i: int|
                0 <= i < c2.len() && c2[i].0 >= l.base.0 ==> (#[trigger] line(
                    t2.steps,
                    c2[i],
                )).client_of(l.req->0)
        }),
{
    reveal(requests_ok);
    let d2 = step_graph_push(d, st);
    let s = StepId(d.steps.len());
    let p = parent(d2, s, e);
    let t2 = push_step(t, p, n);
    let l = line(t2.steps, s);
    let c2 = edge_chain(d2, e, s);
    lemma_chain_rises(d2, e, s);
    let own = match p {
        Some(pp) => line(t.steps, pp).client_of(n.req->0),
        None => false,
    };
    if own {
        let pp = p->0;
        lemma_new_chain(t, d, e, st, n, pp);
        let cp = edge_chain(d, e, pp);
        assert(l.base == line(t.steps, pp).base);
        let k = choose|k: int| 0 <= k < cp.len() && cp[k] == l.base;
        assert(c2[k] == l.base);
        assert forall|i: int| 0 <= i < c2.len() && c2[i].0 >= l.base.0 implies (#[trigger] line(
            t2.steps,
            c2[i],
        )).client_of(l.req->0) by {
            if i < cp.len() {
                assert(c2[i] == cp[i]);
            }
        }
    } else {
        assert(l.base == s);
        assert(c2[c2.len() - 1] == s);
        assert forall|i: int| 0 <= i < c2.len() && c2[i].0 >= l.base.0 implies (#[trigger] line(
            t2.steps,
            c2[i],
        )).client_of(l.req->0) by {
            if i < c2.len() - 1 {
                assert(c2[i].0 < c2[c2.len() - 1].0);
            }
        }
    }
}

/// Pushing a step whose line [`new_step_ok`] allows keeps the record right, for the step graph with
/// the step appended.
pub proof fn lemma_push(t: LineageLog, d: StepGraph, e: EdgeId, st: Step, n: PushedStep)
    requires
        requests_ok(t, d, e),
        new_step_ok(t, parent(step_graph_push(d, st), StepId(d.steps.len()), e), n),
    ensures
        requests_ok(
            push_step(t, parent(step_graph_push(d, st), StepId(d.steps.len()), e), n),
            step_graph_push(d, st),
            e,
        ),
{
    reveal(requests_ok);
    let d2 = step_graph_push(d, st);
    let s = StepId(d.steps.len());
    let p = parent(d2, s, e);
    let t2 = push_step(t, p, n);
    assert(d2.steps == d.steps.push(d2.steps.last()));
    assert forall|s2: StepId| s2.0 < d2.steps.len() implies #[trigger] line_ok(
        t2.steps,
        d2,
        e,
        s2,
    ) by {
        if s2.0 < d.steps.len() {
            lemma_old_line(t, d, d2, e, p, n, s2);
        } else {
            assert(s2 == s);
            if n.took is Some {
                lemma_new_took(t, d, e, st, n);
            }
            if line(t2.steps, s).is_client() {
                lemma_new_client(t, d, e, st, n);
            }
        }
    }
    assert forall|q: ReqId| #[trigger] t2.reqs.contains_key(q) implies req_ok(t2, q) by {
        if t.reqs.contains_key(q) && t2.reqs[q] == t.reqs[q] {
            assert(req_ok(t, q));
        }
    }
}

/// The record with the new steps `news` pushed in order. `step_graph_after` is the step graph with
/// them appended; it gives each new step's parent on the input edge.
// verus-lint: allow(no-new-open-spec): link's record is stated with it
pub open spec fn push_all(
    t: LineageLog,
    d2: StepGraph,
    e: EdgeId,
    news: Seq<PushedStep>,
) -> LineageLog
    decreases news.len(),
{
    if news.len() == 0 {
        t
    } else {
        let t1 = push_all(t, d2, e, news.drop_last());
        push_step(t1, parent(d2, StepId(t1.steps.len()), e), news.last())
    }
}

/// What linking must show of new step `j` of a link that appends `news` to `d`, giving
/// `step_graph_after`: its chain took in what its parent's chain took in, and then its own input
/// token. The parent is an old step, with its line in `t`, or an earlier new step.
// verus-lint: allow(no-new-open-spec): what linking shows of each new step, read by push_all
#[verifier::opaque]
pub open spec fn news_ok(
    t: LineageLog,
    d: StepGraph,
    d2: StepGraph,
    e: EdgeId,
    news: Seq<PushedStep>,
    j: int,
) -> bool {
    let n = news[j];
    n.took matches Some(h) ==> n.token matches Some(x) && h.len() >= 1 && h.last() == x
        && match parent(d2, StepId((d.steps.len() + j) as nat), e) {
        Some(p) => if p.0 < d.steps.len() {
            line(t.steps, p).took == Some(h.drop_last())
        } else {
            news[p.0 - d.steps.len()].took == Some(h.drop_last())
        },
        None => h.len() == 1,
    }
}

/// In a right record, a client step's own client steps begin at or before it.
pub proof fn lemma_client_base(t: LineageLog, d: StepGraph, e: EdgeId, s: StepId)
    requires
        requests_ok(t, d, e),
        s.0 < d.steps.len(),
        line(t.steps, s).is_client(),
    ensures
        line(t.steps, s).base.0 <= s.0,
{
    reveal(requests_ok);
    assert(line_ok(t.steps, d, e, s));
    let c = edge_chain(d, e, s);
    lemma_chain_rises(d, e, s);
    let i = choose|i: int| 0 <= i < c.len() && c[i] == line(t.steps, s).base;
    if i < c.len() - 1 {
        assert(c[i].0 < c[c.len() - 1].0);
    }
}

/// In a right record, every step of the input chain of a step whose line knows what its chain took
/// in holds an input token.
pub proof fn lemma_took_input_tokens(t: LineageLog, d: StepGraph, e: EdgeId, s: StepId)
    requires
        requests_ok(t, d, e),
        s.0 < d.steps.len(),
        line(t.steps, s).took is Some,
    ensures
        forall|i: int|
            0 <= i < edge_chain(d, e, s).len() ==> (#[trigger] line(
                t.steps,
                edge_chain(d, e, s)[i],
            )).token is Some,
{
    reveal(requests_ok);
    assert(line_ok(t.steps, d, e, s));
    let h = line(t.steps, s).took->Some_0;
    assert(held(t.steps, edge_chain(d, e, s), h));
}

/// In a right record, step `i` of the input chain of a step whose line knows what its chain took in
/// holds input token `i` of that.
pub proof fn lemma_took_input_token_at(t: LineageLog, d: StepGraph, e: EdgeId, s: StepId, i: int)
    requires
        requests_ok(t, d, e),
        s.0 < d.steps.len(),
        line(t.steps, s).took is Some,
        0 <= i < edge_chain(d, e, s).len(),
    ensures
        i < line(t.steps, s).took->Some_0.len(),
        line(t.steps, edge_chain(d, e, s)[i]).token == Some(line(t.steps, s).took->Some_0[i]),
{
    reveal(requests_ok);
    assert(line_ok(t.steps, d, e, s));
    assert(held(t.steps, edge_chain(d, e, s), line(t.steps, s).took->Some_0));
}

/// A right record has one line per step.
pub proof fn lemma_ok_len(t: LineageLog, d: StepGraph, e: EdgeId)
    requires
        requests_ok(t, d, e),
    ensures
        t.steps.len() == d.steps.len(),
{
    reveal(requests_ok);
}

/// The steps before the last of a link meet [`news_ok`] on their own.
proof fn lemma_news_rest(
    t: LineageLog,
    d: StepGraph,
    d2: StepGraph,
    e: EdgeId,
    news: Seq<PushedStep>,
)
    requires
        news.len() > 0,
        forall|j: int| 0 <= j < news.len() ==> #[trigger] news_ok(t, d, d2, e, news, j),
    ensures
        forall|j: int|
            0 <= j < news.len() - 1 ==> #[trigger] news_ok(t, d, d2, e, news.drop_last(), j),
{
    reveal(news_ok);
    let n0 = d.steps.len();
    let rest = news.drop_last();
    assert forall|j: int| 0 <= j < rest.len() implies #[trigger] news_ok(t, d, d2, e, rest, j) by {
        assert(news_ok(t, d, d2, e, news, j));
        assert(rest[j] == news[j]);
        if let Some(p) = parent(d2, StepId((n0 + j) as nat), e) {
            if p.0 >= n0 {
                assert(p.0 < n0 + j);
                assert(rest[p.0 - n0] == news[p.0 - n0]);
            }
        }
    }
}

/// Pushing the new steps of a link keeps the record right, for the step graph with them appended.
pub proof fn lemma_push_all(
    t: LineageLog,
    d: StepGraph,
    d2: StepGraph,
    e: EdgeId,
    news: Seq<PushedStep>,
)
    requires
        requests_ok(t, d, e),
        d.steps.is_prefix_of(d2.steps),
        d2.steps.len() >= d.steps.len() + news.len(),
        forall|j: int| 0 <= j < news.len() ==> #[trigger] news_ok(t, d, d2, e, news, j),
    ensures
        requests_ok(
            push_all(t, d2, e, news),
            StepGraph { steps: d2.steps.take((d.steps.len() + news.len()) as int), ..d2 },
            e,
        ),
        push_all(t, d2, e, news).steps.len() == d.steps.len() + news.len(),
        forall|i: int|
            0 <= i < d.steps.len() ==> #[trigger] push_all(t, d2, e, news).steps[i] == t.steps[i],
        forall|j: int|
            0 <= j < news.len() ==> (#[trigger] push_all(t, d2, e, news).steps[d.steps.len()
                + j]).took == news[j].took,
    decreases news.len(),
{
    reveal(news_ok);
    let n0 = d.steps.len();
    lemma_ok_len(t, d, e);
    if news.len() == 0 {
        // The record is read along one edge, so it does not matter which edge the groups of the
        // graph follow.
        let d0 = StepGraph { steps: d2.steps.take(n0 as int), ..d2 };
        assert(d0.steps =~= d.steps);
        assert forall|s: StepId| #[trigger] parent(d0, s, e) == parent(d, s, e) by {}
        learned::lemma_requests_same(t, d, d0, e);
    } else {
        let k = news.len() - 1;
        let rest = news.drop_last();
        lemma_news_rest(t, d, d2, e, news);
        lemma_push_all(t, d, d2, e, rest);
        let t1 = push_all(t, d2, e, rest);
        let d1 = StepGraph { steps: d2.steps.take((n0 + k) as int), ..d2 };
        let st = d2.steps[n0 + k];
        let s = StepId((n0 + k) as nat);
        let dn = StepGraph { steps: d1.steps.push(st), ..d1 };
        assert(dn.steps =~= d2.steps.take((n0 + k + 1) as int));
        assert(dn.steps[s.0 as int] == d2.steps[s.0 as int]);
        assert(parent(dn, s, e) == parent(d2, s, e));
        assert(t1.steps.len() == s.0);
        assert(news_ok(t, d, d2, e, news, k));
        match parent(d2, s, e) {
            Some(p) => {
                if p.0 < n0 {
                    assert(t1.steps[p.0 as int] == t.steps[p.0 as int]);
                } else {
                    assert(t1.steps[n0 + (p.0 - n0)].took == rest[p.0 - n0].took);
                }
            },
            None => {},
        }
        assert(dn == step_graph_push(d1, st));
        lemma_push(t1, d1, e, st, news.last());
        let t2 = push_all(t, d2, e, news);
        assert(t2 == push_step(t1, parent(dn, s, e), news.last()));
        assert forall|i: int| 0 <= i < n0 implies #[trigger] t2.steps[i] == t.steps[i] by {
            assert(t2.steps[i] == t1.steps[i]);
        }
        assert forall|j: int| 0 <= j < news.len() implies (#[trigger] t2.steps[n0 + j]).took
            == news[j].took by {
            if j < k {
                assert(t2.steps[n0 + j] == t1.steps[n0 + j]);
            }
        }
    }
}

/// What pushing the new steps of a link writes: one line for each new step, with its request, its
/// input token, whether it was fed, and the input tokens that its chain took in. The old lines stay
/// as they were, and every registered request keeps its input tokens.
pub proof fn lemma_push_all_lines(t: LineageLog, d2: StepGraph, e: EdgeId, news: Seq<PushedStep>)
    ensures
        push_all(t, d2, e, news).steps.len() == t.steps.len() + news.len(),
        forall|i: int|
            0 <= i < t.steps.len() ==> #[trigger] push_all(t, d2, e, news).steps[i] == t.steps[i],
        forall|j: int|
            0 <= j < news.len() ==> {
                let l = #[trigger] push_all(t, d2, e, news).steps[t.steps.len() + j];
                &&& l.req == news[j].req
                &&& l.token == news[j].token
                &&& l.fed == news[j].fed
                &&& l.took == news[j].took
                &&& l.value == news[j].value
            },
        forall|q: ReqId| #[trigger]
            push_all(t, d2, e, news).reqs.contains_key(q) == t.reqs.contains_key(q),
        forall|q: ReqId|
            t.reqs.contains_key(q) ==> (#[trigger] push_all(t, d2, e, news).reqs[q]).tokens
                == t.reqs[q].tokens && push_all(t, d2, e, news).reqs[q].input == t.reqs[q].input
                && push_all(t, d2, e, news).reqs[q].resolved_seed == t.reqs[q].resolved_seed
                && push_all(t, d2, e, news).reqs[q].aux_inputs == t.reqs[q].aux_inputs && push_all(
                t,
                d2,
                e,
                news,
            ).reqs[q].delivered == t.reqs[q].delivered,
    decreases news.len(),
{
    if news.len() > 0 {
        let rest = news.drop_last();
        lemma_push_all_lines(t, d2, e, rest);
        let t1 = push_all(t, d2, e, rest);
        let t2 = push_all(t, d2, e, news);
        assert forall|i: int| 0 <= i < t.steps.len() implies #[trigger] t2.steps[i]
            == t.steps[i] by {
            assert(t2.steps[i] == t1.steps[i]);
        }
        assert forall|j: int| 0 <= j < news.len() implies {
            let l = #[trigger] t2.steps[t.steps.len() + j];
            &&& l.req == news[j].req
            &&& l.token == news[j].token
            &&& l.fed == news[j].fed
            &&& l.took == news[j].took
            &&& l.value == news[j].value
        } by {
            if j < news.len() - 1 {
                assert(t2.steps[t.steps.len() + j] == t1.steps[t.steps.len() + j]);
                assert(rest[j] == news[j]);
            }
        }
        assert forall|q: ReqId| t.reqs.contains_key(q) implies (#[trigger] t2.reqs[q]).tokens
            == t.reqs[q].tokens && t2.reqs[q].input == t.reqs[q].input && t2.reqs[q].resolved_seed
            == t.reqs[q].resolved_seed && t2.reqs[q].aux_inputs == t.reqs[q].aux_inputs
            && t2.reqs[q].delivered == t.reqs[q].delivered by {
            assert(t1.reqs.contains_key(q));
        }
    }
}

/// New step `n` completes request `q`'s tokens `tokens`: a client step of `q` whose chain took in
/// exactly them.
// verus-lint: allow(no-new-open-spec): a named piece of what pushing does to a request, read by lineage
pub open spec fn completes_request_input(
    n: PushedStep,
    q: ReqId,
    tokens: Seq<TensorDataV>,
) -> bool {
    n.req == Some(q) && n.token is Some && !n.fed && n.took == Some(tokens)
}

/// Pushing steps keeps the line of registered request `q` if it has a last input step already, or
/// if no new step completes its input.
pub proof fn lemma_push_all_req(
    t: LineageLog,
    d2: StepGraph,
    e: EdgeId,
    news: Seq<PushedStep>,
    q: ReqId,
)
    requires
        t.reqs.contains_key(q),
    ensures
        t.reqs[q].last is Some ==> push_all(t, d2, e, news).reqs[q] == t.reqs[q],
        (forall|i: int|
            0 <= i < news.len() ==> !completes_request_input(
                #[trigger] news[i],
                q,
                t.reqs[q].tokens,
            )) ==> push_all(t, d2, e, news).reqs[q] == t.reqs[q],
    decreases news.len(),
{
    if news.len() > 0 {
        let rest = news.drop_last();
        lemma_push_all_req(t, d2, e, rest, q);
        lemma_push_all_lines(t, d2, e, rest);
        let t1 = push_all(t, d2, e, rest);
        assert(t1.reqs.contains_key(q));
        reveal(push_step);
        if forall|i: int|
            0 <= i < news.len() ==> !completes_request_input(
                #[trigger] news[i],
                q,
                t.reqs[q].tokens,
            ) {
            assert forall|i: int| 0 <= i < rest.len() implies !completes_request_input(
                #[trigger] rest[i],
                q,
                t.reqs[q].tokens,
            ) by {
                assert(rest[i] == news[i]);
            }
            assert(!completes_request_input(news[news.len() - 1], q, t.reqs[q].tokens));
        }
    }
}

/// If only the last of the steps pushed completes registered request `q`'s input, and `q` has no
/// last input step yet, that step becomes its last input step.
pub proof fn lemma_push_all_end(
    t: LineageLog,
    d2: StepGraph,
    e: EdgeId,
    news: Seq<PushedStep>,
    q: ReqId,
)
    requires
        t.reqs.contains_key(q),
        t.reqs[q].last is None,
        news.len() > 0,
        forall|i: int|
            0 <= i < news.len() - 1 ==> !completes_request_input(
                #[trigger] news[i],
                q,
                t.reqs[q].tokens,
            ),
        completes_request_input(news.last(), q, t.reqs[q].tokens),
    ensures
        push_all(t, d2, e, news).reqs[q].last == Some(
            StepId((t.steps.len() + news.len() - 1) as nat),
        ),
{
    let rest = news.drop_last();
    assert forall|i: int| 0 <= i < rest.len() implies !completes_request_input(
        #[trigger] rest[i],
        q,
        t.reqs[q].tokens,
    ) by {
        assert(rest[i] == news[i]);
    }
    lemma_push_all_req(t, d2, e, rest, q);
    lemma_push_all_lines(t, d2, e, rest);
    reveal(push_step);
}

// ---------------------------------------------------------------- From the record to the request
// map
/// The run holds input tokens at exactly the steps whose lines hold one, each the token of the
/// line's key, and the engine fed exactly those that the lines say were fed. The runner's
/// obligation.
// verus-lint: allow(no-new-open-spec): the runner's obligation, stated for the request map
#[verifier::opaque]
pub open spec fn run_matches_log_inputs(r: Run, l: LinksV, cx: CodecEnv, t: LineageLog) -> bool {
    forall|s: StepId|
        s.0 < t.steps.len() ==> {
            &&& #[trigger] takes_input_token(r, l, s) == (line(t.steps, s).token is Some)
            &&& line(t.steps, s).token is Some ==> held_step_input(
                value_links(l),
                line(t.steps, s),
            ).meaning(cx) == Some(r.ingress[input_value(l, s)])
            &&& r.engine_fed.contains(input_value(l, s)) == line(t.steps, s).fed
        }
}

/// What the run holds at step `s`, from `run_matches_log_inputs`.
pub proof fn lemma_agrees_at(r: Run, l: LinksV, cx: CodecEnv, t: LineageLog, s: StepId)
    requires
        run_matches_log_inputs(r, l, cx, t),
        s.0 < t.steps.len(),
    ensures
        takes_input_token(r, l, s) == (line(t.steps, s).token is Some),
        line(t.steps, s).token is Some ==> held_step_input(
            value_links(l),
            line(t.steps, s),
        ).meaning(cx) == Some(r.ingress[input_value(l, s)]),
        // A fed input token is itself, and without a kind of value so is every input token.
        l.aux_input_kinds.len() == 0 || line(t.steps, s).fed ==> (line(
            t.steps,
            s,
        ).token matches Some(x) ==> x.meaning(cx) == Some(r.ingress[input_value(l, s)])),
        r.engine_fed.contains(input_value(l, s)) == line(t.steps, s).fed,
{
    reveal(run_matches_log_inputs);
    assert(takes_input_token(r, l, s) == (line(t.steps, s).token is Some));
    if l.aux_input_kinds.len() == 0 {
        if let Some(x) = line(t.steps, s).token {
            lemma_token_of_key_none(value_links(l), x);
        }
    }
}

/// Request `q`'s own steps in the record, when its last input step is `l`: its steps on `l`'s chain
/// from where its own client steps begin, and its steps off that chain that hold no input token of
/// a client (what it generated or refined). A client step of `q` off the chain (an input that it
/// linked twice and left) is no step of the table.
// verus-lint: allow(no-new-open-spec): the session's request map names a request's own steps with it
pub open spec fn own_steps_of(t: LineageLog, d: StepGraph, e: EdgeId, q: ReqId, l: StepId) -> ISet<
    StepId,
> {
    ISet::new(
        |s: StepId|
            s.0 < t.steps.len() && line(t.steps, s).req == Some(q) && if edge_chain(
                d,
                e,
                l,
            ).contains(s) {
                s.0 >= line(t.steps, l).base.0
            } else {
                !line(t.steps, s).is_client()
            },
    )
}

/// `f` may be request `q`'s first output step. It is at the first-output stage. If the links say
/// that the first output step takes in the last input token, it is `q`'s last input step `l`.
/// Otherwise it is a step of `q` that took in no input token, follows `l` on the input edge and
/// follows no step on the edges between and inside records.
// verus-lint: allow(no-new-open-spec): the session's request map names a first output step with it
pub open spec fn first_out_ok(
    t: LineageLog,
    d: StepGraph,
    lk: LinksV,
    q: ReqId,
    l: StepId,
    f: StepId,
) -> bool {
    &&& f.0 < t.steps.len() && d.steps[f.0 as int].stage == lk.first_stage
    &&& if lk.input_first {
        f == l
    } else {
        &&& line(t.steps, f).req == Some(q) && line(t.steps, f).token is None
        &&& parent(d, f, lk.input_edge) == Some(l) && parent(d, f, lk.across) is None && parent(
            d,
            f,
            lk.within,
        ) is None
    }
}

/// Every request of the table is registered, with the table's input, and has its last input step.
/// The table names the place of that step's `base` on its chain, a first output step that
/// [`first_out_ok`] allows, and [`own_steps_of`]. (That the table's input and resolved seed are
/// what admission accepted is the admission premise.)
// verus-lint: allow(no-new-open-spec): the session's request map is stated against the record with it
#[verifier::opaque]
pub open spec fn map_agrees(w: Served, l: LinksV, t: LineageLog) -> bool {
    forall|q: ReqId| #[trigger] w.m.contains_key(q) ==> entry_agrees(w, l, t, q, w.m[q])
}

/// `spec` agrees with what the record says of request `q`.
// verus-lint: allow(no-new-open-spec): a named piece of map_agrees
#[verifier::opaque]
pub open spec fn entry_agrees(
    w: Served,
    l: LinksV,
    t: LineageLog,
    q: ReqId,
    spec: ReqSpec,
) -> bool {
    let last = t.reqs[q].last->0;
    let c = edge_chain(w.r.step_graph, l.input_edge, last);
    &&& t.reqs.contains_key(q)
    &&& t.reqs[q].last is Some
    &&& spec.input == t.reqs[q].input
    &&& spec.resolved_seed == t.reqs[q].resolved_seed
    &&& spec.base < c.len() && c[spec.base as int] == line(t.steps, last).base
    &&& first_out_ok(t, w.r.step_graph, l, q, last, StepId(spec.first_out))
    &&& spec.own == own_steps_of(t, w.r.step_graph, l.input_edge, q, last)
}

// ---------------------------------------------------------------- What lineage keeps over the step
// graph
/// What lineage reads of the rule's links: the edges and the stages with which its step graph is
/// stated.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "only proofs read it"))]
pub ghost struct StepGraphLinks {
    /// The edge between records.
    pub across: EdgeId,
    /// The edge inside a record.
    pub within: EdgeId,
    /// The edge between input steps.
    pub input_edge: EdgeId,
    /// The first output step takes in the last input token.
    pub input_first: bool,
    /// The stage of an input step before the first output step.
    pub input_stage: StageId,
    /// The stage of the first output step.
    pub first_stage: StageId,
    /// The stage of a step that goes on from an output.
    pub stage: StageId,
    /// Such a step takes the output in as its input token.
    pub fed: bool,
    /// The edge to the load step.
    pub load_edge: EdgeId,
    /// The stage of the load step.
    pub load_stage: StageId,
    /// The edge over which a step may read its token on the GPU.
    pub feed: Option<EdgeId>,
    /// The kinds of auxiliary input of requests.
    pub values: Seq<ValueLink>,
}

/// The part of `l` that lineage reads.
pub closed spec fn step_graph_links(l: LinksV) -> StepGraphLinks {
    StepGraphLinks {
        across: l.across,
        within: l.within,
        input_edge: l.input_edge,
        input_first: l.input_first,
        input_stage: l.input_stage,
        first_stage: l.first_stage,
        stage: l.stage,
        fed: l.fed,
        load_edge: l.load_edge,
        load_stage: l.load_stage,
        feed: match l.feed {
            Some(f) => Some(f.edge),
            None => None,
        },
        values: value_links(l),
    }
}

/// The step whose output step `s` takes in on the GPU, if it does: its parent on the feed edge.
// verus-lint: allow(no-new-open-spec): one lookup
pub open spec fn step_graph_feed_parent(d: StepGraph, l: StepGraphLinks, s: StepId) -> Option<
    StepId,
> {
    match l.feed {
        Some(e) => parent(d, s, e),
        None => None,
    }
}

/// Each field of [`step_graph_links`] is the one of `l`.
pub proof fn lemma_step_graph_links(l: LinksV)
    ensures
        ({
            let d = step_graph_links(l);
            &&& d.across == l.across && d.within == l.within && d.input_edge == l.input_edge
                && d.load_edge == l.load_edge
            &&& d.input_stage == l.input_stage && d.first_stage == l.first_stage && d.stage
                == l.stage && d.load_stage == l.load_stage
            &&& d.input_first == l.input_first && d.fed == l.fed
            &&& d.feed == match l.feed {
                Some(f) => Some(f.edge),
                None => None,
            }
            &&& d.values == value_links(l)
        }),
{
}

/// `token_stage` over [`StepGraphLinks`]: a stage at which a step takes in an input token.
// verus-lint: allow(no-new-open-spec): a named piece of record_step_graph_ok
pub open spec fn step_graph_row_stage(l: StepGraphLinks, st: StageId) -> bool {
    st == l.input_stage || (l.input_first && st == l.first_stage) || (l.fed && st == l.stage)
}

/// Step `p` is a load step as the record knows it: of the load stage, and holding no input token.
// verus-lint: allow(no-new-open-spec): a named piece of record_step_graph_ok
pub open spec fn is_load_step_in_log(
    d: StepGraph,
    l: StepGraphLinks,
    t: LineageLog,
    p: StepId,
) -> bool {
    p.0 < t.steps.len() && p.0 < d.steps.len() && d.steps[p.0 as int].stage == l.load_stage && line(
        t.steps,
        p,
    ).token is None
}

/// Parent `p` on edge `e` holds a value, and `e` is the edge of its kind.
// verus-lint: allow(no-new-open-spec): a named piece of record_step_graph_ok
pub open spec fn holds_value_for_edge(
    l: StepGraphLinks,
    t: LineageLog,
    e: EdgeId,
    p: StepId,
) -> bool {
    p.0 < t.steps.len() && (line(t.steps, p).value matches Some(v) && v.kind < l.values.len()
        && l.values[v.kind as int].edge == e)
}

/// Every parent of step `s`, on any edge, is in `inside`, or is a load step on the load edge, or
/// holds a value on the edge of its kind. Padding steps are not among them, since lineage makes
/// none.
#[verifier::opaque]
pub open spec fn step_graph_parents_in(
    d: StepGraph,
    l: StepGraphLinks,
    t: LineageLog,
    s: StepId,
    inside: spec_fn(StepId) -> bool,
) -> bool {
    forall|e: EdgeId| #[trigger]
        parent(d, s, e) matches Some(p) ==> inside(p) || e == l.load_edge && is_load_step_in_log(
            d,
            l,
            t,
            p,
        ) || holds_value_for_edge(l, t, e, p)
}

/// `parents_stay` over the step graph: the parents of an own step are own steps or steps of the
/// chain `c`, and the parents of a step of `c` are steps of `c`. Either may also have a load step
/// on the load edge, and on the edge of a kind of value a step that holds one.
#[verifier::opaque]
pub open spec fn step_graph_parents_stay(
    d: StepGraph,
    l: StepGraphLinks,
    t: LineageLog,
    c: Seq<StepId>,
    own: ISet<StepId>,
) -> bool {
    &&& forall|s: StepId| #[trigger]
        own.contains(s) ==> step_graph_parents_in(
            d,
            l,
            t,
            s,
            |p: StepId| own.contains(p) || c.contains(p),
        )
    &&& forall|i: int|
        0 <= i < c.len() ==> step_graph_parents_in(
            d,
            l,
            t,
            #[trigger] c[i],
            |p: StepId| c.contains(p),
        )
}

/// `reads_own` over the step graph: an own step `s` of a stage that may read an output has its
/// parents on `across` and on `within` among the own steps; and the step whose output an own step
/// takes in on the GPU is an own step.
// verus-lint: allow(no-new-open-spec): a named piece of record_step_graph_ok
pub open spec fn step_graph_reads_own(
    d: StepGraph,
    l: StepGraphLinks,
    own: ISet<StepId>,
    s: StepId,
) -> bool {
    let st = d.steps[s.0 as int].stage;
    &&& st != l.input_stage && !(l.input_first && st == l.first_stage) ==> {
        &&& parent(d, s, l.across) matches Some(p) ==> own.contains(p)
        &&& parent(d, s, l.within) matches Some(p) ==> own.contains(p)
    }
    &&& step_graph_feed_parent(d, l, s) matches Some(p) ==> own.contains(p)
}

/// Step `s` of a chain is of a stage that takes in an input token and is not the load stage.
// verus-lint: allow(no-new-open-spec): a named piece of record_step_graph_ok
pub open spec fn chain_stage_ok(d: StepGraph, l: StepGraphLinks, s: StepId) -> bool {
    s.0 < d.steps.len() && step_graph_row_stage(l, d.steps[s.0 as int].stage)
        && d.steps[s.0 as int].stage != l.load_stage
}

/// **What lineage keeps over the step graph `d` and the links `l`**, for each registered request
/// with a last input step: [`step_graph_req_ok`]. It names no deployment and no padding, so lineage
/// can keep it in its invariant.
// verus-lint: allow(no-new-open-spec): what lineage keeps over the step graph, read by the request map
#[verifier::opaque]
pub open spec fn record_step_graph_ok(d: StepGraph, l: StepGraphLinks, t: LineageLog) -> bool {
    forall|q: ReqId| #[trigger]
        t.reqs.contains_key(q) && t.reqs[q].last is Some ==> step_graph_req_ok(
            d,
            l,
            t,
            q,
            t.reqs[q].last->0,
        )
}

/// What lineage keeps of request `q` with last input step `last`: where the parents of its steps
/// are ([`step_graph_parents_stay`]); its chain's steps are of a stage that takes in an input token
/// and not the load stage, and none of them took its token in on the GPU, so the input tokens of
/// each one's chain are known; its own steps are not of the load stage; every own step reads back
/// only own steps ([`step_graph_reads_own`]); and its own steps on the chain, but a first output
/// step that is `last` itself, are of the input stage.
// verus-lint: allow(no-new-open-spec): a named piece of record_step_graph_ok
#[verifier::opaque]
pub open spec fn step_graph_req_ok(
    d: StepGraph,
    l: StepGraphLinks,
    t: LineageLog,
    q: ReqId,
    last: StepId,
) -> bool {
    let c = edge_chain(d, l.input_edge, last);
    let own = own_steps_of(t, d, l.input_edge, q, last);
    &&& step_graph_parents_stay(d, l, t, c, own)
    &&& forall|i: int| 0 <= i < c.len() ==> chain_stage_ok(d, l, #[trigger] c[i])
    &&& forall|i: int|
        0 <= i < c.len() ==> step_graph_feed_parent(d, l, #[trigger] c[i]) is None && line(
            t.steps,
            c[i],
        ).took is Some
    &&& forall|s: StepId| #[trigger] own.contains(s) ==> d.steps[s.0 as int].stage != l.load_stage
    &&& forall|s: StepId| #[trigger] own.contains(s) ==> step_graph_reads_own(d, l, own, s)
    &&& forall|i: int|
        0 <= i < c.len() && own.contains(#[trigger] c[i]) && !(l.input_first && c[i] == last)
            ==> d.steps[c[i].0 as int].stage == l.input_stage
}

} // verus!
