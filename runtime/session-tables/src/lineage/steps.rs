//! Lineage keeps `step_ok` of every step ([`steps_wf`]), so the record keeps `record_step_graph_ok`
//! ([`Lineage::lemma_record_step_graph`]). Registering keeps it of every old step; each link shows
//! it of its new steps.
#[cfg(verus_keep_ghost)]
use super::requests::step_graph::*;
#[cfg(verus_keep_ghost)]
use super::requests::record_below::*;
#[cfg(verus_keep_ghost)]
use super::requests::*;
#[cfg(verus_keep_ghost)]
use super::*;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::ReqId;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{parent, EdgeId, StageId, StepGraph, StepId};
use super::Lineage;
use vstd::prelude::*;

pub(super) mod value;

verus! {

/// The session's schema as the record's step graph facts read it: its edges by id, its stages, and
/// the load step's edge and stage.
// verus-lint: allow(no-new-open-spec): the request map matches it against the deployment's links (step_graph_links)
#[verifier::opaque]
pub open spec fn schema_links(g: StepSchema) -> StepGraphLinks {
    StepGraphLinks {
        across: edge(g, g.rule.across as int),
        within: edge(g, g.rule.within as int),
        input_edge: edge(g, g.input as int),
        input_first: g.rule.input_first,
        input_stage: StageId(g.rule.input_stage as nat),
        first_stage: StageId(g.rule.first_stage as nat),
        stage: StageId(g.rule.stage as nat),
        fed: g.rule.fed,
        load_edge: EdgeId(g.load_edge as nat),
        load_stage: StageId(g.load_stage as nat),
        feed: match g.rule.feed {
            Some(f) => Some(edge(g, f.at as int)),
            None => None,
        },
        values: g.links(),
    }
}

/// `st` is the stage of a kind of value.
// verus-lint: allow(no-new-open-spec): the case of steps_asked
// verus-lint: allow(closed-by-default-owed): heavy, and each proof that uses it reads its body
pub open spec fn is_value_stage(l: StepGraphLinks, st: StageId) -> bool {
    exists|k: int| 0 <= k < l.values.len() && (#[trigger] l.values[k]).stage == st
}

/// Every step but the load step is of a registered request, or stands at the stage of a kind of
/// value, and then it holds a value and is of none.
#[verifier::opaque]
// verus-lint: allow(no-new-open-spec): the leaves a step takes in are its request's; the session reads it
pub open spec fn steps_asked(t: LineageLog, d: StepGraph, l: StepGraphLinks) -> bool {
    forall|s: StepId|
        s.0 < d.steps.len() && d.steps[s.0 as int].stage != l.load_stage ==> step_asked(
            t,
            #[trigger] line(t.steps, s),
            is_value_stage(l, d.steps[s.0 as int].stage),
        )
}

/// The line `ln` is that of a step that holds a value (`holds`), or of a registered request.
// verus-lint: allow(no-new-open-spec): the clause of steps_asked
pub open spec fn step_asked(t: LineageLog, ln: StepLine, holds: bool) -> bool {
    if holds {
        ln.req is None && ln.value is Some
    } else {
        ln.req is Some && t.reqs.contains_key(ln.req->0)
    }
}

/// The stage of a kind of value is none of the other stages of the rule, nor the load stage.
proof fn lemma_kind_stages(g: StepSchema)
    requires
        schema_ok(g),
    ensures
        schema_links(g).load_stage == StageId(g.load_stage as nat),
        !is_value_stage(schema_links(g), schema_links(g).stage) && !is_value_stage(
            schema_links(g),
            schema_links(g).first_stage,
        ),
        !is_value_stage(schema_links(g), schema_links(g).input_stage) && !is_value_stage(
            schema_links(g),
            schema_links(g).load_stage,
        ),
{
    reveal(schema_links);
    reveal(value_edges_ok);
    let l = schema_links(g);
    assert forall|k: int| 0 <= k < l.values.len() implies (#[trigger] l.values[k]).stage != l.stage
        && l.values[k].stage != l.first_stage && l.values[k].stage != l.input_stage
        && l.values[k].stage != l.load_stage by {
        assert(kind_apart(g, g.values@[k]));
    }
}

/// **Every step of the step graph meets `step_ok`**. The load step's line holds no input token, and
/// every other line names a request or holds a value. The id of every registered request is below
/// `next`, the smallest id with which a request may still register.
#[verifier::opaque]
pub(super) closed spec fn steps_wf(d: StepGraph, g: StepSchema, t: LineageLog, next: u64) -> bool {
    &&& steps_ok(d, schema_links(g), t)
    &&& t.steps.len() > 0 && t.steps[0].token is None
    &&& forall|i: int|
        1 <= i < t.steps.len() ==> (#[trigger] t.steps[i]).req is Some || t.steps[i].value is Some
    &&& forall|q: ReqId| #[trigger] t.reqs.contains_key(q) ==> q.0 < next
    &&& last_input_is_first_output(d, g, t)
}

/// When the first output step takes in the last input token, a request's last input step is of the
/// first-output stage.
pub(super) closed spec fn last_input_is_first_output(
    d: StepGraph,
    g: StepSchema,
    t: LineageLog,
) -> bool {
    forall|q: ReqId| #[trigger]
        t.reqs.contains_key(q) && t.reqs[q].last is Some && g.rule.input_first
            ==> t.reqs[q].last->Some_0.0 < d.steps.len()
            && d.steps[t.reqs[q].last->Some_0.0 as int].stage == StageId(g.rule.first_stage as nat)
}

/// [`last_input_is_first_output`] reads the steps' stages alone.
pub(super) proof fn lemma_last_first_same(d: StepGraph, d2: StepGraph, g: StepSchema, t: LineageLog)
    requires
        last_input_is_first_output(d, g, t),
        d2.steps.len() == d.steps.len(),
        forall|x: int|
            0 <= x < d2.steps.len() ==> (#[trigger] d.steps[x]).stage == d2.steps[x].stage,
    ensures
        last_input_is_first_output(d2, g, t),
{
    assert forall|q: ReqId| #[trigger]
        t.reqs.contains_key(q) && t.reqs[q].last is Some
            && g.rule.input_first implies t.reqs[q].last->Some_0.0 < d2.steps.len()
        && d2.steps[t.reqs[q].last->Some_0.0 as int].stage == StageId(
        g.rule.first_stage as nat,
    ) by {
        assert(d.steps[t.reqs[q].last->Some_0.0 as int].stage
            == d2.steps[t.reqs[q].last->Some_0.0 as int].stage);
    }
}

/// A new session: the load step alone, which is of no request and holds no input token.
pub(super) proof fn lemma_steps_open(g: StepSchema)
    ensures
        steps_wf(load_step_graph(g), g, first_record(), 0),
{
    reveal(schema_links);
    reveal(steps_wf);
    reveal(steps_ok);
    let d = load_step_graph(g);
    reveal(known_input_tokens_ok);
    assert forall|s: StepId| s.0 < d.steps.len() implies #[trigger] step_ok(
        d,
        schema_links(g),
        first_record(),
        s,
    ) by {
        reveal(step_ok);
    }
}

/// Registering a request whose id is not below `next`, with line `rl`, keeps [`steps_wf`], with the
/// next id above it.
pub(super) proof fn lemma_steps_register(
    d: StepGraph,
    g: StepSchema,
    t: LineageLog,
    next: u64,
    q: ReqId,
    rl: ReqLine,
)
    requires
        steps_wf(d, g, t, next),
        t.steps.len() == d.steps.len(),
        next <= q.0 < u64::MAX,
    ensures
        steps_wf(
            d,
            g,
            register_req(t, q, rl.tokens, rl.input, rl.resolved_seed, rl.aux_inputs, rl.delivered),
            (q.0 + 1) as u64,
        ),
{
    reveal(steps_wf);
    lemma_register_steps(d, schema_links(g), t, q, rl);
    let t2 = register_req(t, q, rl.tokens, rl.input, rl.resolved_seed, rl.aux_inputs, rl.delivered);
    assert forall|q2: ReqId| #[trigger]
        t2.reqs.contains_key(q2) && t2.reqs[q2].last is Some
            && g.rule.input_first implies t2.reqs[q2].last->Some_0.0 < d.steps.len()
        && d.steps[t2.reqs[q2].last->Some_0.0 as int].stage == StageId(
        g.rule.first_stage as nat,
    ) by {
        assert(q2 != q);
        assert(t2.reqs[q2] == t.reqs[q2]);
    }
}

/// [`steps_wf`] stays true when the record `t2` is `t` except for the input token of step `s`,
/// which is not the load step, and what is known of its chain, when `step_graph_after` has the
/// stages of `d`, and when every step meets `step_ok`.
pub(super) proof fn lemma_steps_learned(
    d: StepGraph,
    d2: StepGraph,
    g: StepSchema,
    t: LineageLog,
    t2: LineageLog,
    next: u64,
    s: StepId,
)
    requires
        steps_wf(d, g, t, next),
        steps_ok(d2, schema_links(g), t2),
        d2.steps.len() == d.steps.len() && t2.steps.len() == t.steps.len() && t2.reqs == t.reqs,
        forall|x: int|
            0 <= x < d2.steps.len() ==> (#[trigger] d.steps[x]).stage == d2.steps[x].stage,
        s.0 < t.steps.len() && line(t.steps, s).token is Some && line(t2.steps, s).req == line(
            t.steps,
            s,
        ).req && line(t2.steps, s).value == line(t.steps, s).value,
        forall|x: StepId|
            x != s && x.0 < t.steps.len() ==> #[trigger] line(t2.steps, x) == line(t.steps, x),
    ensures
        steps_wf(d2, g, t2, next),
{
    reveal(steps_wf);
    assert(line(t2.steps, StepId(0)) == line(t.steps, StepId(0)));
    assert forall|i: int| 1 <= i < t2.steps.len() implies (#[trigger] t2.steps[i]).req is Some
        || t2.steps[i].value is Some by {
        let x = StepId(i as nat);
        assert(t.steps[i].req is Some || t.steps[i].value is Some);
        assert(x != s ==> line(t2.steps, x) == line(t.steps, x));
        assert(t2.steps[i] == line(t2.steps, x) && t.steps[i] == line(t.steps, x));
        if x == s {
            assert(t2.steps[i].req == t.steps[i].req && t2.steps[i].value == t.steps[i].value);
        }
    }
    lemma_last_first_same(d, d2, g, t);
}

/// What [`steps_wf`] says of the load step's line and of request ids.
pub(super) proof fn lemma_steps_kept_parts(d: StepGraph, g: StepSchema, t: LineageLog, next: u64)
    requires
        steps_wf(d, g, t, next),
    ensures
        steps_ok(d, schema_links(g), t),
        t.steps.len() > 0 && t.steps[0].token is None,
        forall|i: int|
            1 <= i < t.steps.len() ==> (#[trigger] t.steps[i]).req is Some
                || t.steps[i].value is Some,
        forall|q: ReqId| #[trigger] t.reqs.contains_key(q) ==> q.0 < next,
        last_input_is_first_output(d, g, t),
{
    reveal(steps_wf);
}

impl Lineage {
    /// Every registered request has an id below the next one, so a request that registers is a new
    /// one.
    pub proof fn lemma_ids_below(&self)
        requires
            self.inv(),
        ensures
            forall|q: ReqId| #[trigger]
                self.requests().reqs.contains_key(q) ==> q.0 < self.next_req(),
    {
        self.lemma_kept();
    }

    /// **Every step but the load step is of a registered request**, or holds a value at the stage
    /// of its kind, which is no stage of the rule's other steps.
    pub proof fn lemma_steps_asked(&self)
        requires
            self.inv(),
        ensures
            steps_asked(self.requests(), self.step_graph(), schema_links(self.schema())),
            schema_links(self.schema()).load_stage == StageId(self.schema().load_stage as nat),
            !is_value_stage(schema_links(self.schema()), schema_links(self.schema()).stage)
                && !is_value_stage(
                schema_links(self.schema()),
                schema_links(self.schema()).first_stage,
            ),
            !is_value_stage(schema_links(self.schema()), schema_links(self.schema()).input_stage)
                && !is_value_stage(
                schema_links(self.schema()),
                schema_links(self.schema()).load_stage,
            ),
    {
        lemma_kind_stages(self.schema());
        self.lemma_given();
        reveal(steps_asked);
        reveal(steps_ok);
        reveal(step_ok);
        let (d, t) = (self.step_graph@, self.known_requests@);
        self.lemma_kept();
        lemma_record_len(self.slots@, t, d, self.schema);
        let a = self.requests();
        let l = schema_links(self.schema);
        assert forall|s: StepId|
            s.0 < d.steps.len() && d.steps[s.0 as int].stage != l.load_stage implies step_asked(
            a,
            #[trigger] line(a.steps, s),
            is_value_stage(l, d.steps[s.0 as int].stage),
        ) by {
            assert(line_like(line(a.steps, s), line(t.steps, s), self.learned().contains(s)));
            assert(s.0 >= 1);
            assert(t.steps[s.0 as int].req is Some || t.steps[s.0 as int].value is Some);
            assert(step_ok(self.seen(), schema_links(self.schema), t, s));
            self.lemma_values();
            lemma_values_at(d, schema_links(self.schema), t, s);
            reveal(holds_alone);
            reveal(values_right);
            reveal(values_linked);
            if let Some(v) = line(t.steps, s).value {
                assert(l.values[v.kind as int].stage == d.steps[s.0 as int].stage);
            }
        }
    }

    /// **The record keeps `record_step_graph_ok`** over the step graph as the host has read it,
    /// with the links of the session's schema.
    pub proof fn lemma_record_step_graph(&self)
        requires
            self.inv(),
        ensures
            record_step_graph_ok(self.seen(), schema_links(self.schema()), self.known_requests()),
    {
        self.lemma_kept();
        self.lemma_seen_requests();
        lemma_step_graph_from_steps(self.seen(), schema_links(self.schema), self.known_requests@);
    }

    /// **The record cut to its first `n` steps keeps `record_step_graph_ok`** over the step graph
    /// cut there: for the request map of a run cut after a record, whose step graph is a prefix of
    /// the session's. Both as the host has read them.
    pub proof fn lemma_record_step_graph_upto(&self, n: nat)
        requires
            self.inv(),
            n <= self.step_graph().steps.len(),
        ensures
            requests_ok(
                record_below(self.known_requests(), n),
                step_graph_upto(self.seen(), n),
                schema_links(self.schema()).input_edge,
            ),
            record_step_graph_ok(
                step_graph_upto(self.seen(), n),
                schema_links(self.schema()),
                record_below(self.known_requests(), n),
            ),
    {
        self.lemma_kept();
        self.lemma_seen_requests();
        lemma_record_ok_below(self.seen(), schema_links(self.schema), self.known_requests@, n);
    }

    /// A key of new step `j`'s parents on the first `k` edges is the id of one of them.
    proof fn lemma_parent_key(&self, l: StepsToLink, j: int, k: nat, e: EdgeId)
        requires
            shape_ok(self.schema(), l),
            k <= l.parents@.len(),
            self.parents_after(l, j, k).contains_key(e),
        ensures
            exists|kk: int| 0 <= kk < k && e == edge(self.schema(), kk),
        decreases k,
    {
        Lineage::lemma_shape(self.schema(), l);
        let rest = self.parents_after(l, j, (k - 1) as nat);
        let ek = EdgeId(l.parents@[k - 1].0 as nat);
        assert(ek == edge(self.schema(), k - 1));
        if e != ek {
            self.lemma_parent_key(l, j, (k - 1) as nat, e);
        }
    }

    /// New step `j`'s parent on edge `e`: the load step on the load edge, or its parent on one of
    /// the graph's edges.
    pub(super) proof fn lemma_new_parent_edge(&self, l: StepsToLink, j: int, e: EdgeId)
        requires
            self.inv(),
            self.live_ok(l),
            shape_ok(self.schema(), l),
            0 <= j < new_steps(self.schema(), l),
            parent(
                self.step_graph_after(l),
                StepId((self.step_graph().steps.len() + j) as nat),
                e,
            ) is Some,
        ensures
            e == EdgeId(self.schema().load_edge as nat) && parent(
                self.step_graph_after(l),
                StepId((self.step_graph().steps.len() + j) as nat),
                e,
            ) == Some(StepId(0)) || is_value_kind_edge(self.schema(), e) || exists|kk: int|
                0 <= kk < l.parents@.len() && e == edge(self.schema(), kk),
    {
        self.lemma_step_graph_after_at(l, j);
        lemma_load_no_value(self.schema());
        if e != EdgeId(self.schema().load_edge as nat) && !is_value_kind_edge(self.schema(), e) {
            self.lemma_parent_key(l, j, l.parents@.len(), e);
        }
    }

    /// The load step after `l`, as the record reads it, and its edge is none of the graph's.
    proof fn lemma_load_line(&self, l: StepsToLink)
        requires
            self.inv(),
            self.live_ok(l),
            shape_ok(self.schema(), l),
        ensures
            ({
                let lk = schema_links(self.schema());
                &&& is_load_step_in_log(
                    self.step_graph_after(l),
                    lk,
                    self.record_after(l),
                    StepId(0),
                )
                &&& lk.load_edge != lk.across && lk.load_edge != lk.within && lk.feed != Some(
                    lk.load_edge,
                )
            }),
    {
        reveal(schema_links);
        let g = self.schema();
        let t = self.known_requests@;
        Lineage::lemma_schema_parts(g);
        lemma_input_edge(g);
        self.lemma_kept();
        self.lemma_load(StepId(0));
        Lineage::lemma_shape(g, l);
        self.lemma_step_graph_after_at(l, 0);
        lemma_record_len(self.slots@, t, self.step_graph@, g);
        lemma_push_all_lines(t, self.step_graph_after(l), input_edge(g)->Some_0, self.news(l));
        assert(self.record_after(l).steps[0] == t.steps[0]);
        assert(g.edges@[g.rule.across as int].id != g.load_edge);
        assert(g.edges@[g.rule.within as int].id != g.load_edge);
        if let Some(f) = g.rule.feed {
            assert(g.edges@[f.at as int].id != g.load_edge);
        }
    }

    /// What the record and the step graph after `l` say of new step `j`: its line is the new line,
    /// its stage is `stage_after`, and the request it works for is registered, with the same line
    /// as before unless `j` is its new last input step.
    pub(super) proof fn lemma_new_line_at(&self, l: StepsToLink, j: int)
        requires
            self.inv(),
            self.live_ok(l),
            shape_ok(self.schema(), l),
            self.inputs_continue_request(l),
            0 <= j < new_steps(self.schema(), l),
        ensures
            ({
                let t = self.known_requests@;
                let t2 = self.record_after(l);
                let s = StepId((self.step_graph().steps.len() + j) as nat);
                let n = self.new_line(l, j);
                let ln = line(t2.steps, s);
                &&& s.0 < t2.steps.len() && s.0 < self.step_graph_after(l).steps.len()
                &&& t.steps.len() == self.step_graph().steps.len()
                &&& ln.req == n.req && ln.token == n.token && ln.fed == n.fed
                &&& self.step_graph_after(l).steps[s.0 as int].stage == self.stage_after(l, j)
                &&& t2.reqs.contains_key(self.from_req(l))
                &&& forall|i: int| 0 <= i < t.steps.len() ==> #[trigger] t2.steps[i] == t.steps[i]
            }),
    {
        let g = self.schema();
        let t = self.known_requests@;
        lemma_input_edge(g);
        lemma_record_len(self.slots@, t, self.step_graph@, g);
        self.lemma_step_graph_after_at(l, j);
        lemma_push_all_lines(t, self.step_graph_after(l), input_edge(g)->Some_0, self.news(l));
        assert(self.news(l)[j] == self.new_line(l, j));
        if l.take is Input {
            self.lemma_input_end(l, j);
        } else {
            self.lemma_after_ends(l);
        }
    }

    /// The request and the stage of new step `j` (`step_ok`): its request is registered; its stage
    /// is not the load stage, and is one that takes in an input token when the step holds one; a
    /// client step is of the input stage, or is the request's last input step; any other step comes
    /// after the request's last input step.
    proof fn lemma_new_step_req(&self, l: StepsToLink, j: int)
        requires
            self.inv(),
            self.live_ok(l),
            shape_ok(self.schema(), l),
            self.inputs_continue_request(l),
            0 <= j < new_steps(self.schema(), l),
        ensures
            ({
                let lk = schema_links(self.schema());
                let t2 = self.record_after(l);
                let d2 = self.step_graph_after(l);
                let s = StepId((self.step_graph().steps.len() + j) as nat);
                let ln = line(t2.steps, s);
                let st = d2.steps[s.0 as int].stage;
                &&& ln.req == Some(self.from_req(l))
                &&& t2.reqs.contains_key(self.from_req(l)) && st != lk.load_stage
                &&& ln.token is Some ==> chain_stage_ok(d2, lk, s)
                &&& ln.is_client() ==> st == lk.input_stage || lk.input_first && st
                    == lk.first_stage && t2.reqs[self.from_req(l)].last == Some(s)
                &&& !ln.is_client() ==> (t2.reqs[self.from_req(l)].last matches Some(x) && x.0
                    < s.0)
            }),
    {
        reveal(schema_links);
        let g = self.schema();
        let t = self.known_requests@;
        let q = self.from_req(l);
        Lineage::lemma_schema_parts(g);
        self.lemma_new_line_at(l, j);
        self.lemma_new_ends(l, j);
        self.lemma_fact_line(l, j);
        if !(l.take is Input) {
            self.lemma_after_ends(l);
            lemma_push_all_req(t, self.step_graph_after(l), input_edge(g)->Some_0, self.news(l), q);
            lemma_record_last(self.slots@, t, self.step_graph@, g, q);
        }
    }

    /// The parents of new step `j` of an input or fed link: each is its parent on the input edge,
    /// or the load step on the load edge. Every other parent of the link is a root. Inside a link
    /// of several input tokens (an input edge that chains) the parent on a chaining edge is the
    /// step before, which is also the parent on the input edge.
    proof fn lemma_new_row_parents(&self, l: StepsToLink, j: int)
        requires
            self.inv(),
            self.live_ok(l),
            shape_ok(self.schema(), l),
            self.inputs_continue_request(l),
            self.parents_ok(l),
            !(l.take is Parent),
            0 <= j < new_steps(self.schema(), l),
        ensures
            step_parents_ok(
                self.step_graph_after(l),
                schema_links(self.schema()),
                self.record_after(l),
                StepId((self.step_graph().steps.len() + j) as nat),
            ),
    {
        reveal(schema_links);
        let g = self.schema();
        let lk = schema_links(g);
        let d2 = self.step_graph_after(l);
        let s = StepId((self.step_graph().steps.len() + j) as nat);
        let ip = g.input as int;
        Lineage::lemma_schema_parts(g);
        Lineage::lemma_shape(g, l);
        self.lemma_load_line(l);
        self.lemma_new_parent_at(l, j, ip);
        if j > 0 {
            match l.take {
                LinkInputs::Input { root, lo, hi } => self.lemma_input_token_ids(l),
                _ => self.lemma_fed_tokens_parts(l),
            }
        }
        reveal(step_parents_ok);
        assert forall|e: EdgeId| #[trigger] parent(d2, s, e) is Some implies (parent(
            d2,
            s,
            e,
        ) matches Some(p) ==> parent(d2, s, lk.input_edge) == Some(p) || e == lk.load_edge
            && is_load_step_in_log(d2, lk, self.record_after(l), p) || holds_value_for_edge(
            lk,
            self.record_after(l),
            e,
            p,
        )) by {
            self.lemma_new_parent_edge(l, j, e);
            if is_value_kind_edge(g, e) {
                self.lemma_new_value_parent(l, j, e);
            } else if e != lk.load_edge {
                let kk = choose|kk: int| 0 <= kk < l.parents@.len() && e == edge(g, kk);
                self.lemma_new_parent_at(l, j, kk);
            }
        }
    }

    /// The parents of new step `j` of a fed or parent link: each parent is the request's last input
    /// step, a step of the request that is no client step, or the load step on the load edge, which
    /// is neither `across` nor `within`. A parent of the link that is a step follows all of the
    /// input, so it knows the request's last input step, and is it when it is a client step.
    proof fn lemma_new_step_parents_allowed(&self, l: StepsToLink, j: int)
        requires
            self.inv(),
            self.live_ok(l),
            shape_ok(self.schema(), l),
            self.inputs_continue_request(l),
            !(l.take is Input),
            0 <= j < new_steps(self.schema(), l),
        ensures
            q_parents_ok(
                self.step_graph_after(l),
                schema_links(self.schema()),
                self.record_after(l),
                self.from_req(l),
                StepId((self.step_graph().steps.len() + j) as nat),
            ),
    {
        let lk = schema_links(self.schema());
        let d2 = self.step_graph_after(l);
        let s = StepId((self.step_graph().steps.len() + j) as nat);
        reveal(q_parents_ok);
        assert forall|e: EdgeId| #[trigger] parent(d2, s, e) is Some implies (parent(
            d2,
            s,
            e,
        ) matches Some(p) ==> q_parent_ok(
            d2,
            lk,
            self.record_after(l),
            self.from_req(l),
            e,
            p,
        )) by {
            self.lemma_new_step_parent_on_edge(l, j, e);
        }
    }

    /// The parent of new step `j` of a fed or parent link on edge `e` is allowed (`q_parent_ok`).
    proof fn lemma_new_step_parent_on_edge(&self, l: StepsToLink, j: int, e: EdgeId)
        requires
            self.inv(),
            self.live_ok(l),
            shape_ok(self.schema(), l),
            self.inputs_continue_request(l),
            !(l.take is Input),
            0 <= j < new_steps(self.schema(), l),
        ensures
            parent(
                self.step_graph_after(l),
                StepId((self.step_graph().steps.len() + j) as nat),
                e,
            ) matches Some(p) ==> q_parent_ok(
                self.step_graph_after(l),
                schema_links(self.schema()),
                self.record_after(l),
                self.from_req(l),
                e,
                p,
            ),
    {
        reveal(schema_links);
        let g = self.schema();
        let lk = schema_links(g);
        let d2 = self.step_graph_after(l);
        let s = StepId((self.step_graph().steps.len() + j) as nat);
        if parent(d2, s, e) is Some {
            self.lemma_new_parent_edge(l, j, e);
            lemma_load_no_value(g);
            if e == lk.load_edge {
                self.lemma_load_line(l);
            } else if is_value_kind_edge(g, e) {
                self.lemma_new_no_value(l, j, e);
            } else {
                let kk = choose|kk: int| 0 <= kk < l.parents@.len() && e == edge(g, kk);
                Lineage::lemma_schema_parts(g);
                self.lemma_new_parent_at(l, j, kk);
                if j > 0 && g.edges@[kk].chains {
                    assert(feeds_input_tokens(l));
                    self.lemma_new_step_parent_previous(l, j);
                } else {
                    self.lemma_new_step_parent_older(l, kk);
                }
            }
        }
    }

    /// Inside a fed link, the step before new step `j` is a step of the request that is no client
    /// step.
    proof fn lemma_new_step_parent_previous(&self, l: StepsToLink, j: int)
        requires
            self.inv(),
            feeds_input_tokens(l),
            0 < j < new_steps(self.schema(), l),
        ensures
            nonclient_of(
                self.record_after(l),
                self.from_req(l),
                StepId((self.step_graph().steps.len() + j - 1) as nat),
            ),
    {
        let g = self.schema();
        let t = self.known_requests@;
        let news = self.news(l);
        lemma_input_edge(g);
        lemma_record_len(self.slots@, t, self.step_graph@, g);
        lemma_push_all_lines(t, self.step_graph_after(l), input_edge(g)->Some_0, news);
        assert(news[j - 1] == self.new_line(l, j - 1));
        assert(self.record_after(l).steps[t.steps.len() + (j - 1)].fed);
    }

    /// A parent of a fed or parent link that is a step is, in the record after the link, the
    /// request's last input step or a step of the request that is no client step.
    proof fn lemma_new_step_parent_older(&self, l: StepsToLink, kk: int)
        requires
            self.inv(),
            self.live_ok(l),
            shape_ok(self.schema(), l),
            self.inputs_continue_request(l),
            !(l.take is Input),
            0 <= kk < l.parents@.len(),
            self.fact_of(l.parent(kk)).step is Some,
        ensures
            ({
                let t2 = self.record_after(l);
                let q = self.from_req(l);
                let p = self.fact_of(l.parent(kk)).step->Some_0;
                t2.reqs[q].last == Some(p) || nonclient_of(t2, q, p)
            }),
    {
        let g = self.schema();
        let t = self.known_requests@;
        let d2 = self.step_graph_after(l);
        let q = self.from_req(l);
        lemma_input_edge(g);
        self.lemma_after_ends(l);
        self.lemma_parent_known(l, kk);
        lemma_record_len(self.slots@, t, self.step_graph@, g);
        lemma_push_all_lines(t, d2, input_edge(g)->Some_0, self.news(l));
        lemma_push_all_req(t, d2, input_edge(g)->Some_0, self.news(l), q);
    }

    /// A parent of a fed or parent link that is a step is a step of the link's request that follows
    /// all of its input, so the record names it as the request's last input step or as one of its
    /// steps that is no client step.
    pub(super) proof fn lemma_parent_known(&self, l: StepsToLink, kk: int)
        requires
            self.inv(),
            self.live_ok(l),
            shape_ok(self.schema(), l),
            self.inputs_continue_request(l),
            !(l.take is Input),
            0 <= kk < l.parents@.len(),
            self.fact_of(l.parent(kk)).step is Some,
        ensures
            ({
                let t = self.known_requests@;
                let q = self.from_req(l);
                let p = self.fact_of(l.parent(kk)).step->Some_0;
                &&& p.0 < t.steps.len()
                &&& t.reqs[q].last == Some(p) || (line(t.steps, p).req == Some(q) && !line(
                    t.steps,
                    p,
                ).is_client())
            }),
    {
        Lineage::lemma_schema_parts(self.schema());
        Lineage::lemma_shape(self.schema(), l);
        let u = l.parent(kk);
        assert(self.fact(u) is Some);
        let r = self.slots@[u.slot as int].step->0;
        assert(self.live_step_ok(r));
        lemma_record_at(
            self.slots@,
            self.known_requests@,
            self.step_graph@,
            self.schema,
            u.slot as int,
        );
        assert(self.fact_of(l.parent(self.schema().input as int)).req == self.fact_of(
            l.parent(0),
        ).req);
    }

    /// A new step whose input token the host knows reads no output on the GPU: it has no parent on
    /// the feed edge.
    pub(super) proof fn lemma_new_unfed(&self, l: StepsToLink, j: int)
        requires
            self.inv(),
            self.live_ok(l),
            shape_ok(self.schema(), l),
            self.parents_ok(l),
            !(l.take is Parent) && !from_step(l),
            0 <= j < new_steps(self.schema(), l),
        ensures
            step_graph_feed_parent(
                self.step_graph_after(l),
                schema_links(self.schema()),
                StepId((self.step_graph().steps.len() + j) as nat),
            ) is None,
    {
        reveal(schema_links);
        let g = self.schema();
        Lineage::lemma_shape(g, l);
        Lineage::lemma_schema_parts(g);
        if let Some(f) = g.rule.feed {
            self.lemma_new_parent_at(l, j, f.at as int);
            assert(self.other_parent_ok(l, l.parent(f.at as int), f.at as int));
        }
    }

    /// `known_input_tokens_ok` of new step `j`: the record knows its chain's input tokens only when
    /// the host knows its token and those of its parent's chain.
    proof fn lemma_new_known_input_tokens(&self, l: StepsToLink, j: int)
        requires
            self.inv(),
            self.live_ok(l),
            shape_ok(self.schema(), l),
            self.inputs_continue_request(l),
            self.parents_ok(l),
            0 <= j < new_steps(self.schema(), l),
        ensures
            known_input_tokens_ok(
                self.step_graph_after(l),
                schema_links(self.schema()),
                self.record_after(l),
                StepId((self.step_graph().steps.len() + j) as nat),
            ),
    {
        let (g, t, d) = (self.schema(), self.known_requests@, self.step_graph());
        let (t2, d2, news) = (self.record_after(l), self.step_graph_after(l), self.news(l));
        let e = input_edge(g)->Some_0;
        let s = StepId((d.steps.len() + j) as nat);
        assert(schema_links(g).input_edge == e) by {
            reveal(schema_links);
            lemma_input_edge(g);
        }
        lemma_record_len(self.slots@, t, self.step_graph@, g);
        lemma_push_all_lines(t, d2, e, news);
        assert(news[j] == self.new_line(l, j));
        assert(t2.steps[t.steps.len() + j].took == news[j].took);
        self.lemma_news(l);
        assert(news_ok(t, d, d2, e, news, j));
        if news[j].took is Some {
            // Its chain's input tokens are known, so the host has its own input token.
            assert(self.consumed_token_bytes_after(l, j) is Some);
            self.lemma_new_unfed(l, j);
            lemma_known_parent(t, d, d2, e, news, j, t2);
        }
        reveal(known_input_tokens_ok);
    }

    /// New step `j` of a fed or parent link, where the first output step takes in the last input
    /// token, has a parent on the input edge. A link that takes in tokens after the input has, on
    /// every other edge, its request's root or the step on the input edge again, so the step that
    /// follows the input is on the input edge. For a link that takes in none, `goes_on_ok` asks for
    /// it.
    proof fn lemma_new_shared_records_seen(&self, l: StepsToLink, j: int)
        requires
            self.inv(),
            self.live_ok(l),
            shape_ok(self.schema(), l),
            self.inputs_continue_request(l),
            self.parents_ok(l),
            !(l.take is Input) && self.schema().rule.input_first,
            0 <= j < new_steps(self.schema(), l),
        ensures
            parent(
                self.step_graph_after(l),
                StepId((self.step_graph().steps.len() + j) as nat),
                schema_links(self.schema()).input_edge,
            ) is Some,
    {
        let g = self.schema();
        reveal(schema_links);
        Lineage::lemma_schema_parts(g);
        Lineage::lemma_shape(g, l);
        let ip = self.input_parent_index(l);
        self.lemma_new_parent_at(l, j, ip);
        if j == 0 && !(l.take is Parent) {
            let k = choose|k: int|
                0 <= k < l.parents@.len() && self.fact_of(#[trigger] l.parent(k)).input_done;
            let u = l.parent(k);
            assert(self.fact(u) is Some);
            assert(self.live_step_ok(self.slots@[u.slot as int].step->0));
            assert(self.fact_of(u).step is Some);
            if k != ip {
                assert(self.other_parent_ok(l, l.parent(k), k));
            }
        }
    }

    /// **`step_ok` of new step `j` of `l`**, in the step graph and record after `l`.
    proof fn lemma_new_step_ok(&self, l: StepsToLink, j: int)
        requires
            self.inv(),
            self.live_ok(l),
            shape_ok(self.schema(), l),
            self.inputs_continue_request(l),
            self.parents_ok(l),
            0 <= j < new_steps(self.schema(), l),
        ensures
            step_ok(
                self.step_graph_after(l),
                schema_links(self.schema()),
                self.record_after(l),
                StepId((self.step_graph().steps.len() + j) as nat),
            ),
    {
        self.lemma_new_step_req(l, j);
        self.lemma_new_line_at(l, j);
        assert(self.news(l)[j] == self.new_line(l, j));
        if !(l.take is Parent) {
            self.lemma_new_row_parents(l, j);
        }
        if !(l.take is Input) {
            self.lemma_new_step_parents_allowed(l, j);
            assert(schema_links(self.schema()).input_first == self.schema().rule.input_first) by {
                reveal(schema_links);
            }
            if self.schema().rule.input_first {
                self.lemma_new_shared_records_seen(l, j);
            }
        }
        self.lemma_new_known_input_tokens(l, j);
        reveal(step_ok);
    }

    /// The old steps keep `step_ok` after `l`, in the seen graph (by `lemma_push_all_steps`).
    proof fn lemma_old_steps_ok(&self, l: StepsToLink)
        requires
            self.inv(),
            self.live_ok(l),
            shape_ok(self.schema(), l),
        ensures
            forall|s: StepId|
                s.0 < self.step_graph().steps.len() ==> #[trigger] step_ok(
                    self.seen_after(l),
                    schema_links(self.schema()),
                    self.record_after(l),
                    s,
                ),
    {
        let g = self.schema();
        let lk = schema_links(g);
        let t = self.known_requests@;
        let d = self.step_graph@;
        let d2 = self.step_graph_after(l);
        Lineage::lemma_schema_parts(g);
        lemma_input_edge(g);
        self.lemma_kept();
        lemma_record_len(self.slots@, t, d, g);
        Lineage::lemma_shape(g, l);
        self.lemma_step_graph_after_at(l, 0);
        assert(d.steps.is_prefix_of(d2.steps));
        assert(self.record_after(l) == push_all(t, d2, lk.input_edge, self.news(l))) by {
            reveal(schema_links);
        }
        lemma_seen_grown(d, d2, lk, self.learned());
        lemma_push_all_steps(self.seen(), self.seen_after(l), lk, t, d2, self.news(l));
    }

    /// The host has learned no token of a step that does not exist.
    proof fn lemma_new_unlearned(&self, s: StepId)
        requires
            self.inv(),
            self.step_graph().steps.len() <= s.0,
        ensures
            !self.learned().contains(s),
    {
        lemma_record_len(self.slots@, self.known_requests@, self.step_graph@, self.schema);
        reveal(learned_below);
    }

    /// The new step `s` of link `l` meets `step_ok` in the graph with what the host learned.
    proof fn lemma_new_step_seen(&self, l: StepsToLink, s: StepId)
        requires
            self.inv(),
            self.live_ok(l),
            shape_ok(self.schema(), l),
            self.inputs_continue_request(l),
            self.parents_ok(l),
            self.step_graph().steps.len() <= s.0 < self.step_graph_after(l).steps.len(),
        ensures
            step_ok(self.seen_after(l), schema_links(self.schema()), self.record_after(l), s),
    {
        hide(Lineage::inv);
        let (base, lk, t2) = (
            self.step_graph().steps.len(),
            schema_links(self.schema()),
            self.record_after(l),
        );
        let (d, d2) = (self.step_graph_after(l), self.seen_after(l));
        assert(step_ok(d, lk, t2, s)) by {
            Self::lemma_shape(self.schema(), l);
            self.lemma_step_graph_after_at(l, 0);
            self.lemma_new_step_ok(l, s.0 - base);
        }
        lemma_seen(d, lk, self.learned());
        self.lemma_new_unlearned(s);
        lemma_step_same(d, d2, lk, t2, s);
    }

    /// The new steps of `l` meet `step_ok`, in the seen graph too: no new step was learned, so it
    /// has the same parents there.
    proof fn lemma_new_steps_ok(&self, l: StepsToLink)
        requires
            self.inv(),
            self.live_ok(l),
            shape_ok(self.schema(), l),
            self.inputs_continue_request(l),
            self.parents_ok(l),
        ensures
            forall|s: StepId|
                self.step_graph().steps.len() <= s.0 < self.step_graph_after(l).steps.len()
                    ==> #[trigger] step_ok(
                    self.seen_after(l),
                    schema_links(self.schema()),
                    self.record_after(l),
                    s,
                ),
    {
        assert forall|s: StepId|
            self.step_graph().steps.len() <= s.0 < self.step_graph_after(
                l,
            ).steps.len() implies #[trigger] step_ok(
            self.seen_after(l),
            schema_links(self.schema()),
            self.record_after(l),
            s,
        ) by {
            self.lemma_new_step_seen(l, s);
        }
    }

    /// **A link keeps [`steps_wf`]**: every old step keeps its facts, and each new step meets
    /// `step_ok`.
    pub(super) proof fn lemma_steps_link(&self, l: StepsToLink)
        requires
            self.inv(),
            self.live_ok(l),
            shape_ok(self.schema(), l),
            self.inputs_continue_request(l),
            self.parents_ok(l),
        ensures
            steps_wf(self.seen_after(l), self.schema(), self.record_after(l), self.next_req),
    {
        let g = self.schema();
        let t = self.known_requests@;
        let t2 = self.record_after(l);
        let (d1, d2) = (self.step_graph_after(l), self.seen_after(l));
        lemma_input_edge(g);
        self.lemma_kept();
        lemma_record_len(self.slots@, t, self.step_graph@, g);
        lemma_push_all_lines(t, d1, input_edge(g)->Some_0, self.news(l));
        self.lemma_old_steps_ok(l);
        self.lemma_new_steps_ok(l);
        self.lemma_last_first_link(l);
        lemma_seen(d1, schema_links(g), self.learned());
        lemma_last_first_same(d1, d2, g, t2);
        reveal(steps_wf);
        reveal(steps_ok);
        assert forall|s: StepId| s.0 < d2.steps.len() implies #[trigger] step_ok(
            d2,
            schema_links(g),
            t2,
            s,
        ) by {
            if s.0 < self.step_graph().steps.len() {
            }
        }
        assert(t2.steps[0] == t.steps[0]);
        assert forall|i: int| 1 <= i < t2.steps.len() implies (#[trigger] t2.steps[i]).req is Some
            || t2.steps[i].value is Some by {
            if i < t.steps.len() {
                assert(t2.steps[i] == t.steps[i]);
            } else {
                let j = i - t.steps.len();
                assert(t2.steps[t.steps.len() + j].req == self.news(l)[j].req);
                assert(self.news(l)[j] == self.new_line(l, j));
            }
        }
    }

    /// A link keeps [`last_input_is_first_output`]: a request keeps its last input step unless the
    /// link takes in its last input token. Then the new last input step is the link's last step,
    /// which is of the first-output stage when the first output step takes in the last input token.
    proof fn lemma_last_first_link(&self, l: StepsToLink)
        requires
            self.inv(),
            self.live_ok(l),
            shape_ok(self.schema(), l),
            self.inputs_continue_request(l),
        ensures
            last_input_is_first_output(
                self.step_graph_after(l),
                self.schema(),
                self.record_after(l),
            ),
    {
        let g = self.schema();
        let t = self.known_requests@;
        let t2 = self.record_after(l);
        let d2 = self.step_graph_after(l);
        let news = self.news(l);
        let n = new_steps(g, l);
        lemma_input_edge(g);
        self.lemma_kept();
        lemma_record_len(self.slots@, t, self.step_graph@, g);
        lemma_push_all_lines(t, d2, input_edge(g)->Some_0, news);
        Lineage::lemma_shape(g, l);
        self.lemma_step_graph_after_at(l, 0);
        assert forall|q: ReqId| #[trigger]
            t2.reqs.contains_key(q) && t2.reqs[q].last is Some
                && g.rule.input_first implies t2.reqs[q].last->Some_0.0 < d2.steps.len()
            && d2.steps[t2.reqs[q].last->Some_0.0 as int].stage == StageId(
            g.rule.first_stage as nat,
        ) by {
            lemma_push_all_req(t, d2, input_edge(g)->Some_0, news, q);
            if t2.reqs[q] != t.reqs[q] {
                assert(exists|i: int|
                    0 <= i < news.len() && completes_request_input(
                        #[trigger] news[i],
                        q,
                        t.reqs[q].tokens,
                    ));
                let i = choose|i: int|
                    0 <= i < news.len() && completes_request_input(
                        #[trigger] news[i],
                        q,
                        t.reqs[q].tokens,
                    );
                self.lemma_last_first_new(l, q, i);
            } else {
                assert(t2.reqs[q].last->Some_0.0 < self.step_graph().steps.len());
                assert(d2.steps[t2.reqs[q].last->Some_0.0 as int]
                    == self.step_graph().steps[t2.reqs[q].last->Some_0.0 as int]);
            }
        }
    }

    /// A request whose input tokens new step `i` of `l` completes has, after `l`, the link's last
    /// step as its last input step. It is of the first-output stage, since the first output step
    /// takes in the last input token.
    proof fn lemma_last_first_new(&self, l: StepsToLink, q: ReqId, i: int)
        requires
            self.inv(),
            self.live_ok(l),
            shape_ok(self.schema(), l),
            self.inputs_continue_request(l),
            self.known_requests@.reqs.contains_key(q),
            0 <= i < new_steps(self.schema(), l),
            completes_request_input(self.news(l)[i], q, self.known_requests@.reqs[q].tokens),
            self.schema().rule.input_first,
        ensures
            self.record_after(l).reqs[q].last->Some_0.0 < self.step_graph_after(l).steps.len(),
            self.step_graph_after(l).steps[self.record_after(l).reqs[q].last->Some_0.0 as int].stage
                == StageId(self.schema().rule.first_stage as nat),
    {
        let n = new_steps(self.schema(), l);
        self.lemma_ends_only_last(l, q, i);
        self.lemma_input_end(l, n - 1);
        self.lemma_new_ends_input(l, n - 1);
        self.lemma_new_line_at(l, n - 1);
        assert(self.news(l)[n - 1] == self.new_line(l, n - 1));
        self.lemma_step_graph_after_at(l, n - 1);
    }

    /// **When the first output step takes in the last input token, a request's last input step is
    /// of the first-output stage.**
    pub proof fn lemma_last_first(&self, q: ReqId)
        requires
            self.inv(),
            self.requests().reqs.contains_key(q),
            self.requests().reqs[q].last is Some,
            self.schema().rule.input_first,
        ensures
            self.requests().reqs[q].last->Some_0.0 < self.step_graph().steps.len(),
            self.step_graph().steps[self.requests().reqs[q].last->Some_0.0 as int].stage == StageId(
                self.schema().rule.first_stage as nat,
            ),
    {
        self.lemma_kept();
    }

    /// **Where a live step stands among its request's steps**: a client step's own client steps
    /// begin at or before it, and a step of a request that is no client step comes after the
    /// request's last input step (`step_ok`).
    pub proof fn lemma_step_order(&self, t: StepHandle)
        requires
            self.inv(),
            self.fact(t) matches Some(f) && f.step is Some,
        ensures
            ({
                let s = self.fact(t)->0.step->Some_0;
                let ln = line(self.requests().steps, s);
                &&& ln.is_client() ==> ln.base.0 <= s.0
                &&& ln.req is Some && !ln.is_client() ==> (
                self.requests().reqs[ln.req->0].last matches Some(x) && x.0 < s.0)
            }),
    {
        self.lemma_given();
        let g = self.schema();
        let s = self.fact(t)->0.step->Some_0;
        assert(self.slots@[t.slot as int].step is Some);
        assert(self.live_step_ok(self.slots@[t.slot as int].step->0));
        self.lemma_kept();
        lemma_record_reqs_ok(self.slots@, self.known_requests@, self.step_graph@, g);
        lemma_ok_len(self.known_requests@, self.step_graph@, input_edge(g)->Some_0);
        reveal(steps_ok);
        assert(step_ok(self.seen(), schema_links(g), self.known_requests@, s));
        reveal(step_ok);
        if line(self.known_requests@.steps, s).is_client() {
            lemma_client_base(self.known_requests@, self.step_graph@, input_edge(g)->Some_0, s);
        }
    }
}

} // verus!
