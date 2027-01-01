//! Which stage a step's parents have. Every step of the step graph follows, on each edge, a step of
//! a stage that the decode rule lets it follow there ([`steps_follow`]). So a window that looks
//! back along an edge reaches only steps of stages that verified startup checked (`windows_held`).
//!
//! Lineage keeps it in its invariant ([`step_stages_ok`]): a link's own check makes it true of the
//! link's new steps, and later links only append. One part of that check is here
//! ([`Lineage::goes_on_ok`]). When a request's first output step takes in no input token, a step
//! that goes on from an output has an input step on the input edge, and output steps on the edges
//! between and inside records. Without this check the step after an input of one token could name
//! that input step as the record before. A step with no output step before it follows an input step
//! and is of the first output stage ([`rounds_begin`]), so a request that has an output step has a
//! first one ([`Lineage::lemma_request_begun`]).
#[cfg(verus_keep_ghost)]
use super::requests::step_graph::*;
#[cfg(verus_keep_ghost)]
use super::requests::*;
#[cfg(verus_keep_ghost)]
use super::*;
use super::{Lineage, StepsToLink, StepHandle, LinkInputs};
use crate::refused::CallRefusal;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::links::{fed_one_edge, feed_edge_apart, input_edge_apart};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::links::LinksV;
#[cfg(verus_keep_ghost)]
use coral_plan_units::window_stages::{
    follows, follows_value, may_follow, output_stage, token_stage, rule_stage,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::request_map::lemma_chain_rises;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{edge_chain, feed_parent};
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::TensorDataV;
use vstd::prelude::*;

pub(super) mod value;

verus! {

// ---------------------------------------------------------------- Statements
/// **Every step is of the load stage or of one of the rule's, and follows, on each edge, a step of
/// a stage that the rule lets it follow there** (`follows`; on the load edge, one of the load
/// stage; on the edge of a kind of value, one of that kind's stage), and the last step of its group
/// is of its stage. A step that holds a value is of its kind's stage. It speaks of all steps of the
/// run, since a window passes through earlier steps.
// verus-lint: allow(no-new-open-spec): the names proof follows a window's steps with it
#[verifier::opaque]
pub open spec fn steps_follow(step_graph: StepGraph, l: LinksV) -> bool {
    &&& forall|s: int|
        0 <= s < step_graph.steps.len() ==> (#[trigger] step_graph.steps[s]).stage == l.load_stage
            || rule_stage(l, step_graph.steps[s].stage) || value_stage(l, step_graph.steps[s].stage)
    &&& forall|s: StepId, e: EdgeId|
        s.0 < step_graph.steps.len() ==> (#[trigger] parent(step_graph, s, e) matches Some(p)
            ==> if e == l.load_edge {
            step_graph.steps[p.0 as int].stage == l.load_stage
        } else {
            follows(l, step_graph.steps[s.0 as int].stage, e, step_graph.steps[p.0 as int].stage)
        })
    &&& forall|s: int|
        0 <= s < step_graph.steps.len() && (#[trigger] step_graph.steps[s]).last.0
            < step_graph.steps.len() ==> step_graph.steps[step_graph.steps[s].last.0 as int].stage
            == step_graph.steps[s].stage
}

/// `st` is the stage of a kind of value.
// verus-lint: allow(no-new-open-spec): a clause of steps_follow
// verus-lint: allow(closed-by-default-owed): heavy, and each proof that uses it reads its body
pub open spec fn value_stage(l: LinksV, st: StageId) -> bool {
    exists|k: int| 0 <= k < l.aux_input_kinds.len() && (#[trigger] l.aux_input_kinds[k]).stage == st
}

/// `g` is the schema of a rule at `l`: the edges and stages are the same, and an edge over which a
/// step reads its token on the device does not chain inside a link. The rest is what `links_ok`
/// says of `l`.
#[verifier::opaque]
pub open spec fn links_of(g: StepSchema, l: LinksV) -> bool {
    &&& schema_links(g) == step_graph_links(l)
    &&& input_edge_apart(l) && fed_one_edge(l)
    &&& l.feed matches Some(f) ==> {
        &&& l.fed && l.input_first && feed_edge_apart(l, f.edge)
        &&& forall|k: int|
            0 <= k < g.edges@.len() && #[trigger] edge(g, k) == f.edge ==> !g.edges@[k].chains
    }
}

/// **A well-formed step schema with the edges and stages of a rule that fits its deployment is the
/// schema of that rule**, with a feed edge or without. Givers: `schema_ok` is the session's
/// startup; `schema_links` its comparison with the rule's links; the rest `links_ok`.
pub proof fn lemma_links_of(g: StepSchema, l: LinksV)
    requires
        schema_ok(g),
        schema_links(g) == step_graph_links(l),
        input_edge_apart(l) && fed_one_edge(l),
        l.feed matches Some(f) ==> l.fed && l.input_first && feed_edge_apart(l, f.edge),
    ensures
        links_of(g, l),
{
    reveal(links_of);
    reveal(schema_links);
    lemma_step_graph_links(l);
    if let Some(f) = l.feed {
        let at = g.rule.feed->0.at as int;
        assert(edge(g, at) == f.edge);
        assert forall|k: int|
            0 <= k < g.edges@.len() && #[trigger] edge(g, k)
                == f.edge implies !g.edges@[k].chains by {
            assert(g.edges@[k].id == g.edges@[at].id);
            assert(k == at);
        }
    }
}

/// The edges of the kinds of value are the same in the schema and in the rule.
proof fn lemma_value_edges_same(g: StepSchema, l: LinksV, e: EdgeId)
    requires
        links_of(g, l),
    ensures
        coral_spec::serving::aux_inputs::aux_input_edge(l, e) == is_value_kind_edge(g, e),
{
    reveal(links_of);
    reveal(schema_links);
    lemma_step_graph_links(l);
    let (a, b) = (keys::value_links(l), g.links());
    assert(a == b && a.len() == l.aux_input_kinds.len() && b.len() == g.values@.len());
    if coral_spec::serving::aux_inputs::aux_input_edge(l, e) {
        let k = choose|k: int|
            0 <= k < l.aux_input_kinds.len() && (#[trigger] l.aux_input_kinds[k]).edge == e;
        assert(b[k] == g.values@[k].link() && a[k].edge == l.aux_input_kinds[k].edge);
    }
    if is_value_kind_edge(g, e) {
        let k = choose|k: int|
            0 <= k < g.values@.len() && EdgeId((#[trigger] g.values@[k]).id as nat) == e;
        assert(b[k] == g.values@[k].link() && a[k].edge == l.aux_input_kinds[k].edge);
    }
}

/// A step of a request that is no client step gives an output: it is the first output step or one
/// that goes on.
#[verifier::opaque]
spec fn non_client_steps_give_output(d: StepGraph, g: StepSchema, t: LineageLog) -> bool {
    forall|s: StepId|
        s.0 < d.steps.len() && (#[trigger] line(t.steps, s)).req is Some && !line(
            t.steps,
            s,
        ).is_client() ==> output_at(g, d.steps[s.0 as int].stage)
}

/// Where the first output step takes in no input token: a step of a request that took in none, and
/// that has no step before it between or inside records, follows a step on the input edge and is of
/// the first output stage.
#[verifier::opaque]
spec fn rounds_begin(d: StepGraph, g: StepSchema, t: LineageLog) -> bool {
    !g.rule.input_first ==> forall|s: StepId|
        s.0 < d.steps.len() && (#[trigger] line(t.steps, s)).req is Some && line(
            t.steps,
            s,
        ).token is None && parent(d, s, edge(g, g.rule.across as int)) is None && parent(
            d,
            s,
            edge(g, g.rule.within as int),
        ) is None ==> parent(d, s, edge(g, g.input as int)) is Some && d.steps[s.0 as int].stage
            == StageId(g.rule.first_stage as nat)
}

/// The engine gave an input token also to a step that took its token on the GPU: the filler. And
/// such a step took it from the step before it, of its own request.
#[verifier::opaque]
spec fn fillers_given(d: StepGraph, g: StepSchema, t: LineageLog) -> bool {
    forall|s: StepId| #[trigger]
        step_graph_feed_parent(d, schema_links(g), s) is Some ==> line(t.steps, s).fed && line(
            t.steps,
            s,
        ).token is Some && fed_from_own_step(d, g, t, s)
}

/// Step `s`, which took its token on the GPU, took it from the step that it follows on the input
/// edge, and one request has both steps.
spec fn fed_from_own_step(d: StepGraph, g: StepSchema, t: LineageLog, s: StepId) -> bool {
    step_graph_feed_parent(d, schema_links(g), s) matches Some(p) && {
        &&& p.0 < t.steps.len() && line(t.steps, s).req is Some
        &&& line(t.steps, p).req == line(t.steps, s).req
        &&& parent(d, s, schema_links(g).input_edge) == Some(p)
    }
}

/// Stage `st` is one of the schema's two output stages.
pub(super) open spec fn output_at(g: StepSchema, st: StageId) -> bool {
    st == StageId(g.rule.first_stage as nat) || st == StageId(g.rule.stage as nat)
}

/// **What lineage keeps of its steps' stages**: `steps_follow`, for every rule that has this
/// schema; which steps give an output; where a request's output steps begin; and which steps hold a
/// filler.
#[verifier::opaque]
pub(super) closed spec fn step_stages_ok(d: StepGraph, g: StepSchema, t: LineageLog) -> bool {
    &&& non_client_steps_give_output(d, g, t)
    &&& rounds_begin(d, g, t)
    &&& fillers_given(d, g, t)
    &&& forall|l: LinksV| #[trigger] links_of(g, l) ==> steps_follow(d, l)
}

// ---------------------------------------------------------------- The step graph alone
/// **A prefix of the step graph keeps it**: the step graph of a run cut after a record is a prefix
/// of the session's.
pub proof fn lemma_follow_prefix(d0: StepGraph, d: StepGraph, l: LinksV)
    requires
        steps_follow(d, l),
        d0.steps.is_prefix_of(d.steps),
    ensures
        steps_follow(d0, l),
{
    reveal(steps_follow);
    assert forall|i: int| 0 <= i < d0.steps.len() implies #[trigger] d0.steps[i] == d.steps[i] by {}
    assert forall|s: StepId, e: EdgeId| s.0 < d0.steps.len() implies (#[trigger] parent(
        d0,
        s,
        e,
    ) matches Some(p) ==> if e == l.load_edge {
        d0.steps[p.0 as int].stage == l.load_stage
    } else {
        follows(l, d0.steps[s.0 as int].stage, e, d0.steps[p.0 as int].stage)
    }) by {
        lemma_parent_prefix(d0, d, s, e);
    }
}

/// A new session: the load step alone.
pub(super) proof fn lemma_stages_open(g: StepSchema)
    ensures
        step_stages_ok(load_step_graph(g), g, first_record()),
{
    reveal(step_stages_ok);
    reveal(non_client_steps_give_output);
    reveal(rounds_begin);
    reveal(fillers_given);
    reveal(steps_follow);
    reveal(links_of);
    reveal(schema_links);
    assert forall|l: LinksV| #[trigger] links_of(g, l) implies steps_follow(
        load_step_graph(g),
        l,
    ) by {
        lemma_step_graph_links(l);
    }
}

/// Registering a request adds no step.
pub(super) proof fn lemma_stages_register(
    d: StepGraph,
    g: StepSchema,
    t: LineageLog,
    t2: LineageLog,
)
    requires
        step_stages_ok(d, g, t),
        t2.steps == t.steps,
    ensures
        step_stages_ok(d, g, t2),
{
    reveal(step_stages_ok);
    reveal(non_client_steps_give_output);
    reveal(rounds_begin);
    reveal(fillers_given);
}

/// `step_stages_ok` stays true of a record whose lines name the same requests and hold an input
/// token where they did.
pub(super) proof fn lemma_stages_learned(d: StepGraph, g: StepSchema, t: LineageLog, t2: LineageLog)
    requires
        step_stages_ok(d, g, t),
        t2.steps.len() == t.steps.len() && t.steps.len() == d.steps.len(),
        forall|x: StepId|
            x.0 < t.steps.len() ==> {
                &&& (#[trigger] line(t2.steps, x)).req == line(t.steps, x).req && line(
                    t2.steps,
                    x,
                ).fed == line(t.steps, x).fed
                &&& line(t2.steps, x).token is Some == line(t.steps, x).token is Some
            },
    ensures
        step_stages_ok(d, g, t2),
{
    reveal(step_stages_ok);
    reveal(non_client_steps_give_output);
    reveal(rounds_begin);
    reveal(fillers_given);
    assert forall|x: StepId| x.0 < d.steps.len() implies (#[trigger] line(t2.steps, x)).is_client()
        == line(t.steps, x).is_client() by {}
    assert forall|s: StepId| #[trigger]
        step_graph_feed_parent(d, schema_links(g), s) is Some implies fed_from_own_step(
        d,
        g,
        t2,
        s,
    ) by {
        assert(fed_from_own_step(d, g, t, s));
        assert(s.0 < d.steps.len());
        let p = step_graph_feed_parent(d, schema_links(g), s)->0;
        assert(line(t2.steps, p).req == line(t.steps, p).req);
        assert(line(t2.steps, s).req == line(t.steps, s).req);
    }
}

/// Steps appended to the step graph and the record keep [`rounds_begin`], when it holds of each
/// appended step.
proof fn lemma_rounds_grow(
    d: StepGraph,
    d2: StepGraph,
    g: StepSchema,
    t: LineageLog,
    t2: LineageLog,
)
    requires
        rounds_begin(d, g, t),
        !g.rule.input_first,
        d.steps.len() == t.steps.len() && d.steps.len() <= d2.steps.len(),
        forall|i: int| 0 <= i < d.steps.len() ==> #[trigger] d2.steps[i] == d.steps[i],
        forall|i: int| 0 <= i < t.steps.len() ==> #[trigger] t2.steps[i] == t.steps[i],
        forall|s: StepId|
            d.steps.len() <= s.0 < d2.steps.len() && (#[trigger] line(t2.steps, s)).token is None
                && parent(d2, s, edge(g, g.rule.across as int)) is None && parent(
                d2,
                s,
                edge(g, g.rule.within as int),
            ) is None ==> parent(d2, s, edge(g, g.input as int)) is Some
                && d2.steps[s.0 as int].stage == StageId(g.rule.first_stage as nat),
    ensures
        rounds_begin(d2, g, t2),
{
    reveal(rounds_begin);
    let (across, within, input) = (
        edge(g, g.rule.across as int),
        edge(g, g.rule.within as int),
        edge(g, g.input as int),
    );
    assert forall|s: StepId|
        s.0 < d2.steps.len() && (#[trigger] line(t2.steps, s)).req is Some && line(
            t2.steps,
            s,
        ).token is None && parent(d2, s, across) is None && parent(
            d2,
            s,
            within,
        ) is None implies parent(d2, s, input) is Some && d2.steps[s.0 as int].stage == StageId(
        g.rule.first_stage as nat,
    ) by {
        if s.0 < d.steps.len() {
            assert(line(t2.steps, s) == line(t.steps, s));
            lemma_parent_prefix(d, d2, s, across);
            lemma_parent_prefix(d, d2, s, within);
            lemma_parent_prefix(d, d2, s, input);
        }
    }
}

impl Lineage {
    /// **Every step of the session's step graph follows only steps that the rule at `l` lets it
    /// follow.**
    pub proof fn lemma_steps_follow(&self, l: LinksV)
        requires
            self.inv(),
            links_of(self.schema(), l),
        ensures
            steps_follow(self.step_graph(), l),
    {
        reveal(step_stages_ok);
    }

    /// **A step that took its token on the GPU has a filler at its input leaf, which the engine put
    /// there.**
    pub proof fn lemma_filler(&self, s: StepId)
        requires
            self.inv(),
            step_graph_feed_parent(self.step_graph(), schema_links(self.schema()), s) is Some,
        ensures
            s.0 < self.known_requests().steps.len() && s.0 < self.step_graph().steps.len(),
            line(self.known_requests().steps, s).fed && line(
                self.known_requests().steps,
                s,
            ).token is Some,
    {
        lemma_record_len(self.slots@, self.known_requests@, self.step_graph@, self.schema);
        assert(fillers_given(self.step_graph(), self.schema(), self.known_requests@)) by {
            reveal(step_stages_ok);
        }
        reveal(fillers_given);
    }

    /// The same of what the step was given when it was linked, which the run holds.
    pub proof fn lemma_filler_given(&self, l: LinksV, s: StepId)
        requires
            self.inv(),
            schema_links(self.schema()) == step_graph_links(l),
            feed_parent(self.step_graph(), l, s) is Some,
        ensures
            s.0 < self.requests().steps.len(),
            line(self.requests().steps, s).fed && line(self.requests().steps, s).token is Some,
            // It took its token from the step before it, of its own request.
            feed_parent(self.step_graph(), l, s) == parent(self.step_graph(), s, l.input_edge),
            feed_parent(self.step_graph(), l, s) matches Some(p) ==> p.0
                < self.requests().steps.len() && line(self.requests().steps, s).req is Some && line(
                self.requests().steps,
                p,
            ).req == line(self.requests().steps, s).req,
            // It is no step of the request's input, and comes after the last of those.
            !line(self.requests().steps, s).is_client(),
            line(self.requests().steps, s).req matches Some(q) ==> (
            self.requests().reqs[q].last matches Some(x) && x.0 < s.0),
    {
        lemma_step_graph_links(l);
        self.lemma_filler(s);
        self.lemma_given();
        assert(fed_from_own_step(self.step_graph(), self.schema(), self.known_requests(), s)) by {
            reveal(step_stages_ok);
            reveal(fillers_given);
        }
        self.lemma_kept();
        assert(step_ok(self.seen(), schema_links(self.schema()), self.known_requests(), s)) by {
            reveal(steps_ok);
        }
        reveal(step_ok);
        let p = feed_parent(self.step_graph(), l, s)->0;
        assert(line_like(
            line(self.requests().steps, p),
            line(self.known_requests().steps, p),
            self.learned().contains(p),
        ));
        assert(line_like(
            line(self.requests().steps, s),
            line(self.known_requests().steps, s),
            self.learned().contains(s),
        ));
    }

    // ------------------------------------------------------------ The link's check
    /// The stage of the step that `t` names; `None` at a root.
    pub(super) open spec fn stage_of(&self, t: StepHandle) -> Option<StageId> {
        match self.fact_of(t).step {
            Some(p) => Some(self.step_graph().steps[p.0 as int].stage),
            None => None,
        }
    }

    /// **What a link that takes in no input token follows.** Where the first output step takes in
    /// the last input token, it follows a step on the input edge. Where the first output step takes
    /// in none, it follows an input step on the input edge and output steps on the edges between
    /// and inside records, or has the root on any of them. With the root on both edges of records
    /// it follows an input step.
    pub(super) open spec fn goes_on_ok(&self, l: StepsToLink) -> bool {
        let g = self.schema();
        if g.rule.input_first {
            self.stage_of(l.parent(g.input as int)) is Some
        } else {
            &&& self.stage_of(l.parent(g.input as int)) matches Some(s) ==> s == StageId(
                g.rule.input_stage as nat,
            )
            &&& self.stage_of(l.parent(g.rule.across as int)) matches Some(s) ==> output_at(g, s)
            &&& self.stage_of(l.parent(g.rule.within as int)) matches Some(s) ==> output_at(g, s)
            &&& self.stage_of(l.parent(g.rule.across as int)) is None && self.stage_of(
                l.parent(g.rule.within as int),
            ) is None ==> self.stage_of(l.parent(g.input as int)) is Some
        }
    }

    /// The stage of the live step that `t` names, `None` at a root: one array access.
    fn known_stage(&self, t: &StepHandle) -> (r: Result<Option<u64>, CallRefusal>)
        requires
            self.inv(),
        ensures
            r matches Ok(x) ==> self.stage_of(*t) == (match x {
                Some(x) => Some(StageId(x as nat)),
                None => None,
            }),
            r matches Err(why) ==> !(why is Faulted),
    {
        let Some(line) = self.find(t) else {
            return Err(CallRefusal::NotLive);
        };
        proof {
            assert(self.live_step_ok(self.slots@[t.slot as int].step->0));
        }
        if line.is_root() {
            return Ok(None);
        }
        match self.slots.read_layout().read_stage_of_kind(line.kind) {
            Some(x) => Ok(Some(x)),
            None => Err(CallRefusal::Unsupported),
        }
    }

    /// Tests [`Lineage::goes_on_ok`] for a link that takes in nothing, and accepts every other
    /// link: three array accesses.
    pub(super) fn check_goes_on(&self, l: &StepsToLink) -> (r: Result<(), CallRefusal>)
        requires
            self.inv(),
            shape_ok(self.schema(), *l),
        ensures
            r is Ok ==> (l.take is Parent ==> self.goes_on_ok(*l)),
            r matches Err(why) ==> !(why is Faulted),
    {
        match &l.take {
            LinkInputs::Parent => {},
            _ => return Ok(()),
        }
        let g = &self.schema.rule;
        let input = self.known_stage(l.parents[self.schema.input].1[0])?;
        if g.input_first {
            return if input.is_some() {
                Ok(())
            } else {
                Err(CallRefusal::BadBinding)
            };
        }
        let across = self.known_stage(l.parents[g.across].1[0])?;
        let within = self.known_stage(l.parents[g.within].1[0])?;
        if let Some(s) = input {
            if s != g.input_stage {
                return Err(CallRefusal::BadBinding);
            }
        }
        if let Some(s) = across {
            if s != g.first_stage && s != g.stage {
                return Err(CallRefusal::BadBinding);
            }
        }
        if let Some(s) = within {
            if s != g.first_stage && s != g.stage {
                return Err(CallRefusal::BadBinding);
            }
        }
        if across.is_none() && within.is_none() && input.is_none() {
            return Err(CallRefusal::BadBinding);
        }
        Ok(())
    }

    /// Steps keep their stages when the step graph only grows, so the link stays one that may be
    /// made.
    pub(super) proof fn lemma_goes_on_kept(old: Lineage, new: Lineage, l: StepsToLink)
        requires
            old.inv(),
            shape_ok(old.schema(), l),
            old.live_ok(l),
            old.goes_on_ok(l),
            new.schema() == old.schema(),
            old.step_graph().steps.is_prefix_of(new.step_graph().steps),
            forall|k: int|
                0 <= k < l.parents@.len() ==> new.fact_of(#[trigger] l.parent(k)) == old.fact_of(
                    l.parent(k),
                ),
        ensures
            new.goes_on_ok(l),
    {
        let g = old.schema();
        Lineage::lemma_shape(g, l);
        assert forall|k: int| 0 <= k < l.parents@.len() implies new.stage_of(#[trigger] l.parent(k))
            == old.stage_of(l.parent(k)) by {
            assert(old.fact(l.parent(k)) is Some);
            if old.fact_of(l.parent(k)).step is Some {
                old.lemma_step_in_run(l.parent(k));
            }
        }
        assert(new.stage_of(l.parent(g.input as int)) == old.stage_of(l.parent(g.input as int)));
        assert(new.stage_of(l.parent(g.rule.across as int)) == old.stage_of(
            l.parent(g.rule.across as int),
        ));
        assert(new.stage_of(l.parent(g.rule.within as int)) == old.stage_of(
            l.parent(g.rule.within as int),
        ));
    }

    // ------------------------------------------------------------ Kept by a link
    /// The stage of a step that a fed or parent link follows: an output stage, or that of the
    /// request's last input step, which is an output stage too when the first output step takes in
    /// the last input token.
    proof fn lemma_after_stage(&self, l: StepsToLink, kk: int)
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
                let g = self.schema();
                let p = self.fact_of(l.parent(kk)).step->Some_0;
                let st = self.step_graph().steps[p.0 as int].stage;
                &&& p.0 < self.step_graph().steps.len()
                &&& output_at(g, st) || !g.rule.input_first && st == StageId(
                    g.rule.input_stage as nat,
                )
            }),
    {
        let g = self.schema();
        let t = self.known_requests@;
        let q = self.from_req(l);
        let p = self.fact_of(l.parent(kk)).step->Some_0;
        self.lemma_after_ends(l);
        self.lemma_parent_known(l, kk);
        lemma_record_len(self.slots@, t, self.step_graph@, g);
        self.lemma_kept();
        if t.reqs[q].last == Some(p) {
            lemma_record_reqs_ok(self.slots@, t, self.step_graph@, g);
            reveal(requests_ok);
            assert(req_ok(t, q));
            reveal(steps_ok);
            assert(step_ok(self.seen(), schema_links(g), t, p));
            reveal(step_ok);
            reveal(schema_links);
            if g.rule.input_first {
                self.lemma_last_first(q);
            }
        } else {
            reveal(step_stages_ok);
            reveal(non_client_steps_give_output);
            assert(line(t.steps, p).req is Some);
        }
    }

    /// The stage of the step that an input link follows on the input edge: one that takes in an
    /// input token.
    proof fn lemma_input_stage(&self, l: StepsToLink)
        requires
            self.inv(),
            self.live_ok(l),
            shape_ok(self.schema(), l),
            self.inputs_continue_request(l),
            l.take is Input,
            self.fact_of(l.parent(self.schema().input as int)).step is Some,
        ensures
            ({
                let p = self.fact_of(l.parent(self.schema().input as int)).step->Some_0;
                &&& p.0 < self.step_graph().steps.len()
                &&& step_graph_row_stage(
                    schema_links(self.schema()),
                    self.step_graph().steps[p.0 as int].stage,
                )
            }),
    {
        let g = self.schema();
        let t = self.known_requests@;
        Lineage::lemma_shape(g, l);
        let u = l.parent(g.input as int);
        assert(self.fact(u) is Some);
        let p = self.fact_of(u).step->Some_0;
        self.lemma_step_in_run(u);
        self.lemma_chain_line(u);
        let c = self.fact_of(u).chain;
        assert(line(t.steps, c[c.len() - 1]).token is Some);
        self.lemma_kept();
        reveal(steps_ok);
        assert(step_ok(self.seen(), schema_links(g), t, p));
        reveal(step_ok);
    }

    /// The stage of new step `j`: one of the rule's; one that takes in an input token when the link
    /// brings tokens; an output stage when the link follows the whole input.
    proof fn lemma_new_stage(&self, l: StepsToLink, j: int, lk: LinksV)
        requires
            schema_links(self.schema()) == step_graph_links(lk),
            self.inputs_continue_request(l),
        ensures
            rule_stage(lk, self.stage_after(l, j)),
            !(l.take is Parent) ==> token_stage(lk, self.stage_after(l, j)),
            !(l.take is Input) ==> output_at(self.schema(), self.stage_after(l, j)),
            l.take is Parent ==> self.stage_after(l, j) == lk.stage || !lk.input_first
                && self.stage_after(l, j) == lk.first_stage,
    {
        reveal(schema_links);
        lemma_step_graph_links(lk);
    }

    /// `may_follow` of new step `j` of an input or fed link and its parent `p` on edge `e`: the
    /// step before it in the link, or the link's parent on the input edge, and on the feed edge
    /// when its token is on the GPU only. On every other edge the link has the root.
    proof fn lemma_row_follows(&self, l: StepsToLink, j: int, lk: LinksV, kk: int)
        requires
            self.inv(),
            self.live_ok(l),
            shape_ok(self.schema(), l),
            self.inputs_continue_request(l),
            self.parents_ok(l),
            links_of(self.schema(), lk),
            !(l.take is Parent),
            0 <= j < new_steps(self.schema(), l),
            0 <= kk < l.parents@.len(),
        ensures
            ({
                let d2 = self.step_graph_after(l);
                parent(
                    d2,
                    StepId((self.step_graph().steps.len() + j) as nat),
                    edge(self.schema(), kk),
                ) matches Some(p) ==> may_follow(
                    lk,
                    self.stage_after(l, j),
                    edge(self.schema(), kk),
                    d2.steps[p.0 as int].stage,
                )
            }),
    {
        let g = self.schema();
        let e = edge(g, kk);
        let d2 = self.step_graph_after(l);
        reveal(links_of);
        reveal(schema_links);
        lemma_step_graph_links(lk);
        Lineage::lemma_schema_parts(g);
        Lineage::lemma_shape(g, l);
        self.lemma_new_parent_at(l, j, kk);
        self.lemma_new_stage(l, j, lk);
        self.lemma_step_graph_after_at(l, j);
        reveal(may_follow);
        assert(e != lk.load_edge);
        if j > 0 && g.edges@[kk].chains {
            self.lemma_new_stage(l, j - 1, lk);
            self.lemma_step_graph_after_at(l, j - 1);
        } else if kk == g.input {
            if self.fact_of(l.parent(kk)).step is Some {
                if l.take is Input {
                    self.lemma_input_stage(l);
                } else {
                    self.lemma_after_stage(l, kk);
                }
            }
        } else if from_step(l) && g.feeds_on(kk) {
            // The step reads, on the GPU, the output of the step that it follows: that step is of
            // an output stage.
            assert(self.other_parent_ok(l, l.parent(kk), kk));
            self.lemma_after_stage(l, kk);
        } else {
            assert(self.other_parent_ok(l, l.parent(kk), kk));
            assert(self.fact_of(l.parent(kk)).step is None);
        }
    }

    /// `may_follow` of the new step of a link that takes in no input token and its parent on edge
    /// `kk`.
    proof fn lemma_goes_on_follows(&self, l: StepsToLink, lk: LinksV, kk: int)
        requires
            self.inv(),
            self.live_ok(l),
            shape_ok(self.schema(), l),
            self.inputs_continue_request(l),
            self.parents_ok(l),
            links_of(self.schema(), lk),
            l.take is Parent,
            0 <= kk < l.parents@.len(),
        ensures
            ({
                let d2 = self.step_graph_after(l);
                parent(
                    d2,
                    StepId(self.step_graph().steps.len()),
                    edge(self.schema(), kk),
                ) matches Some(p) ==> may_follow(
                    lk,
                    self.stage_after(l, 0),
                    edge(self.schema(), kk),
                    d2.steps[p.0 as int].stage,
                )
            }),
    {
        let g = self.schema();
        let e = edge(g, kk);
        reveal(links_of);
        reveal(schema_links);
        lemma_step_graph_links(lk);
        Lineage::lemma_schema_parts(g);
        Lineage::lemma_shape(g, l);
        self.lemma_new_parent_at(l, 0, kk);
        self.lemma_new_stage(l, 0, lk);
        self.lemma_step_graph_after_at(l, 0);
        assert(e != lk.load_edge);
        if self.fact_of(l.parent(kk)).step is Some {
            self.lemma_after_stage(l, kk);
            if !lk.input_first {
                assert(self.goes_on_ok(l));
                // An edge's id names one edge of the graph.
                assert(e == lk.input_edge ==> kk == g.input);
                assert(e == lk.across ==> kk == g.rule.across);
                assert(e == lk.within ==> kk == g.rule.within);
            }
            reveal(may_follow);
        }
    }

    /// `steps_follow` of new step `j`, on edge `e`.
    proof fn lemma_new_follows(&self, l: StepsToLink, j: int, lk: LinksV, e: EdgeId)
        requires
            self.inv(),
            self.live_ok(l),
            shape_ok(self.schema(), l),
            self.inputs_continue_request(l),
            self.parents_ok(l),
            links_of(self.schema(), lk),
            0 <= j < new_steps(self.schema(), l),
        ensures
            ({
                let d2 = self.step_graph_after(l);
                parent(d2, StepId((self.step_graph().steps.len() + j) as nat), e) matches Some(p)
                    ==> if e == lk.load_edge {
                    d2.steps[p.0 as int].stage == lk.load_stage
                } else {
                    follows(lk, self.stage_after(l, j), e, d2.steps[p.0 as int].stage)
                }
            }),
    {
        let g = self.schema();
        let d2 = self.step_graph_after(l);
        let s = StepId((self.step_graph().steps.len() + j) as nat);
        if parent(d2, s, e) is Some {
            reveal(links_of);
            reveal(schema_links);
            lemma_step_graph_links(lk);
            Lineage::lemma_schema_parts(g);
            Lineage::lemma_shape(g, l);
            self.lemma_new_parent_edge(l, j, e);
            lemma_value_edges_same(g, lk, e);
            if e == lk.load_edge {
                lemma_load_no_value(g);
                self.lemma_load(StepId(0));
                self.lemma_step_graph_after_at(l, j);
                self.lemma_linked_parent(l, j, e);
            } else if is_value_kind_edge(g, e) {
                self.lemma_new_value_follows(l, j, lk, e);
            } else {
                let kk = choose|kk: int| 0 <= kk < l.parents@.len() && e == edge(g, kk);
                if l.take is Parent {
                    self.lemma_goes_on_follows(l, lk, kk);
                } else {
                    self.lemma_row_follows(l, j, lk, kk);
                }
            }
        }
    }

    /// **A link keeps `steps_follow`**: every old step keeps its stage and its parents.
    proof fn lemma_follow_link(&self, l: StepsToLink, lk: LinksV)
        requires
            self.inv(),
            self.live_ok(l),
            shape_ok(self.schema(), l),
            self.inputs_continue_request(l),
            self.parents_ok(l),
            links_of(self.schema(), lk),
        ensures
            steps_follow(self.step_graph_after(l), lk),
    {
        let d = self.step_graph();
        let d2 = self.step_graph_after(l);
        let base = d.steps.len();
        self.lemma_steps_follow(lk);
        Lineage::lemma_shape(self.schema(), l);
        self.lemma_step_graph_after_at(l, 0);
        assert(schema_links(self.schema()) == step_graph_links(lk)) by {
            reveal(links_of);
        }
        reveal(steps_follow);
        assert forall|s: int| 0 <= s < d2.steps.len() implies (#[trigger] d2.steps[s]).stage
            == lk.load_stage || rule_stage(lk, d2.steps[s].stage) || value_stage(
            lk,
            d2.steps[s].stage,
        ) by {
            if s < base {
                assert(d2.steps[s] == d.steps[s]);
            } else {
                self.lemma_step_graph_after_at(l, s - base);
                self.lemma_new_stage(l, s - base, lk);
            }
        }
        assert forall|s: StepId, e: EdgeId| s.0 < d2.steps.len() implies (#[trigger] parent(
            d2,
            s,
            e,
        ) matches Some(p) ==> if e == lk.load_edge {
            d2.steps[p.0 as int].stage == lk.load_stage
        } else {
            follows(lk, d2.steps[s.0 as int].stage, e, d2.steps[p.0 as int].stage)
        }) by {
            if s.0 < base {
                lemma_parent_prefix(d, d2, s, e);
                if let Some(p) = parent(d, s, e) {
                    assert(d2.steps[p.0 as int] == d.steps[p.0 as int]);
                    assert(d2.steps[s.0 as int] == d.steps[s.0 as int]);
                }
            } else {
                self.lemma_step_graph_after_at(l, s.0 - base);
                self.lemma_new_follows(l, s.0 - base, lk, e);
            }
        }
        self.lemma_load_after(l);
        if self.schema().values@.len() == 0 {
            self.lemma_no_value_linked(l);
            reveal(steps_lone);
        } else {
            self.lemma_link_group_stage(l);
        }
    }

    /// On the edge of a kind of value a new step follows a step of that kind's stage.
    proof fn lemma_new_value_follows(&self, l: StepsToLink, j: int, lk: LinksV, e: EdgeId)
        requires
            self.inv(),
            self.live_ok(l),
            shape_ok(self.schema(), l),
            links_of(self.schema(), lk),
            0 <= j < new_steps(self.schema(), l),
            is_value_kind_edge(self.schema(), e),
        ensures
            parent(
                self.step_graph_after(l),
                StepId((self.step_graph().steps.len() + j) as nat),
                e,
            ) matches Some(p) ==> follows_value(
                lk,
                e,
                self.step_graph_after(l).steps[p.0 as int].stage,
            ),
    {
        let (g, t) = (self.schema(), self.known_requests());
        self.lemma_step_graph_after_at(l, j);
        self.lemma_linked_parent(l, j, e);
        lemma_link_kinds(g);
        reveal(links_of);
        lemma_step_graph_links(lk);
        if self.linked_parents(l, j).contains_key(e) {
            let p = self.linked_parents(l, j)[e];
            let k = choose|k: int| #[trigger]
                self.reads_on(l, j, k, e) && self.value_step_read_by_new(l, j, k) == Some(p);
            let n = keys::number_of(g.links(), self.key_new(l, j)->0, k)->0;
            self.lemma_held_by(k as nat, n);
            record::lemma_record_len(self.slots@, t, self.step_graph(), g);
            self.lemma_values();
            lemma_values_at(self.step_graph(), schema_links(g), t, p);
            reveal(holds_alone);
            assert(lk.aux_input_kinds[k].edge == e && lk.aux_input_kinds[k].stage
                == self.step_graph().steps[p.0 as int].stage) by {
                let vs = keys::value_links(lk);
                assert(vs == g.links() && vs.len() == lk.aux_input_kinds.len());
                assert(vs[k].edge == lk.aux_input_kinds[k].edge && vs[k].stage
                    == lk.aux_input_kinds[k].stage);
            }
        }
    }

    /// New step `j` of a link is a client step, or it gives an output.
    proof fn lemma_output_new(&self, l: StepsToLink, j: int)
        requires
            self.inv(),
            self.live_ok(l),
            shape_ok(self.schema(), l),
            self.inputs_continue_request(l),
            0 <= j < new_steps(self.schema(), l),
        ensures
            ({
                let ln = line(
                    self.record_after(l).steps,
                    StepId((self.step_graph().steps.len() + j) as nat),
                );
                ln.is_client() || output_at(self.schema(), self.stage_after(l, j))
            }),
    {
        self.lemma_new_line_at(l, j);
    }

    /// A link keeps [`non_client_steps_give_output`].
    proof fn lemma_outputs_link(&self, l: StepsToLink)
        requires
            self.inv(),
            self.live_ok(l),
            shape_ok(self.schema(), l),
            self.inputs_continue_request(l),
        ensures
            non_client_steps_give_output(
                self.step_graph_after(l),
                self.schema(),
                self.record_after(l),
            ),
    {
        let g = self.schema();
        let t = self.known_requests@;
        let t2 = self.record_after(l);
        let d = self.step_graph();
        let d2 = self.step_graph_after(l);
        let base = d.steps.len();
        Lineage::lemma_shape(g, l);
        self.lemma_step_graph_after_at(l, 0);
        self.lemma_new_line_at(l, 0);
        assert(non_client_steps_give_output(d, g, t)) by {
            reveal(step_stages_ok);
        }
        reveal(non_client_steps_give_output);
        assert forall|s: StepId|
            s.0 < d2.steps.len() && (#[trigger] line(t2.steps, s)).req is Some && !line(
                t2.steps,
                s,
            ).is_client() implies output_at(g, d2.steps[s.0 as int].stage) by {
            if s.0 < base {
                assert(t2.steps[s.0 as int] == t.steps[s.0 as int]);
                assert(line(t.steps, s) == line(t2.steps, s));
                assert(d2.steps[s.0 as int] == d.steps[s.0 as int]);
            } else {
                let j = s.0 - base;
                assert(s == StepId((base + j) as nat));
                self.lemma_output_new(l, j);
                self.lemma_step_graph_after_at(l, j);
            }
        }
    }

    /// The new step of a link that takes in no input token, with the root on both edges of records:
    /// it follows the request's last input step, so it is of the first output stage.
    proof fn lemma_round_new(&self, l: StepsToLink)
        requires
            self.inv(),
            self.live_ok(l),
            shape_ok(self.schema(), l),
            self.inputs_continue_request(l),
            self.parents_ok(l),
            l.take is Parent,
            !self.schema().rule.input_first,
            self.fact_of(l.parent(self.schema().rule.across as int)).step is None,
            self.fact_of(l.parent(self.schema().rule.within as int)).step is None,
        ensures
            self.fact_of(l.parent(self.schema().input as int)).step is Some,
            self.stage_after(l, 0) == StageId(self.schema().rule.first_stage as nat),
    {
        let g = self.schema();
        Lineage::lemma_shape(g, l);
        assert(self.goes_on_ok(l));
        self.lemma_after_input(l, g.input as int);
        self.lemma_live_parent(l, g.input as int);
        self.lemma_step_in_run(l.parent(g.input as int));
    }

    /// A new step `s` of `l` without an input token: only a link that takes in none adds one, and
    /// it adds one step.
    proof fn lemma_new_step_without_input(&self, l: StepsToLink, s: StepId)
        requires
            self.inv(),
            self.live_ok(l),
            shape_ok(self.schema(), l),
            self.inputs_continue_request(l),
            self.step_graph().steps.len() <= s.0 < self.step_graph().steps.len() + new_steps(
                self.schema(),
                l,
            ),
            line(self.record_after(l).steps, s).token is None,
        ensures
            l.take is Parent,
            s == StepId(self.step_graph().steps.len()),
            self.step_graph_after(l).steps[s.0 as int].stage == self.stage_after(l, 0),
    {
        let j = s.0 - self.step_graph().steps.len();
        assert(s == StepId((self.step_graph().steps.len() + j) as nat));
        self.lemma_new_line_at(l, j);
    }

    /// The parents of the first new step of `l` on the edges of records and on the input edge are
    /// those that the link names.
    proof fn lemma_round_edges(&self, l: StepsToLink)
        requires
            self.inv(),
            self.live_ok(l),
            shape_ok(self.schema(), l),
        ensures
            ({
                let g = self.schema();
                let (d2, s) = (self.step_graph_after(l), StepId(self.step_graph().steps.len()));
                &&& parent(d2, s, edge(g, g.rule.across as int)) == self.fact_of(
                    l.parent(g.rule.across as int),
                ).step
                &&& parent(d2, s, edge(g, g.rule.within as int)) == self.fact_of(
                    l.parent(g.rule.within as int),
                ).step
                &&& parent(d2, s, edge(g, g.input as int)) == self.fact_of(
                    l.parent(g.input as int),
                ).step
            }),
    {
        let g = self.schema();
        Lineage::lemma_shape(g, l);
        self.lemma_new_parent_at(l, 0, g.rule.across as int);
        self.lemma_new_parent_at(l, 0, g.rule.within as int);
        self.lemma_new_parent_at(l, 0, g.input as int);
    }

    /// [`rounds_begin`] of a new step `s` of `l`.
    proof fn lemma_round_new_at(&self, l: StepsToLink, s: StepId)
        requires
            self.inv(),
            self.live_ok(l),
            shape_ok(self.schema(), l),
            self.inputs_continue_request(l),
            self.parents_ok(l),
            !self.schema().rule.input_first,
            self.step_graph().steps.len() <= s.0 < self.step_graph().steps.len() + new_steps(
                self.schema(),
                l,
            ),
            line(self.record_after(l).steps, s).token is None,
            parent(
                self.step_graph_after(l),
                s,
                edge(self.schema(), self.schema().rule.across as int),
            ) is None,
            parent(
                self.step_graph_after(l),
                s,
                edge(self.schema(), self.schema().rule.within as int),
            ) is None,
        ensures
            parent(
                self.step_graph_after(l),
                s,
                edge(self.schema(), self.schema().input as int),
            ) is Some,
            self.step_graph_after(l).steps[s.0 as int].stage == StageId(
                self.schema().rule.first_stage as nat,
            ),
    {
        self.lemma_new_step_without_input(l, s);
        self.lemma_round_edges(l);
        self.lemma_round_new(l);
    }

    /// A link keeps [`rounds_begin`].
    proof fn lemma_rounds_link(&self, l: StepsToLink)
        requires
            self.inv(),
            self.live_ok(l),
            shape_ok(self.schema(), l),
            self.inputs_continue_request(l),
            self.parents_ok(l),
        ensures
            rounds_begin(self.step_graph_after(l), self.schema(), self.record_after(l)),
    {
        let g = self.schema();
        let t = self.known_requests@;
        let t2 = self.record_after(l);
        let d = self.step_graph();
        let d2 = self.step_graph_after(l);
        Lineage::lemma_shape(g, l);
        self.lemma_step_graph_after_at(l, 0);
        self.lemma_new_line_at(l, 0);
        assert(rounds_begin(d, g, t)) by {
            reveal(step_stages_ok);
        }
        if g.rule.input_first {
            reveal(rounds_begin);
        } else {
            let (across, within, input) = (
                edge(g, g.rule.across as int),
                edge(g, g.rule.within as int),
                edge(g, g.input as int),
            );
            assert forall|s: StepId|
                d.steps.len() <= s.0 < d2.steps.len() && (#[trigger] line(
                    t2.steps,
                    s,
                )).token is None && parent(d2, s, across) is None && parent(
                    d2,
                    s,
                    within,
                ) is None implies parent(d2, s, input) is Some && d2.steps[s.0 as int].stage
                == StageId(g.rule.first_stage as nat) by {
                self.lemma_round_new_at(l, s);
            }
            lemma_rounds_grow(d, d2, g, t, t2);
        }
    }

    /// A link keeps [`fillers_given`]: only a link whose token is on the GPU names a step on the
    /// feed edge.
    proof fn lemma_fillers_link(&self, l: StepsToLink)
        requires
            self.inv(),
            self.live_ok(l),
            shape_ok(self.schema(), l),
            self.inputs_continue_request(l),
            self.parents_ok(l),
        ensures
            fillers_given(self.step_graph_after(l), self.schema(), self.record_after(l)),
    {
        let (g, gl, n) = (
            self.schema(),
            schema_links(self.schema()),
            self.step_graph().steps.len(),
        );
        let (t2, d2) = (self.record_after(l), self.step_graph_after(l));
        Lineage::lemma_shape(g, l);
        Lineage::lemma_schema_parts(g);
        self.lemma_step_graph_after_at(l, 0);
        self.lemma_new_line_at(l, 0);
        assert(fillers_given(self.step_graph(), g, self.known_requests@)) by {
            reveal(step_stages_ok);
        }
        reveal(fillers_given);
        assert forall|s: StepId| #[trigger] step_graph_feed_parent(d2, gl, s) is Some implies line(
            t2.steps,
            s,
        ).fed && line(t2.steps, s).token is Some && fed_from_own_step(d2, g, t2, s) by {
            let f = g.rule.feed->0;
            assert(g.rule.feed is Some && gl.feed == Some(edge(g, f.at as int))) by {
                reveal(schema_links);
            }
            if s.0 < n {
                lemma_parent_prefix(self.step_graph(), d2, s, edge(g, f.at as int));
                assert(step_graph_feed_parent(self.step_graph(), gl, s) is Some);
                assert(t2.steps[s.0 as int] == self.known_requests@.steps[s.0 as int]);
                assert(fed_from_own_step(self.step_graph(), g, self.known_requests@, s));
                lemma_parent_prefix(self.step_graph(), d2, s, gl.input_edge);
                let p = step_graph_feed_parent(self.step_graph(), gl, s)->0;
                assert(t2.steps[p.0 as int] == self.known_requests@.steps[p.0 as int]);
            } else {
                let j = s.0 - n;
                self.lemma_new_line_at(l, j);
                self.lemma_new_parent_at(l, j, f.at as int);
                if l.take is Parent {
                    reveal(Lineage::feed_at_root);
                } else {
                    assert(self.other_parent_ok(l, l.parent(f.at as int), f.at as int));
                }
                assert(from_step(l));
                // One new step, on the step that both edges name, which is of the same request.
                let i = g.input as int;
                assert(gl.input_edge == edge(g, i)) by {
                    reveal(schema_links);
                }
                self.lemma_new_parent_at(l, j, i);
                let x = self.slots@[l.parent(i).slot as int].step->0;
                assert(self.live_step_ok(x));
                assert(live_step_tied(x, self.known_requests@, g)) by {
                    reveal(record_ok);
                }
                assert(self.fact_of(l.parent(i)).step == x.step && self.fact_of(l.parent(i)).req
                    == x.req);
                assert(self.new_line(l, j).req == Some(self.from_req(l)));
            }
        }
    }

    /// **A link keeps [`step_stages_ok`].**
    pub(super) proof fn lemma_stages_link(&self, l: StepsToLink)
        requires
            self.inv(),
            self.live_ok(l),
            shape_ok(self.schema(), l),
            self.inputs_continue_request(l),
            self.parents_ok(l),
        ensures
            step_stages_ok(self.step_graph_after(l), self.schema(), self.record_after(l)),
    {
        self.lemma_outputs_link(l);
        self.lemma_rounds_link(l);
        self.lemma_fillers_link(l);
        assert forall|lk: LinksV| #[trigger] links_of(self.schema(), lk) implies steps_follow(
            self.step_graph_after(l),
            lk,
        ) by {
            self.lemma_follow_link(l, lk);
        }
        reveal(step_stages_ok);
    }

    // ------------------------------------------------------------ Where a request's output steps
    // begin
    /// What the lemmas below read of the rule at `lk`: its edges and stages are the graph's. A rule
    /// whose first output step takes in no input token feeds no step, has its input edge apart from
    /// the edges of records, and reads no load step over any of the three.
    pub(super) proof fn lemma_links_parts(&self, lk: LinksV)
        requires
            self.inv(),
            links_of(self.schema(), lk),
        ensures
            ({
                let g = self.schema();
                let gl = schema_links(g);
                &&& lk.across == edge(g, g.rule.across as int) && lk.within == edge(
                    g,
                    g.rule.within as int,
                )
                &&& lk.input_edge == edge(g, g.input as int) && input_edge(g) == Some(lk.input_edge)
                &&& lk.input_first == g.rule.input_first && lk.first_stage == StageId(
                    g.rule.first_stage as nat,
                )
                &&& lk.stage == StageId(g.rule.stage as nat) && lk.input_stage == StageId(
                    g.rule.input_stage as nat,
                )
                &&& gl == step_graph_links(lk)
                &&& lk.load_edge != lk.across && lk.load_edge != lk.within && lk.load_edge
                    != lk.input_edge
                &&& !lk.input_first ==> !lk.fed && lk.feed is None && lk.across != lk.input_edge
                    && lk.within != lk.input_edge
            }),
    {
        reveal(links_of);
        reveal(schema_links);
        lemma_step_graph_links(lk);
        Lineage::lemma_schema_parts(self.schema());
    }

    /// For step `s` of a request, which is no client step or is the request's last input step: the
    /// request has its last input step, at or before `s`, and owns `s`.
    proof fn lemma_step_owned(&self, lk: LinksV, s: StepId)
        requires
            self.inv(),
            links_of(self.schema(), lk),
            s.0 < self.step_graph().steps.len(),
            line(self.known_requests().steps, s).req is Some,
            line(self.known_requests().steps, s).is_client() ==> self.known_requests().reqs[line(
                self.known_requests().steps,
                s,
            ).req->0].last == Some(s),
        ensures
            ({
                let t = self.known_requests();
                let ln = line(t.steps, s);
                let q = ln.req->0;
                &&& t.steps.len() == self.step_graph().steps.len()
                &&& t.reqs.contains_key(q)
                &&& t.reqs[q].last matches Some(x) && x.0 <= s.0 && (!ln.is_client() ==> x.0 < s.0)
                    && line(t.steps, x).client_of(q) && own_steps_of(
                    t,
                    self.step_graph(),
                    lk.input_edge,
                    q,
                    x,
                ).contains(s)
            }),
    {
        let g = self.schema();
        let d = self.step_graph();
        let t = self.known_requests();
        let e = lk.input_edge;
        let q = line(t.steps, s).req->0;
        self.lemma_links_parts(lk);
        lemma_record_len(self.slots@, t, d, g);
        lemma_record_reqs_ok(self.slots@, t, d, g);
        self.lemma_kept();
        assert(step_ok(self.seen(), schema_links(g), t, s)) by {
            reveal(steps_ok);
        }
        reveal(step_ok);
        let x = t.reqs[q].last->0;
        assert(req_ok(t, q)) by {
            reveal(requests_ok);
        }
        let c = edge_chain(d, e, x);
        lemma_chain_rises(d, e, x);
        if line(t.steps, s).is_client() {
            assert(c[c.len() - 1] == s);
            lemma_client_base(t, d, e, x);
        } else if c.contains(s) {
            // The chain that ends at the last input step holds no later step.
            let i = choose|i: int| 0 <= i < c.len() && c[i] == s;
            assert(i < c.len() - 1 ==> c[i].0 < c[c.len() - 1].0);
        }
    }

    /// Where the first output step takes in no input token, a step of a request that is no client
    /// step took in none, and is of an output stage.
    proof fn lemma_round_step_without_input(&self, lk: LinksV, s: StepId)
        requires
            self.inv(),
            links_of(self.schema(), lk),
            !lk.input_first && lk.input_stage != lk.first_stage && lk.input_stage != lk.stage,
            s.0 < self.step_graph().steps.len(),
            line(self.known_requests().steps, s).req is Some && !line(
                self.known_requests().steps,
                s,
            ).is_client(),
        ensures
            line(self.known_requests().steps, s).token is None,
            self.step_graph().steps[s.0 as int].stage != lk.input_stage,
            output_stage(lk, self.step_graph().steps[s.0 as int].stage),
    {
        let g = self.schema();
        let d = self.step_graph();
        let t = self.known_requests();
        self.lemma_links_parts(lk);
        lemma_step_graph_links(lk);
        self.lemma_kept();
        assert(step_ok(self.seen(), schema_links(g), t, s)) by {
            reveal(steps_ok);
        }
        reveal(step_ok);
        reveal(step_stages_ok);
        reveal(non_client_steps_give_output);
    }

    /// The parent `p`, on one of the rule's three edges, of a step that is no client step, where
    /// the first output step takes in no input token: on an edge of records it is another such
    /// step; on the input edge it is the request's last input step.
    proof fn lemma_round_parent(&self, lk: LinksV, s: StepId, e: EdgeId, p: StepId)
        requires
            self.inv(),
            links_of(self.schema(), lk),
            !lk.input_first && lk.input_stage != lk.first_stage && lk.input_stage != lk.stage,
            s.0 < self.step_graph().steps.len(),
            line(self.known_requests().steps, s).req is Some && !line(
                self.known_requests().steps,
                s,
            ).is_client(),
            e == lk.across || e == lk.within || e == lk.input_edge,
            parent(self.step_graph(), s, e) == Some(p),
        ensures
            ({
                let t = self.known_requests();
                let q = line(t.steps, s).req->0;
                &&& p.0 < s.0
                &&& if e == lk.input_edge {
                    t.reqs[q].last == Some(p)
                } else {
                    line(t.steps, p).req == Some(q) && !line(t.steps, p).is_client()
                }
            }),
    {
        let g = self.schema();
        let d = self.step_graph();
        let t = self.known_requests();
        let q = line(t.steps, s).req->0;
        self.lemma_links_parts(lk);
        lemma_step_graph_links(lk);
        self.lemma_step_owned(lk, s);
        self.lemma_round_step_without_input(lk, s);
        self.lemma_kept();
        assert(step_ok(self.seen(), schema_links(g), t, s) && step_ok(
            self.seen(),
            schema_links(g),
            t,
            p,
        )) by {
            reveal(steps_ok);
        }
        reveal(step_ok);
        // Such a rule has no feed edge, so the seen graph is the run's.
        lemma_seen_none(d, schema_links(g), self.learned());
        assert(q_parent_ok(d, schema_links(g), t, q, e, p)) by {
            reveal(q_parents_ok);
        }
        self.lemma_steps_follow(lk);
        assert(may_follow(lk, d.steps[s.0 as int].stage, e, d.steps[p.0 as int].stage)) by {
            lemma_value_edges_same(g, lk, e);
            lemma_edge_no_value(g, g.rule.across as int);
            lemma_edge_no_value(g, g.rule.within as int);
            lemma_edge_no_value(g, g.input as int);
            reveal(steps_follow);
        }
        reveal(may_follow);
        if nonclient_of(t, q, p) {
            self.lemma_round_step_without_input(lk, p);
        }
    }

    /// Where the first output step takes in no input token: goes back over the edges of records
    /// from step `s`, no client step, to the request's first output step.
    proof fn lemma_round_back(&self, lk: LinksV, s: StepId) -> (f: StepId)
        requires
            self.inv(),
            links_of(self.schema(), lk),
            !lk.input_first && lk.input_stage != lk.first_stage && lk.input_stage != lk.stage,
            s.0 < self.step_graph().steps.len(),
            line(self.known_requests().steps, s).req is Some && !line(
                self.known_requests().steps,
                s,
            ).is_client(),
        ensures
            ({
                let t = self.known_requests();
                let q = line(t.steps, s).req->0;
                f.0 <= s.0 && t.reqs[q].last is Some && first_out_ok(
                    t,
                    self.step_graph(),
                    lk,
                    q,
                    t.reqs[q].last->0,
                    f,
                )
            }),
        decreases s.0,
    {
        let d = self.step_graph();
        self.lemma_links_parts(lk);
        self.lemma_step_owned(lk, s);
        if let Some(p) = parent(d, s, lk.across) {
            self.lemma_round_parent(lk, s, lk.across, p);
            self.lemma_round_back(lk, p)
        } else if let Some(p) = parent(d, s, lk.within) {
            self.lemma_round_parent(lk, s, lk.within, p);
            self.lemma_round_back(lk, p)
        } else {
            self.lemma_round_step_without_input(lk, s);
            assert(rounds_begin(d, self.schema(), self.known_requests())) by {
                reveal(step_stages_ok);
            }
            reveal(rounds_begin);
            assert(line(self.known_requests().steps, s).token is None);
            self.lemma_round_parent(lk, s, lk.input_edge, parent(d, s, lk.input_edge)->0);
            s
        }
    }

    /// **A request that has an output step has a first one, and owns that step.** `s`: a step of a
    /// request that is no client step, or the request's last input step where the first output step
    /// takes in the last input token. `f`: the request's first output step, at or before `s`.
    pub proof fn lemma_request_begun(&self, lk: LinksV, s: StepId) -> (f: StepId)
        requires
            self.inv(),
            links_of(self.schema(), lk),
            !lk.input_first ==> lk.input_stage != lk.first_stage && lk.input_stage != lk.stage,
            s.0 < self.step_graph().steps.len(),
            line(self.requests().steps, s).req is Some,
            line(self.requests().steps, s).is_client() ==> lk.input_first
                && self.requests().reqs[line(self.requests().steps, s).req->0].last == Some(s),
        ensures
            ({
                let t = self.requests();
                let q = line(t.steps, s).req->0;
                &&& t.reqs.contains_key(q)
                &&& t.reqs[q].last matches Some(x) && x.0 <= s.0 && f.0 <= s.0 && first_out_ok(
                    t,
                    self.step_graph(),
                    lk,
                    q,
                    x,
                    f,
                ) && own_steps_of(t, self.step_graph(), lk.input_edge, q, x).contains(s)
            }),
    {
        self.lemma_given();
        self.lemma_known_lines();
        let t = self.known_requests();
        assert(line_like(
            line(self.requests().steps, s),
            line(t.steps, s),
            self.learned().contains(s),
        ));
        let q = line(t.steps, s).req->0;
        self.lemma_links_parts(lk);
        self.lemma_step_owned(lk, s);
        let f = if lk.input_first {
            self.lemma_last_first(q);
            t.reqs[q].last->0
        } else {
            self.lemma_round_back(lk, s)
        };
        self.lemma_given_owns(lk, q, t.reqs[q].last->0, f);
        f
    }
}

// ---------------------------------------------------------------- Control
/// Control: a session of one request `q` with one input token, whose only other step follows the
/// input step, follows none between or inside records, and is of output stage `st`. Taken one by
/// one its stages are right. When `st` is the stage of a step that goes on, the request has an
/// output step but no first one, and `rounds_begin` refuses the state. Its twin at the first output
/// stage is accepted.
proof fn control_round_of_the_going_on_stage(
    g: StepSchema,
    q: ReqId,
    x: TensorDataV,
    rl: ReqLine,
    st: StageId,
)
    requires
        schema_ok(g),
        !g.rule.input_first && g.input != g.rule.across && g.input != g.rule.within,
        output_at(g, st),
    ensures
        ({
            let at_load = IMap::<EdgeId, StepId>::empty().insert(
                EdgeId(g.load_edge as nat),
                StepId(0),
            );
            let d = StepGraph {
                steps: seq![
                    load_step(g),
                    Step {
                        stage: StageId(g.rule.input_stage as nat),
                        parents: at_load,
                        last: StepId(1),
                    },
                    Step {
                        stage: st,
                        parents: at_load.insert(edge(g, g.input as int), StepId(1)),
                        last: StepId(2),
                    },
                ],
                group: edge(g, g.input as int),
            };
            let t = LineageLog {
                steps: seq![
                    first_record().steps[0],
                    StepLine {
                        req: Some(q),
                        token: Some(x),
                        fed: false,
                        took: Some(seq![x]),
                        base: StepId(1),
                        value: None,
                    },
                    StepLine {
                        req: Some(q),
                        token: None,
                        fed: false,
                        took: None,
                        base: StepId(2),
                        value: None,
                    },
                ],
                reqs: Map::empty().insert(q, ReqLine { last: Some(StepId(1)), ..rl }),
            };
            &&& non_client_steps_give_output(d, g, t)
            &&& forall|lk: LinksV| #[trigger] links_of(g, lk) ==> steps_follow(d, lk)
            &&& rounds_begin(d, g, t) == (st == StageId(g.rule.first_stage as nat))
        }),
{
    reveal(non_client_steps_give_output);
    reveal(rounds_begin);
    let at_load = IMap::<EdgeId, StepId>::empty().insert(EdgeId(g.load_edge as nat), StepId(0));
    let input = edge(g, g.input as int);
    let d = StepGraph {
        steps: seq![
            load_step(g),
            Step { stage: StageId(g.rule.input_stage as nat), parents: at_load, last: StepId(1) },
            Step { stage: st, parents: at_load.insert(input, StepId(1)), last: StepId(2) },
        ],
        group: input,
    };
    let t = LineageLog {
        steps: seq![
            first_record().steps[0],
            StepLine {
                req: Some(q),
                token: Some(x),
                fed: false,
                took: Some(seq![x]),
                base: StepId(1),
                value: None,
            },
            StepLine {
                req: Some(q),
                token: None,
                fed: false,
                took: None,
                base: StepId(2),
                value: None,
            },
        ],
        reqs: Map::empty().insert(q, ReqLine { last: Some(StepId(1)), ..rl }),
    };
    let (across, within) = (edge(g, g.rule.across as int), edge(g, g.rule.within as int));
    assert(input != EdgeId(g.load_edge as nat) && across != EdgeId(g.load_edge as nat) && within
        != EdgeId(g.load_edge as nat));
    assert(input != across && input != within);
    assert(parent(d, StepId(2), across) is None && parent(d, StepId(2), within) is None && parent(
        d,
        StepId(2),
        input,
    ) == Some(StepId(1)));
    assert(line(t.steps, StepId(2)).token is None && line(t.steps, StepId(1)).token is Some && line(
        t.steps,
        StepId(0),
    ).req is None);
    assert forall|lk: LinksV| #[trigger] links_of(g, lk) implies steps_follow(d, lk) by {
        lemma_value_edges_same(g, lk, input);
        lemma_edge_no_value(g, g.input as int);
        reveal(links_of);
        reveal(schema_links);
        reveal(steps_follow);
        reveal(may_follow);
        lemma_step_graph_links(lk);
    }
}

} // verus!
