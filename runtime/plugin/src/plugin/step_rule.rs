//! How a request advances: [`StepRule`], the engine's one trait for deciding which candidate steps
//! a request keeps, where it goes on from, and what its client gets. It is the only place where a
//! kind of output is defined.
//!
//! A record adds up to `width()` candidate steps to a request, in a chain or a tree.
//! [`StepRule::commit`] decides on the host, from what the record read and produced, which are
//! kept. The engine then drops every kept step whose tokens cannot be sent (`gated`), and
//! [`StepRule::cut`] turns the rest into a chunk. The rule's predicate `log_ok` speaks of the whole
//! delivery history (`Deliveries`), so a rule can tie each delivery to the ones before it; what the
//! client saw is that history's chunks (`sent`).
use super::tensor::{TensorData, TensorRef};
/// The lists of an [`Advance`]: one entry, which a rule of one step a record has, needs no heap.
pub use coral_collections::few::Few;
use coral_spec::model::value::TensorDataV;
use super::{Chunk, Request};
use coral_spec::serving::request::{ChunkV, Depth, ReqId};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::{ClientOutput, chain_ok, output_tokens_in_order};
#[cfg(verus_keep_ghost)]
use super::checkpoint::nats;
#[cfg(verus_keep_ghost)]
use super::tensor::tensors;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{
    ReqInput, ReqSpec, RequestMap, Served, feed_parent, follows, keeps_parents,
    requests_before_step,
};
#[cfg(verus_keep_ghost)]
use super::OutputLog;
#[cfg(verus_keep_ghost)]
use super::request_map::{
    reach::{
        committed_fed_ok,
        kept::{committed_closed, first_kept_steps},
    },
    starts_placed,
};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::DeploymentData;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::derived_links::{links_at_bases, output_kept, words_kept};
use coral_graph_ir::ids::NodeIx;
use coral_plan_ir::plugin::decode::DecodeSpec;
use coral_spec::serving::links::LinksV;
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::RuleIx;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::law::operator_semantics_of;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::links::{feeds, links_ok};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::links::LeafDependence;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::list::ids_distinct;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
use coral_graph_ir::plugin::op::OpList;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::Deployment;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{optimized_graph, SemanticsEnv, PlanInvocation};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::{Sem, Tensor};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::data::reference_node_id;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{StepGraph, ValueId};
#[cfg(verus_keep_ghost)]
use coral_theorems::optimization::graph::step_graph_extends;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::GraphNodeId;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::EdgeId;
use coral_spec::model::graph::StepId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::in_invocation;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::Run;
use vstd::prelude::*;

verus! {

/// The rows of `s` that `kept` names, in `kept`'s order.
// verus-lint: allow(no-new-open-spec): one row per name
pub open spec fn picked<T>(s: Seq<T>, kept: Seq<u32>) -> Seq<T> {
    Seq::new(kept.len(), |i: int| s[kept[i] as int])
}

// ---------------------------------------------------------------- Candidates and what is kept
/// One request's candidate steps in one finished record, parents before children; entry `j` of each
/// list is step `j`. Everything is borrowed from the record's readback, so building one copies and
/// allocates nothing.
pub struct Candidates<'a> {
    /// The request.
    pub req: ReqId,
    /// Where `up[j]` is `None`: the output committed at the step that step `j` follows. With
    /// several branches each has its own.
    pub last: &'a [Option<TensorRef<'a>>],
    /// The candidate that step `j` follows; `None` for a step the record was linked to.
    pub up: &'a [Option<u32>],
    /// `Some` exactly when the engine put values into the steps; then entry `j` is the token step
    /// `j` computed on. For a step fed on the device (`Links::feed`) that is the output of the step
    /// it follows, not the value in the leaf.
    pub fed: Option<&'a [TensorRef<'a>]>,
    /// What the run emitted at step `j`: one row of output, whatever the kind.
    pub outs: &'a [TensorRef<'a>],
    /// The record's row that holds step `j`'s carried state.
    pub rows: &'a [u32],
    /// The steps in the step graph.
    pub steps: Ghost<Seq<StepId>>,
}

/// [`Candidates`] as ghost data.
pub ghost struct GhostCandidates {
    /// The request.
    pub req: ReqId,
    /// The outputs committed before the steps that follow no candidate.
    pub last: Seq<Option<TensorDataV>>,
    /// The candidate each step follows.
    pub up: Seq<Option<u32>>,
    /// What the engine put into the steps.
    pub fed: Option<Seq<TensorDataV>>,
    /// What the run emitted at each step.
    pub outs: Seq<TensorDataV>,
    /// The record's row of each step's carried state.
    pub rows: Seq<u32>,
    /// The steps in the step graph.
    pub steps: Seq<StepId>,
}

/// The views of the outputs before a record's steps.
// verus-lint: allow(no-new-open-spec): the view of each entry
pub open spec fn last_views(s: Seq<Option<TensorRef<'_>>>) -> Seq<Option<TensorDataV>> {
    s.map_values(
        |t: Option<TensorRef<'_>>|
            match t {
                Some(x) => Some(x@),
                None => None,
            },
    )
}

impl<'a> View for Candidates<'a> {
    type V = GhostCandidates;

    open spec fn view(&self) -> GhostCandidates {
        GhostCandidates {
            req: self.req,
            last: last_views(self.last@),
            up: self.up@,
            fed: match self.fed {
                Some(f) => Some(tensors(f@)),
                None => None,
            },
            outs: tensors(self.outs@),
            rows: self.rows@,
            steps: self.steps@,
        }
    }
}

impl GhostCandidates {
    /// How many candidates there are.
    // verus-lint: allow(no-new-open-spec): one call
    pub open spec fn len(self) -> nat {
        self.outs.len()
    }

    /// Every list has one entry per candidate, a candidate follows an earlier one or has the output
    /// before it, and every output is well formed.
    // verus-lint: allow(no-new-open-spec): opaque: a proof reveals it where it needs it
    #[verifier::opaque]
    pub open spec fn wf(self) -> bool {
        &&& self.last.len() == self.len()
        &&& self.up.len() == self.len()
        &&& self.rows.len() == self.len()
        &&& self.steps.len() == self.len()
        &&& self.fed matches Some(f) ==> f.len() == self.len()
        &&& forall|j: int|
            0 <= j < self.len() ==> match #[trigger] self.up[j] {
                Some(u) => u < j,
                None => self.last[j] is Some,
            }
        &&& forall|j: int| 0 <= j < self.len() ==> (#[trigger] self.outs[j]).wf()
    }
}

impl<'a> Candidates<'a> {
    /// The commit that keeps the steps `kept` names.
    pub fn keep(&self, kept: &[u32]) -> (x: Commit<'a>)
        requires
            self@.wf(),
            forall|i: int| 0 <= i < kept@.len() ==> #[trigger] kept@[i] < self@.len(),
        ensures
            x@.req == self@.req,
            x@.outs == picked(self@.outs, kept@),
            x@.steps == picked(self@.steps, kept@),
    {
        proof {
            reveal(GhostCandidates::wf);
        }
        // A plain record keeps one step, whose output needs no list.
        let mut outs: Few<TensorRef<'a>> = Few::new();
        let mut i: usize = 0;
        while i < kept.len()
            invariant
                i <= kept@.len(),
                forall|k: int| 0 <= k < kept@.len() ==> #[trigger] kept@[k] < self@.len(),
                outs@.len() == i,
                forall|k: int| 0 <= k < i ==> #[trigger] outs@[k] == self.outs@[kept@[k] as int],
            decreases kept.len() - i,
        {
            assert(kept@[i as int] < self@.len());
            outs.push(self.outs[kept[i] as usize]);
            i += 1;
        }
        let x = Commit { req: ReqId(self.req.0), outs, steps: Ghost(picked(self@.steps, kept@)) };
        assert(x@.outs =~= picked(self@.outs, kept@));
        x
    }
}

/// The request goes on from `candidate`, whose carried state is row `row` of the record.
#[derive(Clone, Copy)]
pub struct Branch {
    /// The candidate.
    pub candidate: u32,
    /// The record's row that holds its state.
    pub row: u32,
}

/// What a rule decided about a record's candidates.
pub struct Advance<'a> {
    /// The candidates kept, increasing. Empty: nothing is delivered, and the request goes on from
    /// where it was.
    pub kept: Few<u32>,
    /// Where the request goes on from.
    pub next: Few<Branch>,
    /// The kept steps with their outputs.
    pub commit: Commit<'a>,
}

/// [`Advance`] as ghost data, without the commit, which the kept steps determine.
pub ghost struct GhostAdvance {
    /// The candidates kept.
    pub kept: Seq<u32>,
    /// Where the request goes on from.
    pub next: Seq<Branch>,
}

impl<'a> View for Advance<'a> {
    type V = GhostAdvance;

    open spec fn view(&self) -> GhostAdvance {
        GhostAdvance { kept: self.kept@, next: self.next@ }
    }
}

/// Steps of one request that are kept, each with its output. Made only by [`Candidates::keep`] and
/// [`Commit::first`], so its outputs and steps belong together.
pub struct Commit<'a> {
    req: ReqId,
    outs: Few<TensorRef<'a>>,
    #[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "a ghost field, read only by specifications"))]
    steps: Ghost<Seq<StepId>>,
}

/// [`Commit`] as ghost data.
pub ghost struct GhostCommit {
    /// The request.
    pub req: ReqId,
    /// Each kept step's output.
    pub outs: Seq<TensorDataV>,
    /// The kept steps.
    pub steps: Seq<StepId>,
}

impl<'a> View for Commit<'a> {
    type V = GhostCommit;

    closed spec fn view(&self) -> GhostCommit {
        GhostCommit { req: self.req, outs: tensors(self.outs@), steps: self.steps@ }
    }
}

impl<'a> Commit<'a> {
    /// The commit of a record that only took in client input: the request's step `step`, whose
    /// output is its first.
    pub fn first(req: ReqId, out: TensorRef<'a>, step: Ghost<StepId>) -> (x: Commit<'a>)
        ensures
            x@ == (GhostCommit { req, outs: seq![out@], steps: seq![step@] }),
    {
        let ghost steps = seq![step@];
        let x = Commit { req, outs: Few::one(out), steps: Ghost(steps) };
        assert(x@.outs =~= seq![out@]);
        x
    }

    /// The request, executable.
    pub fn request(&self) -> (q: &ReqId)
        ensures
            *q == self@.req,
    {
        &self.req
    }

    /// The outputs, executable.
    pub fn outputs(&self) -> (o: &[TensorRef<'a>])
        ensures
            tensors(o@) == self@.outs,
    {
        self.outs.as_slice()
    }
}

/// Whether a request goes on after a commit. Only the rule can tell a finished answer from one it
/// had to give up.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Ending {
    /// It goes on.
    GoesOn,
    /// It ends here, finished: the client reads `End::Done`.
    Done,
    /// It ends here, not finished: the rule cannot use what the run put out, or go on from it. The
    /// client reads `End::Fault`.
    Failed,
}

impl Ending {
    /// The request ends here.
    // verus-lint: allow(no-new-open-spec): one case
    pub open spec fn ends(self) -> bool {
        !(self is GoesOn)
    }

    /// It ends here, finished.
    // verus-lint: allow(no-new-open-spec): one case
    pub open spec fn done(self) -> bool {
        self is Done
    }

    /// The ending of a rule that never gives up: `Done` when `finished`.
    // verus-lint: allow(no-new-open-spec): one case for each
    pub open spec fn when(finished: bool) -> Ending {
        if finished {
            Ending::Done
        } else {
            Ending::GoesOn
        }
    }

    /// `when`, executable.
    pub fn when_exec(finished: bool) -> (e: Ending)
        ensures
            e == Ending::when(finished),
    {
        if finished {
            Ending::Done
        } else {
            Ending::GoesOn
        }
    }
}

/// What one commit gives the client, and whether the request ends with it.
pub struct CommitOutput {
    /// The chunk, if anything is sent.
    pub chunk: Option<Chunk>,
    /// Whether the request ends here, and how.
    pub ending: Ending,
}

/// [`CommitOutput`] as ghost data.
pub ghost struct GhostCut {
    /// The chunk, if anything is sent.
    pub chunk: Option<ChunkV>,
    /// Whether the request ends here, and how.
    pub ending: Ending,
}

impl View for CommitOutput {
    type V = GhostCut;

    open spec fn view(&self) -> GhostCut {
        GhostCut {
            chunk: match self.chunk {
                Some(x) => Some(x@),
                None => None,
            },
            ending: self.ending,
        }
    }
}

/// `kept` is increasing, a kept step's parent is kept or is outside the record, and each branch
/// goes on from a kept step, at that step's own row.
// verus-lint: allow(no-new-open-spec): opaque: a proof reveals it where it needs it
#[verifier::opaque]
pub open spec fn selection_ok(c: GhostCandidates, a: GhostAdvance) -> bool {
    &&& forall|i: int| 0 <= i < a.kept.len() ==> #[trigger] a.kept[i] < c.len()
    &&& forall|i: int, j: int|
        0 <= i < j < a.kept.len() ==> #[trigger] a.kept[i] < #[trigger] a.kept[j]
    &&& forall|i: int|
        0 <= i < a.kept.len() ==> (c.up[(#[trigger] a.kept[i]) as int] matches Some(u)
            ==> a.kept.contains(u))
    &&& forall|b: int|
        0 <= b < a.next.len() ==> a.kept.contains((#[trigger] a.next[b]).candidate) && a.next[b].row
            == c.rows[a.next[b].candidate as int]
}

/// Step `j` and every candidate it descends from have outputs in `valid`.
// verus-lint: allow(no-new-open-spec): three short conditions
pub open spec fn live(c: GhostCandidates, valid: ISet<TensorDataV>, j: int) -> bool
    decreases j,
{
    &&& 0 <= j < c.len()
    &&& valid.contains(c.outs[j])
    &&& c.up[j] matches Some(u) ==> u < j && live(c, valid, u as int)
}

/// The engine's gate: `kept` without the steps that are not `live`.
// verus-lint: allow(no-new-open-spec): opaque: a proof reveals it where it needs it
#[verifier::opaque]
pub open spec fn gated(
    c: GhostCandidates,
    valid: ISet<TensorDataV>,
    kept: Seq<u32>,
    g: Seq<u32>,
) -> bool {
    &&& forall|i: int, j: int| 0 <= i < j < g.len() ==> #[trigger] g[i] < #[trigger] g[j]
    &&& forall|k: u32| #[trigger] g.contains(k) <==> kept.contains(k) && live(c, valid, k as int)
}

// ---------------------------------------------------------------- The delivery history
/// Candidates the rule decided on.
pub ghost struct Judged {
    /// The candidates.
    pub c: GhostCandidates,
    /// The rule's decision.
    pub advance: GhostAdvance,
    /// What the gate left of `advance.kept`.
    pub through: Seq<u32>,
}

/// One entry of a request's history: the engine adds one for the request's first output, and one
/// for every call of [`StepRule::commit`], also when no step came through. `S` is the rule's own
/// state for a request.
pub ghost struct Delivered<S> {
    /// The request.
    pub req: ReqId,
    /// The record that ran the steps.
    pub record: nat,
    /// The candidates and the decision; `None` for the request's first output, which its own input
    /// yields.
    pub judged: Option<Judged>,
    /// The steps that came through, with their outputs.
    pub commit: GhostCommit,
    /// What the rule cut from them; nothing when no step came through.
    pub cut: GhostCut,
    /// The rule's state for the request before this entry.
    pub before: S,
    /// The rule's state after it.
    pub after: S,
}

/// The history of one decode rule's requests, in order. The engine keeps one for each rule of the
/// deployment as ghost state beside the run, so a rule never sees a request that named another.
pub type Deliveries<S> = Seq<Delivered<S>>;

impl<S> Delivered<S> {
    /// What this entry adds to the output log.
    // verus-lint: allow(no-new-open-spec): the chunk, if any
    pub open spec fn chunks(self) -> OutputLog {
        match self.cut.chunk {
            Some(x) => seq![(self.req, x)],
            None => Seq::empty(),
        }
    }

    /// The gate dropped a step that the rule had kept.
    // verus-lint: allow(no-new-open-spec): one comparison
    pub open spec fn stopped(self) -> bool {
        self.judged matches Some(x) && x.through != x.advance.kept
    }

    /// The steps the request may go on from, each with its output.
    // verus-lint: allow(no-new-open-spec): one case for the first output, one for a decision
    pub open spec fn branches(self) -> Seq<(StepId, TensorDataV)> {
        match self.judged {
            None => seq![(self.commit.steps[0], self.commit.outs[0])],
            Some(x) => Seq::new(
                x.advance.next.len(),
                |b: int|
                    (
                        x.c.steps[x.advance.next[b].candidate as int],
                        x.c.outs[x.advance.next[b].candidate as int],
                    ),
            ),
        }
    }

    /// This entry kept a step, and some candidate of it follows step `p`, from outside the record,
    /// on edge `e`. The branch at `p` is then used up; an entry that kept nothing leaves it open.
    // verus-lint: allow(no-new-open-spec): opaque: a proof reveals it where it needs it
    #[verifier::opaque]
    pub open spec fn goes_on_from(self, step_graph: StepGraph, p: StepId, e: EdgeId) -> bool {
        self.judged matches Some(x) && x.advance.kept.len() > 0 && exists|j: int|
            0 <= j < x.c.len() && x.c.up[j] is None && follows(
                step_graph,
                #[trigger] x.c.steps[j],
                p,
                e,
            )
    }
}

/// What the clients saw: the chunks of a history, in order.
// verus-lint: allow(no-new-open-spec): the chunks in order, unfolded one entry at a time
pub open spec fn sent<S>(h: Deliveries<S>) -> OutputLog
    decreases h.len(),
{
    if h.len() == 0 {
        Seq::empty()
    } else {
        sent(h.drop_last()) + h.last().chunks()
    }
}

/// Request `q`'s chunks of `log`, in order.
// verus-lint: allow(no-new-open-spec): one request's chunks in order, unfolded one entry at a time
pub open spec fn log_of(log: OutputLog, q: ReqId) -> Seq<ChunkV>
    decreases log.len(),
{
    if log.len() == 0 {
        Seq::empty()
    } else if log.last().0 == q {
        log_of(log.drop_last(), q).push(log.last().1)
    } else {
        log_of(log.drop_last(), q)
    }
}

/// How many output steps of request `q` were delivered.
// verus-lint: allow(no-new-open-spec): opaque: a proof reveals it where it needs it
#[verifier::opaque]
pub open spec fn delivered_steps<S>(h: Deliveries<S>, q: ReqId) -> nat
    decreases h.len(),
{
    if h.len() == 0 {
        0
    } else {
        delivered_steps(h.drop_last(), q) + if h.last().req == q {
            h.last().commit.outs.len()
        } else {
            0
        }
    }
}

/// Every step that request `q` kept, in order, by the history.
// verus-lint: allow(no-new-open-spec): one request's steps in order, unfolded one entry at a time
pub open spec fn steps_kept<S>(h: Deliveries<S>, q: ReqId) -> Seq<StepId>
    decreases h.len(),
{
    if h.len() == 0 {
        Seq::empty()
    } else if h.last().req == q {
        steps_kept(h.drop_last(), q) + h.last().commit.steps
    } else {
        steps_kept(h.drop_last(), q)
    }
}

/// Every output that request `q` kept, in order, by the history: also one of which nothing was
/// sent.
// verus-lint: allow(no-new-open-spec): what a caller of `preempt` is told of the later run
pub open spec fn outputs_kept<S>(h: Deliveries<S>, q: ReqId) -> Seq<TensorDataV>
    decreases h.len(),
{
    if h.len() == 0 {
        Seq::empty()
    } else if h.last().req == q {
        outputs_kept(h.drop_last(), q) + h.last().commit.outs
    } else {
        outputs_kept(h.drop_last(), q)
    }
}

/// A request without an entry kept nothing.
pub proof fn lemma_none_kept<S>(h: Deliveries<S>, q: ReqId)
    requires
        forall|i: int| 0 <= i < h.len() ==> (#[trigger] h[i]).req != q,
    ensures
        steps_kept(h, q) == Seq::<StepId>::empty() && outputs_kept(h, q) == Seq::<
            TensorDataV,
        >::empty(),
    decreases h.len(),
{
    if h.len() > 0 {
        let p = h.drop_last();
        assert(h[h.len() - 1] == h.last());
        assert forall|i: int| 0 <= i < p.len() implies (#[trigger] p[i]).req != q by {
            assert(p[i] == h[i]);
        }
        lemma_none_kept(p, q);
    }
}

/// A request that has an entry with a step kept some.
pub proof fn lemma_some_kept<S>(h: Deliveries<S>, i: int)
    requires
        0 <= i < h.len() && h[i].commit.steps.len() > 0,
    ensures
        steps_kept(h, h[i].req).len() > 0,
    decreases h.len(),
{
    if i < h.len() - 1 {
        assert(h.drop_last()[i] == h[i]);
        lemma_some_kept(h.drop_last(), i);
    }
}

/// Some entry ended request `q`: the rule's cut did, or the gate stopped a step that the rule had
/// kept.
// verus-lint: allow(no-new-open-spec): opaque: a proof reveals it where it needs it
#[verifier::opaque]
pub open spec fn ended<S>(h: Deliveries<S>, q: ReqId) -> bool {
    exists|i: int|
        0 <= i < h.len() && (#[trigger] h[i]).req == q && (h[i].cut.ending.ends() || h[i].stopped())
}

/// Some entry of `h` ended request `q` by the rule's own cut. The client then reads `End::Done`; a
/// request that ended in any other way is not done. The cut sees only the steps that came through
/// the gate, so a step that was dropped after the answer's end makes no fault of a whole answer.
/// Where no step came through, the entry ends no request this way (`delivered`).
// verus-lint: allow(no-new-open-spec): opaque: a proof reveals it where it needs it
#[verifier::opaque]
pub open spec fn done_in<S>(h: Deliveries<S>, q: ReqId) -> bool {
    exists|i: int| 0 <= i < h.len() && (#[trigger] h[i]).req == q && h[i].cut.ending.done()
}

/// **The output of the client of `q`**, by the history `h`: every chunk that was sent to it, in
/// order, and whether the rule ended its request. The last record may have kept more outputs than
/// the cut sent: only what was sent counts here.
// verus-lint: allow(no-new-open-spec): two readings of the history, side by side
pub open spec fn client_output_of<S>(h: Deliveries<S>, q: ReqId) -> ClientOutput {
    ClientOutput { chunks: log_of(sent(h), q), done: done_in(h, q) }
}

/// The requests that are done by the history `h`.
// verus-lint: allow(no-new-open-spec): the set of one predicate
pub open spec fn done_set<S>(h: Deliveries<S>) -> ISet<ReqId> {
    ISet::new(|q: ReqId| done_in(h, q))
}

/// The rule's state for request `q` after `h`: that of its latest entry.
// verus-lint: allow(no-new-open-spec): the state of the last entry, unfolded one entry at a time
pub open spec fn state_after<S>(h: Deliveries<S>, q: ReqId) -> Option<S>
    decreases h.len(),
{
    if h.len() == 0 {
        None
    } else if h.last().req == q {
        Some(h.last().after)
    } else {
        state_after(h.drop_last(), q)
    }
}

/// Record `k` emitted the tensor `t` as node `n`'s value at step `s`.
// verus-lint: allow(no-new-open-spec): opaque: a proof reveals it where it needs it
#[verifier::opaque]
pub open spec fn emitted_at(
    sem: Sem,
    r: Run,
    k: nat,
    s: StepId,
    n: GraphNodeId,
    t: TensorDataV,
) -> bool {
    exists|i: int|
        0 <= i < r.emitted.len() && (#[trigger] r.emitted[i]).invocation == k && r.emitted[i].value
            == (ValueId { step: s, node: n }) && t.meaning(sem.codecs) == Some(r.emitted[i].out)
}

/// Candidate `j` goes on, with the branch's kept parents, from a branch of entry `i` that no later
/// entry used up, and its `last` is the output delivered there.
// verus-lint: allow(no-new-open-spec): opaque: a proof reveals it where it needs it
#[verifier::opaque]
pub open spec fn from_branch<S>(
    step_graph: StepGraph,
    e: LinksV,
    h: Deliveries<S>,
    c: GhostCandidates,
    j: int,
    i: int,
) -> bool {
    &&& 0 <= i < h.len() && h[i].req == c.req
    &&& exists|b: int|
        0 <= b < h[i].branches().len() && follows(
            step_graph,
            c.steps[j],
            (#[trigger] h[i].branches()[b]).0,
            e.across,
        ) && keeps_parents(step_graph, c.steps[j], h[i].branches()[b].0, e.kept) && c.last[j]
            == Some(h[i].branches()[b].1) && forall|i2: int|
            i < i2 < h.len() && (#[trigger] h[i2]).req == c.req ==> !h[i2].goes_on_from(
                step_graph,
                h[i].branches()[b].0,
                e.across,
            )
}

/// Candidate `j` follows the candidate `up[j]`, or an open branch of the request.
// verus-lint: allow(no-new-open-spec): opaque: a proof reveals it where it needs it
#[verifier::opaque]
pub open spec fn linked_at<S>(
    step_graph: StepGraph,
    e: LinksV,
    h: Deliveries<S>,
    c: GhostCandidates,
    j: int,
) -> bool {
    match c.up[j] {
        Some(u) => follows(step_graph, c.steps[j], c.steps[u as int], e.within) && keeps_parents(
            step_graph,
            c.steps[j],
            c.steps[u as int],
            e.kept,
        ),
        None => exists|i: int| from_branch(step_graph, e, h, c, j, i),
    }
}

/// The candidates are linked as `up` and `last` say.
// verus-lint: allow(no-new-open-spec): opaque: a proof reveals it where it needs it
#[verifier::opaque]
pub open spec fn linked<S>(
    step_graph: StepGraph,
    e: LinksV,
    h: Deliveries<S>,
    c: GhostCandidates,
) -> bool {
    forall|j: int| 0 <= j < c.len() ==> #[trigger] linked_at(step_graph, e, h, c, j)
}

/// The output of the step that candidate `j` follows.
// verus-lint: allow(no-new-open-spec): one lookup
pub open spec fn token_before(c: GhostCandidates, j: int) -> Option<TensorDataV> {
    match c.up[j] {
        Some(u) => Some(c.outs[u as int]),
        None => c.last[j],
    }
}

/// Candidate `j` computed on the token `t`. A step without a feed parent took it from the input
/// leaf, where the engine put it. A step with one took in the output of the step it follows,
/// whatever the leaf holds.
// verus-lint: allow(no-new-open-spec): one case for each way a token is fed
pub open spec fn computed_on(
    sem: Sem,
    r: Run,
    l: LinksV,
    c: GhostCandidates,
    j: int,
    t: TensorDataV,
) -> bool {
    let s = c.steps[j];
    match feed_parent(r.step_graph, l, s) {
        None => t.meaning(sem.codecs) == Some(r.ingress[ValueId { step: s, node: l.input_node }]),
        Some(p) => token_before(c, j) == Some(t) && follows(
            r.step_graph,
            s,
            p,
            if c.up[j] is Some {
                l.within
            } else {
                l.across
            },
        ),
    }
}

/// The output before candidate `j` reached its step as the rule's links say: entry `j` of `fed` is
/// the token the step computed on, and the engine put a value into the input leaf; or the step read
/// it through a window of the graph, and then the engine put nothing there. The step's stage is the
/// one the links were checked for.
// verus-lint: allow(no-new-open-spec): the conditions one candidate meets
pub open spec fn fed_at(sem: Sem, r: Run, l: LinksV, c: GhostCandidates, j: int) -> bool {
    let id = ValueId { step: c.steps[j], node: l.input_node };
    &&& c.steps[j].0 < r.step_graph.steps.len() && r.step_graph.steps[c.steps[j].0 as int].stage
        == l.stage
    &&& c.fed is Some == l.fed && r.engine_fed.contains(id) == l.fed
    &&& c.fed matches Some(f) ==> r.ingress.contains_key(id) && computed_on(sem, r, l, c, j, f[j])
}

/// `fed_at` holds of every candidate.
// verus-lint: allow(no-new-open-spec): opaque: a proof reveals it where it needs it
#[verifier::opaque]
pub open spec fn fed_ok(sem: Sem, r: Run, l: LinksV, c: GhostCandidates) -> bool {
    forall|j: int| 0 <= j < c.len() ==> #[trigger] fed_at(sem, r, l, c, j)
}

/// The commit's steps ran in the entry's record, which emitted their outputs as node `n`'s values.
// verus-lint: allow(no-new-open-spec): opaque: a proof reveals it where it needs it
#[verifier::opaque]
pub open spec fn commit_ran<S>(sem: Sem, r: Run, n: GraphNodeId, s: Delivered<S>) -> bool {
    forall|i: int|
        #![trigger s.commit.steps[i]]
        0 <= i < s.commit.steps.len() ==> in_invocation(r, s.record as int, s.commit.steps[i])
            && emitted_at(sem, r, s.record, s.commit.steps[i], n, s.commit.outs[i])
}

/// The depths of each of a batched request's steps, by the step's place among them.
pub type StepDepths = spec_fn(int) -> Depth;

/// A step's depths on the edges a rule's links name.
#[derive(Clone, Copy)]
pub struct Depths {
    /// On `across`.
    pub across: u64,
    /// On `within`.
    pub within: u64,
    /// On `input_edge`.
    pub input: u64,
}

impl Depths {
    /// They are those of `at`.
    // verus-lint: allow(no-new-open-spec): one equation per edge
    pub open spec fn agree(self, at: Depth, l: LinksV) -> bool {
        self.across == at(l.across) && self.within == at(l.within) && self.input == at(l.input_edge)
    }

    /// `at` is `k` steps after them, on each of the three edges.
    // verus-lint: allow(no-new-open-spec): one equation per edge
    pub open spec fn agree_shifted_by(self, k: int, at: Depth, l: LinksV) -> bool {
        self.across + k == at(l.across) && self.within + k == at(l.within) && self.input + k == at(
            l.input_edge,
        )
    }
}

/// Two places are the same on the three edges that a rule may read. They are all that it may read,
/// since the functions that run get [`Depths`], which has no other: a rule promises that its leaves
/// are functions of these three. The places may differ on any other edge, the feed edge among them:
/// a step has another depth there once the host has read the token that it took on the GPU.
#[verifier::opaque]
pub open spec fn same_depths(a: Depth, b: Depth, l: LinksV) -> bool {
    a(l.across) == b(l.across) && a(l.within) == b(l.within) && a(l.input_edge) == b(l.input_edge)
}

/// `t` is one integer word, `x`.
// verus-lint: allow(no-new-open-spec): three equations, which a rule's promise is stated with
pub open spec fn is_word(t: TensorDataV, x: int) -> bool {
    t.wf() && t.codec is Int && t.words() == seq![x]
}

/// **Leaf `n` is a step's plain place under `rule`**: what [`StepRule::is_place`] promises, for the
/// engine that keeps the leaves of which the rule said so.
#[verifier::opaque]
pub open spec fn plain_place<O: OpList, R: StepRule<O>>(rule: R, n: GraphNodeId) -> bool {
    let l = R::links(rule.words());
    l.marks(n, LeafDependence::ByPlace) && forall|at: Depth|
        at(l.input_edge) <= u32::MAX ==> is_word(
            #[trigger] rule.place_leaf(at, n),
            at(l.input_edge) as int,
        )
}

/// What a rule fixes for the engine: its place in the graph, and the outputs that may be kept.
pub ghost struct RuleShape {
    /// Its place in the graph.
    pub links: LinksV,
    /// The outputs that may be kept.
    pub valid: ISet<TensorDataV>,
}

/// What the engine guarantees about an entry `s` after the history `h`, for a rule of shape `x`.
/// What the rule itself returned for it is stated beside this in [`StepRule::lemma_append`].
// verus-lint: allow(no-new-open-spec): opaque: a proof reveals it where it needs it
#[verifier::opaque]
pub open spec fn delivered<S>(x: RuleShape, w: Served, h: Deliveries<S>, s: Delivered<S>) -> bool {
    &&& entry_owned(w.m, s) && !ended(h, s.req)
    &&& s.commit.req == s.req && s.commit.steps.len() == s.commit.outs.len()
    &&& forall|i: int|
        0 <= i < s.commit.outs.len() ==> x.valid.contains(#[trigger] s.commit.outs[i])
    &&& commit_ran(w.sem, w.r, x.links.output, s)
    &&& s.commit.steps.len() == 0 ==> s.cut.chunk is None && !s.cut.ending.ends()
    &&& match s.judged {
        None => {
            &&& forall|i: int| 0 <= i < h.len() ==> (#[trigger] h[i]).req != s.req
            &&& s.commit.steps == seq![StepId(w.m[s.req].first_out)]
            &&& w.r.step_graph.steps[w.m[s.req].first_out as int].stage == x.links.first_stage
            &&& s.after == s.before
        },
        Some(Judged { c, advance, through }) => {
            &&& c.req == s.req && c.wf() && selection_ok(c, advance)
            &&& gated(c, x.valid, advance.kept, through)
            &&& s.commit.outs == picked(c.outs, through) && s.commit.steps == picked(
                c.steps,
                through,
            )
            &&& forall|j: int|
                0 <= j < c.len() ==> in_invocation(w.r, s.record as int, #[trigger] c.steps[j])
            &&& linked(w.r.step_graph, x.links, h, c)
            &&& fed_ok(w.sem, w.r, x.links, c)
            &&& state_after(h, s.req) == Some(s.before)
        },
    }
}

// ---------------------------------------------------------------- How a run changes
/// The records of `b` begin with those of `a`, as they were submitted: the plan, the arguments, the
/// names and the steps. The memories that a record's units start from and leave are not said to be
/// the same: they change while the record runs.
// verus-lint: allow(no-new-open-spec): a named piece of run_extends; opaque: a proof reveals it where it needs it
#[verifier::opaque]
pub open spec fn records_extend(a: Seq<PlanInvocation>, b: Seq<PlanInvocation>) -> bool {
    &&& a.len() <= b.len()
    &&& forall|k: int|
        #![trigger a[k]]
        #![trigger b[k]]
        0 <= k < a.len() ==> b[k].plan == a[k].plan && b[k].args == a[k].args && b[k].names
            == a[k].names && b[k].steps == a[k].steps
}

/// `r2` is `r` with steps, records and emissions appended. What a step took in does not change.
// verus-lint: allow(no-new-open-spec): opaque: a proof reveals it where it needs it
#[verifier::opaque]
pub open spec fn run_extends(r: Run, r2: Run) -> bool {
    &&& step_graph_extends(r.step_graph, r2.step_graph)
    &&& records_extend(r.invocations, r2.invocations)
    &&& r.emitted.is_prefix_of(r2.emitted)
    &&& r.weights == r2.weights
    &&& same_inputs(r, r2)
}

/// `r2` is `r` cut at record `f`: the records below `f`, their steps (every step of a record from
/// `f` on is at or above the cut step graph's length), and what was read from them.
// verus-lint: allow(no-new-open-spec): opaque: a proof reveals it where it needs it
#[verifier::opaque]
pub open spec fn run_below(r: Run, r2: Run, f: nat) -> bool {
    &&& f <= r.invocations.len()
    &&& r2.invocations == r.invocations.take(f as int)
    &&& step_graph_extends(r2.step_graph, r.step_graph)
    &&& forall|k: int, s: StepId| #[trigger]
        in_invocation(r2, k, s) ==> s.0 < r2.step_graph.steps.len()
    &&& forall|k: int, s: StepId|
        f <= k && #[trigger] in_invocation(r, k, s) ==> s.0 >= r2.step_graph.steps.len()
    &&& r.weights == r2.weights
    &&& same_inputs(r2, r)
    &&& forall|i: int|
        0 <= i < r.emitted.len() && (#[trigger] r.emitted[i]).invocation < f
            ==> r2.emitted.contains(r.emitted[i])
    &&& forall|i: int| 0 <= i < r2.emitted.len() ==> r.emitted.contains(#[trigger] r2.emitted[i])
}

/// The steps of `r` took in the same leaf values in `r2`.
// verus-lint: allow(no-new-open-spec): opaque: a proof reveals it where it needs it
#[verifier::opaque]
pub open spec fn same_inputs(r: Run, r2: Run) -> bool {
    forall|id: ValueId|
        #![trigger r.ingress.contains_key(id)]
        #![trigger r2.ingress.contains_key(id)]
        #![trigger r.engine_fed.contains(id)]
        #![trigger r2.engine_fed.contains(id)]
        id.step.0 < r.step_graph.steps.len() ==> {
            &&& r.ingress.contains_key(id) == r2.ingress.contains_key(id)
            &&& r.ingress.contains_key(id) ==> r.ingress[id] == r2.ingress[id]
            &&& r.engine_fed.contains(id) == r2.engine_fed.contains(id)
        }
}

/// The same request: only its own steps may differ.
// verus-lint: allow(no-new-open-spec): one equation per field
pub open spec fn same_request(a: ReqSpec, b: ReqSpec) -> bool {
    a.input == b.input && a.resolved_seed == b.resolved_seed && a.base == b.base && a.first_out
        == b.first_out
}

/// `m2` has every request of `m`, with every step it owned.
// verus-lint: allow(no-new-open-spec): opaque: a proof reveals it where it needs it
#[verifier::opaque]
pub open spec fn requests_kept(m: RequestMap, m2: RequestMap) -> bool {
    forall|q: ReqId| #[trigger]
        m.contains_key(q) ==> m2.contains_key(q) && same_request(m2[q], m[q]) && m[q].own.subset_of(
            m2[q].own,
        )
}

/// `m2` is `m` for a run cut short: some of its requests, with some of their steps.
// verus-lint: allow(no-new-open-spec): opaque: a proof reveals it where it needs it
#[verifier::opaque]
pub open spec fn requests_cut(m: RequestMap, m2: RequestMap) -> bool {
    forall|q: ReqId| #[trigger]
        m2.contains_key(q) ==> m.contains_key(q) && same_request(m2[q], m[q])
            && m2[q].own.subset_of(m[q].own)
}

/// The cut table is a cut of the table, and holds every request of it with its first output step
/// below `n`.
pub proof fn lemma_map_upto(m: RequestMap, n: nat)
    ensures
        requests_cut(m, requests_before_step(m, n)),
        forall|q: ReqId| #[trigger]
            requests_before_step(m, n).contains_key(q) <==> m.contains_key(q) && m[q].first_out < n,
        forall|q: ReqId, s: StepId|
            requests_before_step(m, n).contains_key(q) ==> (#[trigger] requests_before_step(
                m,
                n,
            )[q].own.contains(s) <==> m[q].own.contains(s) && s.0 < n),
{
    broadcast use vstd::map::group_map_lemmas, vstd::set::group_set_lemmas;

    reveal(requests_cut);
    let keys = m.dom().filter(|q: ReqId| m[q].first_out < n);
    assert forall|q: ReqId| #[trigger]
        requests_before_step(m, n).contains_key(q) <==> m.contains_key(q) && m[q].first_out < n by {
        assert(keys.contains(q) <==> m.dom().contains(q) && m[q].first_out < n);
    }
}

/// Every step of an entry that came through is one of its request's own steps. This is the engine's
/// own condition on a history, the same for every rule: with it, nothing delivered to a request was
/// computed at a step of another.
// verus-lint: allow(no-new-open-spec): opaque: a proof reveals it where it needs it
#[verifier::opaque]
pub open spec fn steps_owned<S>(m: RequestMap, h: Deliveries<S>) -> bool {
    forall|i: int| 0 <= i < h.len() ==> #[trigger] entry_owned(m, h[i])
}

/// See `steps_owned`.
// verus-lint: allow(no-new-open-spec): opaque: a proof reveals it where it needs it
#[verifier::opaque]
pub open spec fn entry_owned<S>(m: RequestMap, s: Delivered<S>) -> bool {
    &&& m.contains_key(s.req)
    &&& forall|k: int|
        0 <= k < s.commit.steps.len() ==> m[s.req].own.contains(#[trigger] s.commit.steps[k])
}

/// It is kept when requests are admitted and steps are linked.
pub proof fn lemma_owned_extends<S>(m: RequestMap, m2: RequestMap, h: Deliveries<S>)
    requires
        steps_owned(m, h),
        requests_kept(m, m2),
    ensures
        steps_owned(m2, h),
{
    reveal(steps_owned::<()>);
    reveal(entry_owned::<()>);
    reveal(requests_kept);
    assert forall|i: int| 0 <= i < h.len() implies #[trigger] entry_owned(m2, h[i]) by {
        assert(entry_owned(m, h[i]));
        assert(m.contains_key(h[i].req));
    }
}

/// It is kept by a delivery: `delivered` asks it of the new entry.
pub proof fn lemma_owned_push<S>(x: RuleShape, w: Served, h: Deliveries<S>, s: Delivered<S>)
    requires
        steps_owned(w.m, h),
        delivered(x, w, h, s),
    ensures
        steps_owned(w.m, h.push(s)),
{
    reveal(steps_owned::<()>);
    reveal(delivered::<()>);
    assert forall|i: int| 0 <= i < h.push(s).len() implies #[trigger] entry_owned(
        w.m,
        h.push(s)[i],
    ) by {
        if i < h.len() {
            assert(entry_owned(w.m, h[i]));
        }
    }
}

/// Every entry of `h` is of a request in `m`, and every step it committed is below `n`.
// verus-lint: allow(no-new-open-spec): opaque: a proof reveals it where it needs it
#[verifier::opaque]
pub open spec fn entries_in<S>(h: Deliveries<S>, n: nat, m: RequestMap) -> bool {
    forall|i: int|
        0 <= i < h.len() ==> m.contains_key((#[trigger] h[i]).req) && forall|j: int|
            0 <= j < h[i].commit.steps.len() ==> (#[trigger] h[i].commit.steps[j]).0 < n
}

/// A step of `r` below the length of the step graph of `r` cut at record `f` is in a record below
/// `f`.
pub proof fn lemma_record_below(r: Run, r2: Run, f: nat, k: int, s: StepId)
    requires
        run_below(r, r2, f),
        in_invocation(r, k, s),
        s.0 < r2.step_graph.steps.len(),
    ensures
        k < f,
{
    reveal(run_below);
}

/// A step of `step_graph` keeps its parents when the step graph grows.
pub proof fn lemma_follows_extends(
    step_graph: StepGraph,
    step_graph2: StepGraph,
    s: StepId,
    p: StepId,
    e: EdgeId,
)
    requires
        step_graph_extends(step_graph, step_graph2),
        s.0 < step_graph.steps.len(),
    ensures
        follows(step_graph, s, p, e) == follows(step_graph2, s, p, e),
{
    assert(step_graph2.steps[s.0 as int] == step_graph.steps[s.0 as int]);
}

/// What a run emitted stays emitted when it grows.
pub proof fn lemma_emitted_extends(
    sem: Sem,
    r: Run,
    r2: Run,
    k: nat,
    s: StepId,
    n: GraphNodeId,
    t: TensorDataV,
)
    requires
        run_extends(r, r2),
        emitted_at(sem, r, k, s, n, t),
    ensures
        emitted_at(sem, r2, k, s, n, t),
{
    reveal(run_extends);
    reveal(records_extend);
    reveal(emitted_at);
    let i = choose|i: int|
        0 <= i < r.emitted.len() && (#[trigger] r.emitted[i]).invocation == k && r.emitted[i].value
            == (ValueId { step: s, node: n }) && t.meaning(sem.codecs) == Some(r.emitted[i].out);
    assert(r2.emitted[i] == r.emitted[i]);
}

/// What a record below `f` emitted is in the run cut at `f`.
pub proof fn lemma_emitted_below(
    sem: Sem,
    r: Run,
    r2: Run,
    f: nat,
    k: nat,
    id: ValueId,
    t: TensorDataV,
)
    requires
        run_below(r, r2, f),
        k < f,
        emitted_at(sem, r, k, id.step, id.node, t),
    ensures
        emitted_at(sem, r2, k, id.step, id.node, t),
{
    reveal(run_below);
    reveal(emitted_at);
    let i = choose|i: int|
        0 <= i < r.emitted.len() && (#[trigger] r.emitted[i]).invocation == k && r.emitted[i].value
            == id && t.meaning(sem.codecs) == Some(r.emitted[i].out);
    let i2 = choose|i2: int| 0 <= i2 < r2.emitted.len() && r2.emitted[i2] == r.emitted[i];
    assert(r2.emitted[i2].invocation == k);
}

/// One more entry makes `p` done only if it is `p`'s and its cut ends the request.
pub proof fn lemma_done_push<S>(h: Deliveries<S>, s: Delivered<S>, p: ReqId)
    ensures
        done_in(h.push(s), p) == (done_in(h, p) || (s.req == p && s.cut.ending.done())),
{
    reveal(done_in::<()>);
    let h2 = h.push(s);
    if done_in(h, p) {
        let i = choose|i: int|
            0 <= i < h.len() && (#[trigger] h[i]).req == p && h[i].cut.ending.done();
        assert(h2[i] == h[i]);
    }
    if s.req == p && s.cut.ending.done() {
        assert(h2[h.len() as int] == s);
    }
}

/// A request that is done has ended, so nothing more is delivered to it.
pub proof fn lemma_done_ended<S>(h: Deliveries<S>, q: ReqId)
    requires
        done_in(h, q),
    ensures
        ended(h, q),
{
    reveal(done_in::<()>);
    reveal(ended::<()>);
}

/// One more entry appends its chunks to what the clients saw.
pub proof fn lemma_sent_push<S>(h: Deliveries<S>, s: Delivered<S>)
    ensures
        sent(h.push(s)) == sent(h) + s.chunks(),
{
    assert(h.push(s).drop_last() =~= h);
}

/// One more entry adds its chunk to its own request's chunks only.
pub proof fn lemma_log_push<S>(h: Deliveries<S>, s: Delivered<S>, q: ReqId)
    ensures
        log_of(sent(h.push(s)), q) == if s.req == q && s.cut.chunk is Some {
            log_of(sent(h), q).push(s.cut.chunk->Some_0)
        } else {
            log_of(sent(h), q)
        },
{
    lemma_sent_push(h, s);
    let l = sent(h);
    match s.cut.chunk {
        Some(x) => {
            let l2 = l + seq![(s.req, x)];
            assert(l2.drop_last() =~= l);
            assert(l2.last() == (s.req, x));
        },
        None => {
            assert(l + Seq::<(ReqId, ChunkV)>::empty() =~= l);
        },
    }
}

/// What one more entry `s` changes for request `p`: it ends `p` only if it is `p`'s and ends or
/// stops it, and it adds its steps to `p`'s count only if it is `p`'s.
pub proof fn lemma_entry_push<S>(h: Deliveries<S>, s: Delivered<S>, p: ReqId)
    ensures
        ended(h.push(s), p) == (ended(h, p) || (s.req == p && (s.cut.ending.ends()
            || s.stopped()))),
        delivered_steps(h.push(s), p) == delivered_steps(h, p) + if s.req == p {
            s.commit.outs.len()
        } else {
            0
        },
{
    reveal(ended::<()>);
    reveal(delivered_steps::<()>);
    let h2 = h.push(s);
    assert(h2.drop_last() =~= h);
    assert forall|i: int| 0 <= i < h.len() implies #[trigger] h2[i] == h[i] by {}
    assert(h2[h.len() as int] == s);
    if ended(h2, p) {
        let i = choose|i: int|
            0 <= i < h2.len() && (#[trigger] h2[i]).req == p && (h2[i].cut.ending.ends()
                || h2[i].stopped());
        if i < h.len() {
            assert(h[i] == h2[i]);
        }
    }
    if ended(h, p) {
        let i = choose|i: int|
            0 <= i < h.len() && (#[trigger] h[i]).req == p && (h[i].cut.ending.ends()
                || h[i].stopped());
        assert(h2[i] == h[i]);
    }
}

/// A client that was told something has an entry in the history.
pub proof fn lemma_output_has_entry<S>(h: Deliveries<S>, q: ReqId) -> (i: int)
    requires
        client_output_of(h, q).chunks.len() > 0 || client_output_of(h, q).done,
    ensures
        0 <= i < h.len() && h[i].req == q,
    decreases h.len(),
{
    reveal(done_in::<()>);
    if h.len() == 0 {
        0
    } else {
        let (p, s) = (h.drop_last(), h.last());
        assert(p.push(s) =~= h);
        lemma_log_push(p, s, q);
        lemma_done_push(p, s, q);
        if s.req == q {
            h.len() - 1
        } else {
            let i = lemma_output_has_entry(p, q);
            assert(p[i] == h[i]);
            i
        }
    }
}

// ---------------------------------------------------------------- What sealing checks of a rule
/// The step rule is one the plan verifier checked against this deployment: the op list's ids are
/// distinct, and for one deployment data `dd` that denotes the deployment, the policy is the one
/// `dd`'s op rows give, the rule's links fit the model graph, `dd`'s certificate keeps the rule's
/// output node as it is (`output_kept`), and its tokens fit `dd`; the certificate keeps or copies
/// the nodes that take a token in, for a rule with a feed edge (`words_kept`); and the rule's links
/// fit the rewritten graph too (the request rules speak of the optimized graph), and name nodes of
/// the reference graph. The engine gives
/// it from the verified deployment, whose decode rows include the rule's.
// verus-lint: allow(no-new-open-spec): what sealing checks about a step rule, which callers read as stated
#[verifier::opaque]
pub open spec fn rule_checked<O: OpList, R: DecodeSpec<O>>(
    d: Deployment,
    pe: SemanticsEnv,
    rule: R,
) -> bool {
    &&& ids_distinct::<O>()
    &&& exists|dd: DeploymentData|
        #![trigger dd.den()]
        dd.den() == d && pe.policy == operator_semantics_of::<O>(dd.policy.ops@) && links_ok(
            d.reference_graph,
            R::links(rule.words()),
        ) && output_kept(dd, R::links(rule.words())) && R::matches_deployment(rule.words(), dd)
    &&& words_kept(d.reference_graph, d.cert, R::links(rule.words()))
    &&& links_ok(optimized_graph(d), R::links(rule.words())) && links_at_bases(
        R::links(rule.words()),
    )
}

/// Rule `rule` is the one that row `ix` of `d`'s decode table describes.
// verus-lint: allow(no-new-open-spec): what `open_rule` ensures, which its caller reads as stated
pub open spec fn rule_of_row<O: OpList, R: StepRule<O>>(
    d: DeploymentData,
    rule: R,
    ix: RuleIx,
) -> bool {
    &&& ix.0 < d.policy.decode@.len()
    &&& d.policy.decode@[ix.0 as int].id@ == R::id()
    &&& rule.words() == attr_words(d.policy.decode@[ix.0 as int].attributes@)
}

/// Numbers that a rule read of a request at its admission (`StepRule::read_at_admission`). What
/// each one means is the rule's to say (`StepRule::read_ok`); the engine keeps them beside the
/// request.
pub struct AdmissionValues {
    /// Single numbers.
    pub numbers: [u64; 4],
    /// A list of tokens, such as those that end the answer.
    pub token_ids: Few<u32>,
}

/// The one word of an integer tensor, if it has just one, of 32 bits. The body that
/// `place_rises_exec` has for every rule reads by it, so the crates of the rules see it.
pub fn lone_word(t: &TensorData) -> (r: Option<u32>)
    ensures
        r matches Some(v) ==> t@.wf() && t@.codec is Int && t@.words() == seq![v as int],
{
    let w = t.as_ref().words()?;
    if w.len() != 1 {
        return None;
    }
    let v = w.word(0)?;
    if v < 0 || v > u32::MAX as i128 {
        return None;
    }
    assert(t@.words() =~= seq![v as int]);
    Some(v as u32)
}

// ---------------------------------------------------------------- The trait
/// How requests advance, for one kind of output, over the op list `O`. A record adds up to
/// `width()` candidates to a request. The trait has no word for why a step is a candidate or for
/// the order in which places are filled: a rule that promises an order says so in its own
/// `commit_ok` and `log_ok`.
pub trait StepRule<O: OpList>: DecodeSpec<O> + Send + Sync {
    /// What the rule remembers about a request from one record to the next; `()` for a rule that
    /// needs nothing.
    type ReqState: Send;

    /// How many candidate steps one record may add to a request.
    spec fn width(&self) -> nat;

    /// The width, executable.
    fn width_exec(&self) -> (n: u32)
        ensures
            n == self.width(),
            n >= 1,
    ;

    /// The outputs that may be kept. The engine asks nothing more of an output: a rule that keeps
    /// every one promises nothing of the numbers that its clients get.
    spec fn valid_set(&self) -> ISet<TensorDataV>;

    /// The output may be kept. An op that made no choice says so in its output (a sampler writes a
    /// negative token); the engine drops a kept step with such an output and every step after it,
    /// and ends the request.
    fn valid(&self, out: &TensorRef<'_>) -> (b: bool)
        requires
            out@.wf(),
        ensures
            b == self.valid_set().contains(out@),
    ;

    /// The requests this rule serves.
    spec fn admits_ok(&self, q: ReqInput) -> bool;

    /// `admits_ok`, checked at submission. Nothing is known about the request: a client wrote it.
    fn admits(&self, q: &Request) -> (b: bool)
        ensures
            b ==> self.admits_ok(q.den()),
    ;

    /// The most steps the request's chain can have: the steps that take in its input, and those
    /// that go on from an output. Candidates of one record may run up to `width() - 1` steps past
    /// it, and are then not kept. Admission compares the sum with the places the deployment has.
    spec fn max_steps(&self, q: ReqInput) -> nat;

    /// `max_steps`, executable; `None` when it does not fit. A client chooses the sizes, so the sum
    /// may overflow.
    fn max_steps_exec(&self, q: &Request) -> (n: Option<u64>)
        requires
            self.admits_ok(q.den()),
        ensures
            match n {
                Some(k) => k == self.max_steps(q.den()),
                None => self.max_steps(q.den()) > u64::MAX,
            },
    ;

    /// The seed the request itself gives, if this rule has one and the request gives it. Admission
    /// then uses it as the request's `resolved_seed`; otherwise it draws a number.
    spec fn client_seed(&self, q: ReqInput) -> Option<u64>;

    /// `client_seed`, executable.
    fn client_seed_exec(&self, q: &Request) -> (s: Option<u64>)
        requires
            self.admits_ok(q.den()),
        ensures
            s == self.client_seed(q.den()),
    ;

    /// The value of leaf `n`, marked `ByPlace`, at a step with `at` steps before it on each edge: a
    /// position. It gets no request, so requests that share the step cannot differ in it.
    spec fn place_leaf(&self, at: Depth, n: GraphNodeId) -> TensorDataV;

    /// The value of leaf `n`, marked by request, at such a step of a request: a sampling setting, a
    /// seed.
    spec fn request_leaf(
        &self,
        q: ReqInput,
        resolved_seed: u64,
        at: Depth,
        n: GraphNodeId,
    ) -> TensorDataV;

    /// The shape of leaf `n`'s value, the same for every request and every place: of `place_leaf`
    /// when `by_place`, else of `request_leaf`. A session checks it against the graph when it
    /// opens.
    spec fn leaf_shape(&self, n: GraphNodeId, by_place: bool) -> Seq<nat>;

    /// `leaf_shape`, executable.
    fn leaf_shape_exec(&self, n: NodeIx, by_place: bool) -> (s: Vec<u64>)
        requires
            Self::links(self.words()).names(reference_node_id(n.0)),
        ensures
            nats(s@) == self.leaf_shape(reference_node_id(n.0), by_place),
    ;

    /// Every leaf the links name has a value at every place: an integer tensor, whose meaning needs
    /// no codec, of the shape the rule says.
    proof fn lemma_leaf_named(&self, q: ReqInput, resolved_seed: u64, at: Depth, n: GraphNodeId)
        requires
            self.admits_ok(q),
            Self::links(self.words()).names(n),
        ensures
            self.place_leaf(at, n).wf() && self.place_leaf(at, n).codec is Int,
            self.request_leaf(q, resolved_seed, at, n).wf() && self.request_leaf(
                q,
                resolved_seed,
                at,
                n,
            ).codec is Int,
            self.place_leaf(at, n).shape == self.leaf_shape(n, true),
            self.request_leaf(q, resolved_seed, at, n).shape == self.leaf_shape(n, false),
    ;

    /// **A leaf's value depends on the depths on the links' own edges alone**, so it stays the same
    /// when a step's depth changes on another edge.
    proof fn lemma_leaf_by_links(
        &self,
        q: ReqInput,
        resolved_seed: u64,
        a: Depth,
        b: Depth,
        n: GraphNodeId,
    )
        requires
            same_depths(a, b, Self::links(self.words())),
        ensures
            self.place_leaf(a, n) == self.place_leaf(b, n),
            self.request_leaf(q, resolved_seed, a, n) == self.request_leaf(q, resolved_seed, b, n),
    ;

    /// `place_leaf`, executable: what the engine stages. It gets the depths on the links' own
    /// edges, so a rule can read no other.
    fn place_leaf_exec(&self, on: &Depths, at: Ghost<Depth>, n: NodeIx) -> (t: TensorData)
        requires
            Self::links(self.words()).marks(reference_node_id(n.0), LeafDependence::ByPlace),
            on.agree(at@, Self::links(self.words())),
        ensures
            t@ == self.place_leaf(at@, reference_node_id(n.0)),
    ;

    /// The first of the numbers that `place_leaf` has at `steps` steps, one after the other, if
    /// each is one more than the one before it. `on` is the place of the first step; `at` says each
    /// step's. So a batched request that takes in a piece of a prompt gets its positions without a
    /// look at each of them. `None`: a record of a plan with batch tokens that reads the leaf is
    /// refused. A rule need not write this: it is then asked for each step's tensor, which is right
    /// and slow.
    fn place_rises_exec(&self, on: &Depths, at: Ghost<StepDepths>, n: NodeIx, steps: usize) -> (x:
        Option<u32>)
        requires
            Self::links(self.words()).marks(reference_node_id(n.0), LeafDependence::ByPlace),
            forall|k: int|
                0 <= k < steps ==> on.agree_shifted_by(
                    k,
                    #[trigger] at@(k),
                    Self::links(self.words()),
                ),
        ensures
            x matches Some(v) ==> v + steps <= i32::MAX && forall|k: int|
                0 <= k < steps ==> {
                    let t = self.place_leaf(#[trigger] at@(k), reference_node_id(n.0));
                    t.wf() && t.codec is Int && t.words() == seq![v + k]
                },
    {
        let mut first: u32 = 0;
        let mut k: usize = 0;
        while k < steps
            invariant
                k <= steps && first + k <= i32::MAX,
                Self::links(self.words()).marks(reference_node_id(n.0), LeafDependence::ByPlace),
                forall|i: int|
                    0 <= i < steps ==> on.agree_shifted_by(
                        i,
                        #[trigger] at@(i),
                        Self::links(self.words()),
                    ),
                forall|i: int|
                    0 <= i < k ==> {
                        let t = self.place_leaf(#[trigger] at@(i), reference_node_id(n.0));
                        t.wf() && t.codec is Int && t.words() == seq![first + i]
                    },
            decreases steps - k,
        {
            let here = Depths {
                across: on.across.checked_add(k as u64)?,
                within: on.within.checked_add(k as u64)?,
                input: on.input.checked_add(k as u64)?,
            };
            assert(on.agree_shifted_by(k as int, at@(k as int), Self::links(self.words())));
            let t = self.place_leaf_exec(&here, Ghost(at@(k as int)), n);
            let v = lone_word(&t)?;
            if k == 0 {
                first = v;
            } else if v != first + k as u32 {
                return None;
            }
            if first >= i32::MAX as u32 - k as u32 {
                return None;
            }
            k += 1;
        }
        Some(first)
    }

    /// Whether leaf `n`, marked `ByPlace`, is a step's plain place: at each place that a `u32`
    /// holds, its value is one integer word, the number of steps before it on the input edge
    /// (`plain_place`). A plan may then state this of the leaf's values. `false`: the rule says
    /// nothing of it. A rule need not write this.
    fn is_place(&self, n: NodeIx) -> (r: bool)
        requires
            Self::links(self.words()).marks(reference_node_id(n.0), LeafDependence::ByPlace),
        ensures
            r ==> forall|at: Depth|
                at(Self::links(self.words()).input_edge) <= u32::MAX ==> is_word(
                    #[trigger] self.place_leaf(at, reference_node_id(n.0)),
                    at(Self::links(self.words()).input_edge) as int,
                ),
    {
        false
    }

    /// `request_leaf`, executable.
    fn request_leaf_exec(
        &self,
        q: &Request,
        resolved_seed: u64,
        on: &Depths,
        at: Ghost<Depth>,
        n: NodeIx,
    ) -> (t: TensorData)
        requires
            self.admits_ok(q.den()),
            Self::links(self.words()).marks(reference_node_id(n.0), LeafDependence::ByRequestLocal),
            on.agree(at@, Self::links(self.words())),
        ensures
            t@ == self.request_leaf(q.den(), resolved_seed, at@, reference_node_id(n.0)),
    ;

    /// **Leaf `n` has one value for a request at all its steps**, as a sampling setting has. The
    /// engine then asks for it once, when the request is admitted, and each step points at what it
    /// got ([`KeptLeaves`](super::kept_leaves::KeptLeaves)). `false`: a session with a plan with
    /// batch tokens that reads the leaf is refused by name when it opens, never at a step. A rule
    /// without such a leaf need not write this.
    fn leaf_stays_exec(&self, n: NodeIx) -> (b: bool)
        ensures
            b ==> forall|q: ReqInput, seed: u64, a: Depth, c: Depth|
                #![trigger self.request_leaf(q, seed, a, reference_node_id(n.0)), self.request_leaf(q, seed, c, reference_node_id(n.0))]
                self.request_leaf(q, seed, a, reference_node_id(n.0)) == self.request_leaf(
                    q,
                    seed,
                    c,
                    reference_node_id(n.0),
                ),
    {
        false
    }

    /// `s` is a state a request starts with.
    spec fn starts_with(&self, q: ReqInput, s: Self::ReqState) -> bool;

    /// The state of an admitted request.
    fn start(&self, q: &Request) -> (s: Self::ReqState)
        requires
            self.admits_ok(q.den()),
        ensures
            self.starts_with(q.den(), s),
    ;

    /// Which values may be put into the steps `up` describes, given the output committed just
    /// before them. A proposed token is allowed only where `commit_ok` later proves it equal to an
    /// output.
    spec fn feed_ok(
        &self,
        last: Seq<Option<TensorDataV>>,
        up: Seq<Option<u32>>,
        fed: Seq<TensorDataV>,
    ) -> bool;

    /// **A token fed where no candidate stands is the output before it**: where `up[j]` is `None`,
    /// `feed_ok` lets in only a value that means what the committed output `last[j]` means. So a
    /// step the engine feeds after a delivered output computes on that output's token
    /// (`fed_from_emitted` in the request map), whatever the leaf's format.
    proof fn lemma_feed_meaning(
        &self,
        last: Seq<Option<TensorDataV>>,
        up: Seq<Option<u32>>,
        fed: Seq<TensorDataV>,
        cx: coral_spec::model::eval::CodecEnv,
        j: int,
    )
        requires
            self.feed_ok(last, up, fed),
            0 <= j < up.len(),
            j < fed.len(),
            up[j] is None,
        ensures
            j < last.len(),
            last[j] matches Some(t) && t.meaning(cx) == fed[j].meaning(cx),
    ;

    /// **The node that joins them treats a token that a step took on the device and the same token
    /// from its leaf alike**: what that node may give from the output `y` of the step before,
    /// whatever the leaf holds (`x`), it may give from a leaf that holds `y`, with no output. So a
    /// run whose step read a token on the device may be read as one in which the host fed it. This
    /// is asked of every node of the graph that reads over the feed edge, so also of the copy of it
    /// on another GPU. A rule without a feed edge has none.
    proof fn lemma_join_either(
        &self,
        pe: SemanticsEnv,
        d: Deployment,
        join: GraphNodeId,
        x: Tensor,
        y: Tensor,
        v: Tensor,
    )
        requires
            rule_checked::<O, Self>(d, pe, *self),
            optimized_graph(d).nodes.contains_key(join),
            feeds(optimized_graph(d).nodes[join].inputs, Self::links(self.words())),
            (pe.policy.rel)(optimized_graph(d).nodes[join].op, seq![seq![x], seq![y]], v),
        ensures
            (pe.policy.rel)(
                optimized_graph(d).nodes[join].op,
                seq![seq![y], Seq::<Tensor>::empty()],
                v,
            ),
    ;

    /// `feed_ok`, decided. It may refuse more.
    fn feed_check(
        &self,
        last: &[Option<TensorRef<'_>>],
        up: &[Option<u32>],
        fed: &[TensorRef<'_>],
    ) -> (ok: bool)
        ensures
            ok ==> self.feed_ok(last_views(last@), up@, tensors(fed@)),
    ;

    /// What this rule promises about its decision, beyond `selection_ok`, and about its state
    /// before and after.
    spec fn commit_ok(
        &self,
        c: GhostCandidates,
        a: GhostAdvance,
        before: Self::ReqState,
        after: Self::ReqState,
    ) -> bool;

    /// Decides which candidates are kept and where the request goes on from.
    fn commit<'a>(&self, c: &Candidates<'a>, decode_state: &mut Self::ReqState) -> (a: Advance<'a>)
        requires
            1 <= c@.len() <= self.width(),
            c@.wf(),
            c@.fed matches Some(f) ==> self.feed_ok(c@.last, c@.up, f),
        ensures
            selection_ok(c@, a@),
            self.commit_ok(c@, a@, *old(decode_state), *final(decode_state)),
            a.commit@ == (GhostCommit {
                req: c@.req,
                outs: picked(c@.outs, a@.kept),
                steps: picked(c@.steps, a@.kept),
            }),
    ;

    /// **`x` is what the rule allows as the whole output of the client of request `q`**, of the
    /// outputs `outs` of its steps: what the cuts give together, and when the request is called
    /// done. In the release claim it is the rule's cut (`ClaimRule::cut`), so for whoever serves a
    /// rule it is what the rule promises to its clients. The claim says beside it that the tokens
    /// of `x` are the outputs' own, in order; how many, where to stop and when to say done is said
    /// here alone.
    spec fn output_cut_ok(&self, q: ReqInput, x: ClientOutput, outs: Seq<TensorDataV>) -> bool;

    /// **`output_cut_ok` refuses something, for every request that the rule admits.** One that
    /// allows anything has no such proof, and would say nothing to a client.
    proof fn lemma_cut_refuses(&self, q: ReqInput) -> (r: (ClientOutput, Seq<TensorDataV>))
        requires
            self.admits_ok(q),
        ensures
            !self.output_cut_ok(q, r.0, r.1),
    ;

    /// What this rule promises about what it sends.
    spec fn cut_ok(&self, c: GhostCommit, q: ReqInput, before: nat, x: GhostCut) -> bool;

    /// Turns kept steps into what the client gets. `before`: the output steps of this request
    /// delivered earlier.
    fn cut(&self, c: &Commit<'_>, q: &Request, before: u64) -> (x: CommitOutput)
        requires
            c@.steps.len() == c@.outs.len() >= 1,
            forall|i: int|
                0 <= i < c@.outs.len() ==> (#[trigger] c@.outs[i]).wf()
                    && self.valid_set().contains(c@.outs[i]),
            before + c@.outs.len() <= u64::MAX,
            self.admits_ok(q.den()),
        ensures
            self.cut_ok(c@, q.den(), before as nat, x@),
    ;

    /// `x` is what the rule reads of the request `q` once, when it is admitted. A rule that reads
    /// nothing at admission need not write this.
    open spec fn read_ok(&self, q: ReqInput, x: AdmissionValues) -> bool {
        true
    }

    /// What the rule reads of an admitted request once, for all its deliveries: a request names its
    /// parameters, and looking one up by its name at each token is costly. `None`: the rule reads
    /// the request itself each time. A rule need not write this.
    fn read_at_admission(&self, q: &Request) -> (x: Option<AdmissionValues>)
        requires
            self.admits_ok(q.den()),
        ensures
            x matches Some(x) ==> self.read_ok(q.den(), x),
    {
        None
    }

    /// `cut`, with what the rule read of the request at its admission. A rule need not write this.
    fn cut_read(
        &self,
        c: &Commit<'_>,
        q: &Request,
        read: &Option<AdmissionValues>,
        before: u64,
    ) -> (x: CommitOutput)
        requires
            c@.steps.len() == c@.outs.len() >= 1,
            forall|i: int|
                0 <= i < c@.outs.len() ==> (#[trigger] c@.outs[i]).wf()
                    && self.valid_set().contains(c@.outs[i]),
            before + c@.outs.len() <= u64::MAX,
            self.admits_ok(q.den()),
            *read matches Some(x) ==> self.read_ok(q.den(), x),
        ensures
            self.cut_ok(c@, q.den(), before as nat, x@),
    {
        self.cut(c, q, before)
    }

    /// What the history satisfies.
    spec fn log_ok(&self, w: Served, h: Deliveries<Self::ReqState>) -> bool;

    /// **What the history gave a client is what the release claim allows**: tokens of the outputs
    /// of one chain of the request's own steps, cut as `output_cut_ok` says. The steps are those
    /// whose tokens were sent, the first that the request keeps (`first_kept_steps`): the last
    /// record may have kept more than the cut sent. It holds whatever the devices did.
    proof fn lemma_client_output_ok(
        &self,
        w: Served,
        h: Deliveries<Self::ReqState>,
        q: ReqId,
    ) -> (r: (Seq<StepId>, Seq<TensorDataV>))
        requires
            self.log_ok(w, h),
            steps_owned(w.m, h),
            w.m.contains_key(q) ==> self.admits_ok(w.m[q].input),
            client_output_of(h, q).chunks.len() > 0 || client_output_of(h, q).done,
        ensures
            w.m.contains_key(q),
            chain_ok(w, Self::links(self.words()), self.valid_set(), q, r.0, r.1),
            output_tokens_in_order(client_output_of(h, q), r.1),
            self.output_cut_ok(w.m[q].input, client_output_of(h, q), r.1),
            first_kept_steps(h, q, r.0),
    ;

    /// **What a request that goes on has kept is one chain**: the steps of all its commits, one
    /// after the other, with their outputs, whether their tokens were sent or not. So a request
    /// that is preempted can be run again after all of them. It is asked of a rule whose steps are
    /// fed their tokens: no other has a request run again. A fed rule that keeps several branches
    /// of a request at once cannot show it.
    proof fn lemma_kept_chain(&self, w: Served, h: Deliveries<Self::ReqState>, q: ReqId)
        requires
            self.log_ok(w, h),
            steps_owned(w.m, h),
            !ended(h, q),
            Self::links(self.words()).fed,
        ensures
            chain_ok(
                w,
                Self::links(self.words()),
                self.valid_set(),
                q,
                steps_kept(h, q),
                outputs_kept(h, q),
            ),
            forall|i: int|
                0 <= i < h.len() && (#[trigger] h[i]).req == q ==> w.m.contains_key(q)
                    && steps_kept(h, q).len() > 0,
    ;

    /// `log_ok` holds before anything was delivered.
    proof fn lemma_init(&self, w: Served)
        ensures
            self.log_ok(w, Seq::empty()),
    ;

    /// Admitting requests, linking steps, adding records and reading outputs back deliver nothing,
    /// and keep `log_ok`.
    proof fn lemma_extend(&self, w: Served, w2: Served, h: Deliveries<Self::ReqState>)
        requires
            self.log_ok(w, h),
            w2.sem == w.sem && w2.d == w.d,
            run_extends(w.r, w2.r),
            requests_kept(w.m, w2.m),
        ensures
            self.log_ok(w2, h),
    ;

    /// A delivery keeps `log_ok`: the engine delivers only what `commit` and `cut` returned, for
    /// steps it linked and ran.
    proof fn lemma_append(
        &self,
        w: Served,
        h: Deliveries<Self::ReqState>,
        s: Delivered<Self::ReqState>,
    )
        requires
            self.log_ok(w, h),
            delivered(
                RuleShape { links: Self::links(self.words()), valid: self.valid_set() },
                w,
                h,
                s,
            ),
            self.admits_ok(w.m[s.req].input),
            match s.judged {
                None => self.starts_with(w.m[s.req].input, s.before),
                Some(Judged { c, advance, .. }) => {
                    &&& 1 <= c.len() <= self.width()
                    &&& self.commit_ok(c, advance, s.before, s.after)
                    &&& c.fed matches Some(f) ==> self.feed_ok(c.last, c.up, f)
                },
            },
            s.commit.steps.len() > 0 ==> self.cut_ok(
                s.commit,
                w.m[s.req].input,
                delivered_steps(h, s.req),
                s.cut,
            ),
        ensures
            self.log_ok(w, h.push(s)),
    ;

    /// What was delivered is in the run cut at record `f`, so the log holds of the cut run, which
    /// is the run the claim is about. What pins an entry to the cut is the steps it committed, all
    /// below the cut step graph's length (a step there is in a record below `f`,
    /// `lemma_record_below`), and its request in the cut table; an entry's record number, which no
    /// step pins for an entry that only ends a request, is not asked.
    proof fn lemma_settled(&self, w: Served, w2: Served, h: Deliveries<Self::ReqState>, f: nat)
        requires
            self.log_ok(w, h),
            w2.sem == w.sem && w2.d == w.d,
            run_below(w.r, w2.r, f),
            requests_cut(w.m, w2.m),
            entries_in(h, w2.r.step_graph.steps.len(), w2.m),
        ensures
            self.log_ok(w2, h),
    ;

    /// **A rule keeps a step only if the token it was fed is the output before it, and only on
    /// steps that it kept.** `feed_ok` lets a rule feed proposed tokens; this is where it owes that
    /// no proposed token that was rejected is kept, and that no kept step goes on from one. It is
    /// read off the history alone, so nothing is checked for it when a step runs. The first half is
    /// of a rule whose steps are fed a token. The second is of every rule, fed or not: a step that
    /// reads the step before through a window of the graph reads a kept one. `links_ok` helps: it
    /// asks that a rule's steps go on over edges that its history follows (`steps_follow_links`).
    /// The release claim rests on it (`lemma_first_alone`). It is not asked that no step is kept
    /// twice: the token stream shows that of itself (`lemma_stream_once`).
    proof fn lemma_committed_fed(&self, w: Served, h: Deliveries<Self::ReqState>)
        requires
            self.log_ok(w, h),
            links_ok(optimized_graph(w.d), Self::links(self.words())),
            starts_placed(w, Self::links(self.words())),
            steps_owned(w.m, h),
        ensures
            Self::links(self.words()).fed ==> committed_fed_ok(w, Self::links(self.words()), h),
            committed_closed(w, Self::links(self.words()), h),
    ;
}

} // verus!
