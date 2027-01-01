//! **What running code sees of a live step, and what that says of the session's parts**, for a
//! proof in another crate that has a real session at hand. The engine keeps of each live step its
//! number, its parent, its request, its stage and the tokens that its chain took in. A program
//! compares these. Only what it cannot see is taken from the invariant (`ExecutionParts::holds`):
//! the chain of a batched request (`lemma_row_before`), and what the run holds at each leaf of the
//! step (`lemma_shown_row`, `lemma_shown_place`, `lemma_shown_asked`).
//!
//! A step that takes in no token, such as a round of a block, which reads the round before it, has
//! no such tokens. For it a program sees the two steps that it follows: the last step of the input,
//! and the round before (`shown_round`). `lemma_last_before` says the same of them for the record
//! that ran it.
//!
//! There are three looks ([`CheckedExecution::shown_step`], [`CheckedExecution::shown_round`],
//! [`CheckedExecution::shown_asked`]). They change nothing, and no serving code calls them.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "specifications and proofs: plain cargo strips what reads them"
    )
)]
use super::super::names::StepName;
use super::super::checked_execution::CheckedExecution;
use super::*;
use coral_runtime_execution::session::control::StepHandle;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::leaves_given::{
    leaf_value_rules, leaf_due, leaf_ground, leaf_held, lemma_no_value_leaf, run_leaves,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::in_session::{
    kept_for, lemma_recorded_lines, names_recorded,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::{lemma_batched_requests_lines, named_as};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::groups::lemma_state;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::request_table::first_lines;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::tokens_read::learned_was_read;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::{seen::word_at, session::every_word};
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::read_back::lemma_word_feed;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::steps_took::{rows_right, steps_right};
use coral_runtime_table_checks::batch::Batch;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::frame_names::last_step::OneRequestInvocation;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{
    input_tokens_of, step_graph_links, edge, schema_links, input_edge, lemma_agrees_at,
    lemma_chain_parent_at, lemma_step_graph_links, lemma_input_edge, lemma_parent_known, line,
    num_is, record_below, steps_asked,
};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::data::reference_node_id;
use coral_graph_ir::ids::NodeIx;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::links::LeafDependence;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{
    Served, steps_before_on_edges, input_value, steps_before, takes_input_token,
};
use coral_runtime_plugin::plugin::step_rule::Depths;
use coral_spec::serving::request::{Depth, ReqInput};
use coral_runtime_plugin::plugin::tensor::TensorData;
use coral_spec::model::value::TensorDataV;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::optimized_graph;
use coral_spec::model::graph::{EdgeId, StageId, StepId};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{is_pad, parent};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::input_node;
use vstd::slice::{slice_subrange, slice_to_vec};

verus! {

/// What the engine keeps of a live step that took in known tokens.
pub struct ShownStep {
    /// Its number in the run.
    pub number: usize,
    /// The number of the step before it on the input edge. `None`: it is the first of its chain.
    pub before: Option<usize>,
    /// Its request's number.
    pub request: u64,
    /// Its stage.
    pub stage: u64,
    /// The token that this step took in itself.
    pub input_token: TensorData,
}

/// What the engine keeps of any live step, whatever it took in: its request, its stage and the
/// steps that it follows.
pub struct ShownRound {
    /// Its number in the run.
    pub number: usize,
    /// The number of the step before it on the input edge. For a round it is the last step of the
    /// request's input.
    pub before: Option<usize>,
    /// The number of the step that it goes on from, on the edge between records. `None`: there is
    /// none, as at a request's first round.
    pub back: Option<usize>,
    /// Its request's number.
    pub request: u64,
    /// Its stage.
    pub stage: u64,
}

/// The depth of a step with no step before it on any edge.
// verus-lint: allow(no-new-open-spec): one constant, which an example's proof reads as stated
pub open spec fn no_depth() -> Depth {
    |e: EdgeId| 0nat
}

/// The tensor that integer values mean, in any codec environment.
// verus-lint: allow(no-new-open-spec): one list of numbers, which an example's proof computes
pub open spec fn ints_of(v: TensorDataV) -> Tensor {
    Seq::new(v.count(), |i: int| v.words()[i] as real)
}

impl<O: OpList, R: StepRule<O>, P: PageReusePolicy, B: Backend, K: HostKernel<B>, W> ExecutionParts<
    O,
    R,
    P,
    B,
    K,
    W,
> {
    /// The step rule's links, for a reader outside this crate.
    pub proof fn lemma_links_are(self)
        ensures
            self.links() == R::links(self.startup.rule.words()),
    {
    }

    /// The step before `s` on the input edge.
    pub closed spec fn before(self, s: StepId) -> Option<StepId> {
        parent(self.handle.steps().step_graph(), s, self.links().input_edge)
    }

    /// The step that `s` goes on from, on the edge between records.
    pub closed spec fn back(self, s: StepId) -> Option<StepId> {
        parent(self.handle.steps().step_graph(), s, self.links().across)
    }

    /// How many steps `s` has before it on the input edge: its place in the request's tokens.
    pub closed spec fn place(self, s: StepId) -> nat {
        steps_before(
            optimized_graph(self.startup.d),
            self.handle.steps().step_graph(),
            s,
            self.links().input_edge,
        )
    }

    /// **`x` is what the engine keeps of a live step** whose chain took in `token_ids`.
    // verus-lint: allow(bytes): the tokens that a step took in, as the engine keeps them
    pub closed spec fn step_shown(self, x: ShownStep, token_ids: Seq<u8>) -> bool {
        let l = self.handle.steps();
        exists|t: StepHandle|
            {
                &&& (#[trigger] l.fact(t)) matches Some(f) && f.step == Some(
                    StepId(x.number as nat),
                ) && f.req == ReqId(x.request) && f.token_ids == Some(token_ids)
                &&& x.number < l.step_graph().steps.len()
                    && l.step_graph().steps[x.number as int].stage == StageId(x.stage as nat)
                &&& num_is(x.before, self.before(StepId(x.number as nat)))
                &&& input_tokens_of(l.schema(), token_ids).len() > 0 && x.input_token@
                    == input_tokens_of(l.schema(), token_ids).last()
            }
    }

    /// **`x` is what the engine keeps of a live step**, whatever it took in.
    pub closed spec fn round_shown(self, x: ShownRound) -> bool {
        let (l, s) = (self.handle.steps(), StepId(x.number as nat));
        &&& exists|t: StepHandle|
            (#[trigger] l.fact(t)) matches Some(f) && f.step == Some(s) && f.req == ReqId(x.request)
        &&& x.number < l.step_graph().steps.len() && l.step_graph().steps[x.number as int].stage
            == StageId(x.stage as nat)
        &&& num_is(x.before, self.before(s)) && num_is(x.back, self.back(s))
    }

    /// `v` is what the rule gives leaf `n` for the input of request `q`, at a step with no step
    /// before it.
    pub closed spec fn asked_shown(self, q: ReqId, n: GraphNodeId, v: TensorDataV) -> bool {
        let reqs = self.handle.steps().requests().reqs;
        reqs.contains_key(q) && v == self.startup.rule.request_leaf(
            reqs[q].input,
            reqs[q].resolved_seed,
            no_depth(),
            n,
        )
    }

    /// For a session that nothing stopped: a run that it can be. The run's steps are the engine's.
    proof fn lemma_shown_run(self) -> (w: Served)
        requires
            self.holds() && !self.stopped,
        ensures
            self.is_run(w) && self.run_holds(w) && w.r.step_graph
                == self.handle.steps().step_graph() && w.r.ingress == self.took.values && w.d
                == self.startup.d,
            w.sem == sem_of(self.startup.pe),
            self.handle.inv() && self.handle.steps().inv() && self.handle.rule()
                == self.startup.rule,
            self.links().input_edge == input_edge(self.handle.steps().schema())->Some_0,
            self.links().across == edge(
                self.handle.steps().schema(),
                self.handle.steps().schema().rule.across as int,
            ),
            self.links().load_stage == StageId(self.handle.steps().schema().load_stage as nat),
            self.path.next == self.path.lists.2.len(),
    {
        let w = choose|w: Served| #[trigger] self.is_run(w);
        reveal(clauses::engine_right);
        reveal(clauses::caught_up);
        reveal(clauses::numbers_right);
        reveal(clauses::written_right);
        lemma_state(self.path, self.startup.d);
        let all = self.handle.steps().step_graph().steps;
        assert(all.take(all.len() as int) =~= all);
        self.handle.lemma_steps();
        self.handle.lemma_schema();
        lemma_step_graph_links(self.links());
        lemma_input_edge(self.handle.steps().schema());
        reveal(schema_links);
        w
    }

    /// **The chain of a batched request, step by step**: its first step has no step before it, and
    /// each other step has the preceding one of the chain before it.
    pub proof fn lemma_row_before(self, q: int, b: Batch, s: int)
        requires
            self.holds() && !self.stopped,
            0 <= q < self.path.lists.2.len() && self.kinds[q] == SubmittedAs::Tokens(b),
            0 <= s < b.den().len() && b.den()[s].chain.len() > 0,
        ensures
            forall|i: int|
                0 <= i < b.den()[s].chain.len() ==> self.before(#[trigger] b.den()[s].chain[i])
                    == if i == 0 {
                    None
                } else {
                    Some(b.den()[s].chain[i - 1])
                },
    {
        let w = self.lemma_shown_run();
        let (h, k, c) = (self.producer_session_parts(), q as nat, b.den()[s].chain);
        assert(names_recorded(h, w.r, k)) by {
            reveal(clauses::names_right);
        }
        lemma_recorded_lines(h, w.r, k);
        assert(named_as(h.lists.2[q], q, h.kinds[q], kept_for(h, q)));
        lemma_batched_requests_lines(w.r.step_graph, h.steps.schema(), h.kinds[q]);
        let (d, e) = (w.r.step_graph, self.links().input_edge);
        assert forall|i: int| 0 <= i < c.len() implies self.before(#[trigger] c[i]) == if i == 0 {
            None
        } else {
            Some(c[i - 1])
        } by {
            lemma_chain_parent_at(d, c.last(), e, c, i);
        }
    }

    /// **The steps of a record of one request, and what each follows.** The input steps are a
    /// chain, and the first has no step before it. The step that gives an output, if the record
    /// runs one, has the last input step before it and goes on from `last_step.back`.
    pub proof fn lemma_last_before(self, q: int, last_step: OneRequestInvocation, buffer_part: u32)
        requires
            self.holds() && !self.stopped,
            0 <= q < self.path.lists.2.len() && self.kinds[q] == (SubmittedAs::OneRequest {
                last_step,
                buffer_part,
            }),
        ensures
            last_step.input.len() > 0,
            forall|i: int|
                0 <= i < last_step.input.len() ==> self.before(#[trigger] last_step.input[i])
                    == if i == 0 {
                    None
                } else {
                    Some(last_step.input[i - 1])
                },
            last_step.last matches Some(s) ==> self.before(s) == Some(last_step.input.last())
                && self.back(s) == last_step.back,
    {
        let w = self.lemma_shown_run();
        let (h, k, c) = (self.producer_session_parts(), q as nat, last_step.input);
        assert(names_recorded(h, w.r, k)) by {
            reveal(clauses::names_right);
        }
        lemma_recorded_lines(h, w.r, k);
        assert(named_as(h.lists.2[q], q, h.kinds[q], kept_for(h, q)));
        lemma_batched_requests_lines(w.r.step_graph, h.steps.schema(), h.kinds[q]);
        let (d, e) = (w.r.step_graph, self.links().input_edge);
        assert forall|i: int| 0 <= i < c.len() implies self.before(#[trigger] c[i]) == if i == 0 {
            None
        } else {
            Some(c[i - 1])
        } by {
            lemma_chain_parent_at(d, c.last(), e, c, i);
        }
    }

    /// What a look at any live step says of the two steps that it follows.
    pub proof fn lemma_round_before(self, x: ShownRound)
        requires
            self.round_shown(x),
        ensures
            num_is(x.before, self.before(StepId(x.number as nat))),
            num_is(x.back, self.back(StepId(x.number as nat))),
    {
    }

    /// What a look at a step says of the step before it.
    pub proof fn lemma_shown_before(self, x: ShownStep, token_ids: Seq<u8>)
        requires
            self.step_shown(x, token_ids),
        ensures
            num_is(x.before, self.before(StepId(x.number as nat))),
    {
    }

    /// The first step of a chain has place 0.
    pub proof fn lemma_place_first(self, s: StepId)
        requires
            self.before(s) is None,
        ensures
            self.place(s) == 0,
    {
        reveal_with_fuel(steps_before, 1);
    }

    /// The step after `p` has the next place, in a graph with no padding stage.
    pub proof fn lemma_place_next(self, s: StepId, p: StepId)
        requires
            self.before(s) == Some(p),
            optimized_graph(self.startup.d).padding.pad is None,
        ensures
            self.place(s) == self.place(p) + 1,
    {
        reveal_with_fuel(steps_before, 1);
        assert(p.0 < s.0);
    }

    /// **What the run holds at the input leaf of a step that was looked at**: the token that it
    /// took in, given by a client or fed from an output. This is for a rule without a kind of
    /// auxiliary input; with one, a key can stand in the place of a token.
    pub proof fn lemma_shown_row(self, x: ShownStep, token_ids: Seq<u8>)
        requires
            self.holds() && !self.stopped && self.step_shown(x, token_ids)
                && x.input_token@.codec is Int,
            self.links().feed is None,
        ensures
            ({
                let id = ValueId { step: StepId(x.number as nat), node: self.links().input_node };
                self.took.values.contains_key(id) && (self.links().aux_input_kinds.len() == 0
                    ==> self.took.values[id] == ints_of(x.input_token@))
            }),
    {
        let w = self.lemma_shown_run();
        let (l, s, n) = (
            self.handle.steps(),
            StepId(x.number as nat),
            self.handle.steps().step_graph().steps.len(),
        );
        let t = choose|t: StepHandle|
            (#[trigger] l.fact(t)) matches Some(f) && f.step == Some(s) && f.token_ids == Some(
                token_ids,
            );
        // No step takes a token on the device, so none was told one since: what the host knows of
        // it is what it was given.
        assert(!l.learned().contains(s)) by {
            reveal(clauses::learned_right);
            reveal(learned_was_read);
            if l.learned().contains(s) {
                let a = word_at(w.d, self.links(), every_word());
                let _ = lemma_word_feed(w.r, a, w.r.emitted, s);
            }
        }
        self.handle.lemma_steps();
        l.lemma_last_row(t);
        l.lemma_lines();
        assert(rows_right(w, self.links(), l.requests())) by {
            reveal(clauses::requests_right);
            reveal(steps_right);
        }
        reveal(rows_right);
        let y = record_below(l.requests(), n);
        assert(y.steps[s.0 as int] == l.requests().steps[s.0 as int]);
        lemma_agrees_at(w.r, self.links(), w.sem.codecs, y, s);
        assert(line(y.steps, s).token == Some(x.input_token@));
    }

    /// What the run holds at a leaf other than the input leaf, for a step that was looked at: the
    /// rule's value.
    proof fn lemma_shown_leaf(self, x: ShownStep, token_ids: Seq<u8>, n: GraphNodeId) -> (v:
        TensorDataV)
        requires
            self.holds() && !self.stopped && self.step_shown(x, token_ids),
            n != self.links().input_node && input_node(self.startup.d, n) && self.leaf_there(
                StageId(x.stage as nat),
                n,
            ),
        ensures
            ({
                let (reqs, id) = (
                    self.handle.steps().requests().reqs,
                    ValueId { step: StepId(x.number as nat), node: n },
                );
                let (at, a) = (
                    steps_before_on_edges(
                        optimized_graph(self.startup.d),
                        self.handle.steps().step_graph(),
                        id.step,
                    ),
                    reqs[ReqId(x.request)],
                );
                &&& v == if self.links().marks(n, LeafDependence::ByPlace) {
                    self.startup.rule.place_leaf(at, n)
                } else {
                    self.startup.rule.request_leaf(a.input, a.resolved_seed, at, n)
                }
                &&& self.took.values.contains_key(id) && v.meaning(sem_of(self.startup.pe).codecs)
                    == Some(self.took.values[id])
            }),
    {
        let w = self.lemma_shown_run();
        let (l, s, lk) = (self.handle.steps(), StepId(x.number as nat), self.links());
        let t = choose|t: StepHandle|
            (#[trigger] l.fact(t)) matches Some(f) && f.step == Some(s) && f.token_ids == Some(
                token_ids,
            ) && f.req == ReqId(x.request);
        l.lemma_line_of(t);
        l.lemma_lines();
        let v = leaf_value_rules::<O, R>(self.startup.rule);
        let y = first_lines(l.requests(), l.step_graph().steps.len());
        assert(run_leaves(w, lk, v, y)) by {
            reveal(clauses::requests_right);
            reveal(steps_right);
        }
        reveal(run_leaves);
        let id = ValueId { step: s, node: n };
        // The step belongs to a request, so this leaf is not one at which an auxiliary input is
        // taken in.
        assert(y.steps =~= l.requests().steps);
        l.lemma_steps_asked();
        assert(schema_links(l.schema()) == step_graph_links(lk)) by {
            reveal(clauses::engine_right);
        }
        assert(line(y.steps, s).req is Some);
        reveal(leaf_ground);
        lemma_no_value_leaf(w, lk, y, id);
        assert(leaf_due(w, lk, id));
        assert(leaf_held(w, lk, v, y, id));
        assert(y.steps[s.0 as int] == l.requests().steps[s.0 as int]);
        coral_runtime_execution::session::leaves_given::due_value(w, lk, v, y, id)
    }

    /// The deployment's graph has leaf `n` in stage `st`.
    // verus-lint: allow(no-new-open-spec): what an example shows of its own graph
    pub open spec fn leaf_there(self, st: StageId, n: GraphNodeId) -> bool {
        let g = optimized_graph(self.startup.d);
        g.stages.contains_key(st) && g.stages[st].contains(n) && g.nodes.contains_key(n)
    }

    /// **What the run holds at a leaf that the links mark by place**: the rule's value at the
    /// step's place.
    pub proof fn lemma_shown_place(self, x: ShownStep, token_ids: Seq<u8>, n: GraphNodeId) -> (at:
        Depth)
        requires
            self.holds() && !self.stopped && self.step_shown(x, token_ids),
            n != self.links().input_node && input_node(self.startup.d, n) && self.leaf_there(
                StageId(x.stage as nat),
                n,
            ),
            self.links().marks(n, LeafDependence::ByPlace) && forall|at: Depth|
                (#[trigger] self.startup.rule.place_leaf(at, n)).codec is Int,
        ensures
            at(self.links().input_edge) == self.place(StepId(x.number as nat)),
            ({
                let id = ValueId { step: StepId(x.number as nat), node: n };
                self.took.values.contains_key(id) && self.took.values[id] == ints_of(
                    self.startup.rule.place_leaf(at, n),
                )
            }),
    {
        let _ = self.lemma_shown_leaf(x, token_ids, n);
        steps_before_on_edges(
            optimized_graph(self.startup.d),
            self.handle.steps().step_graph(),
            StepId(x.number as nat),
        )
    }

    /// **What the run holds at a leaf that the links mark by request**: what a look at the request
    /// showed (`asked_shown`), for a rule that gives the leaf the same value at every place.
    pub proof fn lemma_shown_asked(
        self,
        x: ShownStep,
        token_ids: Seq<u8>,
        n: GraphNodeId,
        v: TensorDataV,
    )
        requires
            self.holds() && !self.stopped && self.step_shown(x, token_ids) && self.asked_shown(
                ReqId(x.request),
                n,
                v,
            ) && v.codec is Int,
            n != self.links().input_node && input_node(self.startup.d, n) && self.leaf_there(
                StageId(x.stage as nat),
                n,
            ),
            self.links().marks(n, LeafDependence::ByRequestLocal) && !self.links().marks(
                n,
                LeafDependence::ByPlace,
            ),
            forall|q: ReqInput, seed: u64, at: Depth| #[trigger]
                self.startup.rule.request_leaf(q, seed, at, n) == self.startup.rule.request_leaf(
                    q,
                    seed,
                    no_depth(),
                    n,
                ),
        ensures
            ({
                let id = ValueId { step: StepId(x.number as nat), node: n };
                self.took.values.contains_key(id) && self.took.values[id] == ints_of(v)
            }),
    {
        let _ = self.lemma_shown_leaf(x, token_ids, n);
    }
}

/// **What a request asked for stays**: what a look at it showed in the state `old` is true of every
/// later state.
pub proof fn lemma_asked_kept<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    old: ExecutionState<'a, P, L, R, F, B, K, W>,
    new: ExecutionState<'a, P, L, R, F, B, K, W>,
    q: ReqId,
    n: GraphNodeId,
    v: TensorDataV,
)
    requires
        new.grew(&old),
        parts_of(old).asked_shown(q, n, v),
    ensures
        parts_of(new).asked_shown(q, n, v),
{
    reveal(reqs_later);
}

impl<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
> ExecutionState<'a, P, L, R, F, B, K, W> {
    /// The live step that `n` names, when its chain took in exactly `token_ids`.
    // verus-lint: allow(planted-checks-run): a look that the checked examples take at their own session (tests/witness); no server asks it, and it lets nothing out
    fn shown_step(&self, n: StepName, token_ids: &[u8]) -> (r: Option<ShownStep>)
        requires
            self.holds(),
        ensures
            r matches Some(x) ==> parts_of(*self).step_shown(x, token_ids@),
    {
        proof {
            self.lemma_engine_inv();
            self.handle.lemma_steps();
        }
        let t = self.token_of(n)?;
        if !self.handle.has_input_token_ids(&t, token_ids) {
            return None;
        }
        let number = self.handle.step_number(&t)?;
        let before = self.handle.input_parent_number(&t)?;
        let request = self.handle.request_of(&t)?;
        let stage = self.handle.step_stage(&t)?;
        let form = self.handle.step_input_form();
        let (w, len) = (form.width, token_ids.len());
        if len < w || len % w != 0 {
            return None;
        }
        let mut shape: Vec<u64> = Vec::new();
        shape.extend_from_slice(form.shape.as_slice());
        let bytes = slice_to_vec(slice_subrange(token_ids, len - w, len));
        let x = ShownStep {
            number,
            before,
            request: request.0,
            stage,
            input_token: TensorData { codec: form.codec, shape, bytes },
        };
        proof {
            self.handle.lemma_schema();
            let l = self.handle.steps();
            let k = len as int / w as int;
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod(len as int, w as int);
            vstd::arithmetic::mul::lemma_mul_is_commutative(w as int, k);
            vstd::arithmetic::div_mod::lemma_div_non_zero(len as int, w as int);
            vstd::arithmetic::mul::lemma_mul_is_distributive_sub_other_way(w as int, k, 1);
            assert(input_tokens_of(l.schema(), token_ids@).last().bytes =~= bytes@);
            assert(shape@ =~= form.shape@);
            let e = self.handle.rule();
            reveal(ExecutionState::state_holds);
            reveal(clauses::engine_right);
            lemma_step_graph_links(R::links(e.words()));
            lemma_input_edge(l.schema());
            reveal(schema_links);
            assert(l.fact(t) is Some);
        }
        Some(x)
    }

    /// The live step that `n` names, whatever it took in, and the steps that it follows.
    // verus-lint: allow(planted-checks-run): it only reads a session: an example of a rule whose steps take in no row calls it to compare a live step with its own, and no server does
    fn shown_round(&self, n: StepName) -> (r: Option<ShownRound>)
        requires
            self.holds(),
        ensures
            r matches Some(x) ==> parts_of(*self).round_shown(x),
    {
        proof {
            self.lemma_engine_inv();
            self.handle.lemma_steps();
            self.handle.lemma_schema();
        }
        let t = self.token_of(n)?;
        let number = self.handle.step_number(&t)?;
        let before = self.handle.input_parent_number(&t)?;
        let ps = self.handle.step_parents(&t)?;
        let g = self.handle.schema();
        let across = g.rule.across;
        if across >= g.edges.len() {
            return None;
        }
        proof {
            let l = self.handle.steps();
            lemma_parent_known(
                l.step_graph(),
                l.schema(),
                StepId(number as nat),
                ps@,
                across as int,
            );
        }
        let back = ps.as_slice()[across];
        let request = self.handle.request_of(&t)?;
        let stage = self.handle.step_stage(&t)?;
        let x = ShownRound { number, before, back, request: request.0, stage };
        proof {
            let l = self.handle.steps();
            reveal(ExecutionState::state_holds);
            reveal(clauses::engine_right);
            lemma_step_graph_links(R::links(self.handle.rule().words()));
            lemma_input_edge(l.schema());
            reveal(schema_links);
            assert(l.fact(t) is Some);
        }
        Some(x)
    }

    /// What the rule gives leaf `leaf` for the input of the request that the live step `n` belongs
    /// to, while the request is served.
    fn shown_asked(&self, n: StepName, leaf: NodeIx) -> (r: Option<(u64, TensorData)>)
        requires
            self.holds(),
            parts_of(*self).links().marks(
                reference_node_id(leaf.0),
                LeafDependence::ByRequestLocal,
            ),
        ensures
            r matches Some(x) ==> parts_of(*self).asked_shown(
                ReqId(x.0),
                reference_node_id(leaf.0),
                x.1@,
            ),
    {
        proof {
            self.lemma_engine_inv();
            self.handle.lemma_steps();
            let w = self.lemma_a_run();
            reveal(ExecutionState::state_holds);
            reveal(ExecutionState::run_holds);
            reveal(clauses::engine_right);
            reveal(delivery_right);
            self.delivery.lemma_emit(
                &self.handle.outputs(),
                &self.handle.rule(),
                self.handle.steps().schema(),
                self.stitched(w),
            );
        }
        let t = self.token_of(n)?;
        // The load step is of no request, and a root is no step: a step of another stage has a
        // registered request.
        let stage = self.handle.step_stage(&t)?;
        if stage == self.handle.schema().load_stage {
            return None;
        }
        let q = self.handle.request_of(&t)?;
        proof {
            self.lemma_whose_right();
        }
        let (asked, seed, _) = self.requests_by_run().asked(self.handle.rule_ref(), &q)?;
        let at = Depths { across: 0, within: 0, input: 0 };
        let v = self.handle.rule_ref().request_leaf_exec(asked, seed, &at, Ghost(no_depth()), leaf);
        proof {
            let l = self.handle.steps();
            l.lemma_line_of(t);
            l.lemma_steps_asked();
            reveal(steps_asked);
            assert(line(l.requests().steps, l.fact(t)->0.step->0).req == Some(q));
            reveal(clauses::requests_admitted);
            reveal(coral_runtime_execution::session::control::admission::reqs_admitted);
        }
        Some((q.0, v))
    }
}

impl<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
> CheckedExecution<'a, P, L, R, F, B, K, W> {
    /// **What the engine keeps of the live step that `n` names**, when its chain took in exactly
    /// `token_ids`.
    pub fn shown_step(&self, n: StepName, token_ids: &[u8]) -> (r: Option<ShownStep>)
        ensures
            r matches Some(x) ==> parts_of(self.execution_state()).step_shown(x, token_ids@),
    {
        self.state_ref().shown_step(n, token_ids)
    }

    /// **What the engine keeps of the live step that `n` names**, whatever it took in: its number,
    /// its request, its stage and the two steps that it follows. For a step that takes in no token
    /// itself, such as a round of a block.
    pub fn shown_round(&self, n: StepName) -> (r: Option<ShownRound>)
        ensures
            r matches Some(x) ==> parts_of(self.execution_state()).round_shown(x),
    {
        self.state_ref().shown_round(n)
    }

    /// **What the rule gives leaf `leaf` for the input of the request that step `n` belongs to**,
    /// with the request's number, while the request is served. A later state says the same
    /// (`lemma_asked_kept`).
    pub fn shown_asked(&self, n: StepName, leaf: NodeIx) -> (r: Option<(u64, TensorData)>)
        requires
            parts_of(self.execution_state()).links().marks(
                reference_node_id(leaf.0),
                LeafDependence::ByRequestLocal,
            ),
        ensures
            r matches Some(x) ==> parts_of(self.execution_state()).asked_shown(
                ReqId(x.0),
                reference_node_id(leaf.0),
                x.1@,
            ),
    {
        self.state_ref().shown_asked(n, leaf)
    }
}

} // verus!
