//! **What the new steps of a submission take in**: the stages of each batched request's steps, the
//! tokens at their input nodes, and for a record of one request the value of every client leaf.
//! Like `checks`, every function here reads the session and changes nothing.
#[cfg(verus_keep_ghost)]
use super::super::clauses::{
    caught_up, delivery_right, engine_right, lemma_registered_admitted, requests_admitted,
    requests_right,
};
#[cfg(verus_keep_ghost)]
use super::super::preempt::whose_right;
#[cfg(verus_keep_ghost)]
use super::super::steps::submit::took_env;
use super::super::*;
use super::ahead::*;
#[cfg(verus_keep_ghost)]
use super::checks::taken_as;
#[cfg(verus_keep_ghost)]
use super::block::batch_as;
#[cfg(verus_keep_ghost)]
use super::runs::{batched_requests_placed, ruled_env, runs_from, token_ids_from};
use super::parts::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::admission::reqs_admitted;
use coral_runtime_execution::session::control::rows::{InvocationPart, BatchedRequestSteps};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::{rows::BatchedRequestNumbers, table_order};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::rows::link_ready;
use coral_runtime_execution::session::control::writes::ResolvedBatchedRequests;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::writes::{links_of, ready};
use coral_runtime_execution::session::control::{OpList, LinkInputs, CallRefusal};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::batch::Batch;
use coral_runtime_table_checks::batch::OutputSteps;
use coral_runtime_session_tables::lineage::leaf_bytes;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::{Lineage, StepsToLink};
use coral_runtime_execution::session::control::StepHandle;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::leaves_given::{
    askers_admitted, leaf_value_rules, leaf_ground, lemma_values_given, RunLeafValues,
};
use coral_runtime_execution::session::leaves_given::{
    push_leaves, StepStage, StepInputs, BatchedRequestAddedSteps,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::startup::step_facts::StepFacts;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::premises::rule_checked;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::steps_took::{steps_ground, took_next};
#[cfg(verus_keep_ghost)]
use coral_collections::ragged::Ragged;
use coral_runtime_table_checks::staged_facts::leaves::LeafValue;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::{leaves::values_env, written::block::env_grows};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{
    input_tokens_of, step_graph_links, schema_links,
    keys::{lemma_token_of_key_none, token_of_key},
    linked_in_turn, new_steps,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::step_rule::StepRule as _;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::Depth;
use coral_runtime_plugin::plugin::tensor::TensorData;
#[cfg(verus_keep_ghost)]
use coral_theorems::optimization::eval::expand_lemmas::lemmas::lemma_derive_fields;
use coral_spec::model::eval::{CodecEnv, Env};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{GraphNodeId, StageId};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::lemma_mul_strict_inequality;
use vstd::prelude::*;

verus! {

/// The stages that `ends_of` names are those that the link will give.
proof fn lemma_ends(d: Lineage, l: StepsToLink, r: BatchedRequestEnds)
    requires
        d.inv() && link_ready(d, l),
        match l.take {
            LinkInputs::Input { .. } => r.inner is Input && r.last == (if d.ends_in_output(l) {
                StepStage::First
            } else {
                StepStage::Input
            }),
            LinkInputs::Fed { .. } | LinkInputs::Delivered { .. } => r.inner is Later
                && r.last is Later,
            LinkInputs::Parent => r.inner is Later && r.last == (if !d.schema().rule.input_first
                && d.after_last_input(l) {
                StepStage::First
            } else {
                StepStage::Later
            }),
        },
    ensures
        forall|j: int|
            0 <= j < new_steps(d.schema(), l) ==> #[trigger] d.stage_after(l, j) == StageId(
                stage_num(
                    d.schema(),
                    if j + 1 == new_steps(d.schema(), l) {
                        r.last
                    } else {
                        r.inner
                    },
                ) as nat,
            ),
{
    d.lemma_fits(l);
    d.lemma_input_in(l);
    assert forall|j: int| 0 <= j < new_steps(d.schema(), l) implies #[trigger] d.stage_after(l, j)
        == StageId(
        stage_num(
            d.schema(),
            if j + 1 == new_steps(d.schema(), l) {
                r.last
            } else {
                r.inner
            },
        ) as nat,
    ) by {
        d.lemma_stage_after(l, j);
        if let LinkInputs::Input { root, lo, hi } = l.take {
            // Only the last step ends where the input does: a token has bytes.
            let w = d.width() as int;
            assert(w > 0) by {
                d.lemma_input_edge_at();
            }
            if j + 1 < new_steps(d.schema(), l) {
                lemma_mul_strict_inequality(lo + j + 1, hi as int, w);
            }
        }
    }
}

/// **The tokens of the piece `lo..hi` of a prompt whose keys are `keys`**: the keys themselves
/// where no request has an auxiliary input, or where this one has none; else the tokens that the
/// session keeps beside them. They are compared one by one, and refused if they are not the tokens
/// of these keys.
fn token_ids_of_keys<'s, O: OpList, R: StepRule<O>>(
    h: &'s EngineHandle<O, R>,
    root: &StepHandle,
    keys: &'s [u8],
    lo: usize,
    hi: usize,
) -> (r: Result<&'s [u8], CallRefusal>)
    requires
        h.inv(),
    ensures
        r matches Ok(w) ==> w@.len() == keys@.len() && forall|i: int|
            lo <= i < hi ==> #[trigger] input_tokens_of(h.steps().schema(), w@)[i] == token_of_key(
                h.steps().schema().links(),
                input_tokens_of(h.steps().schema(), keys@)[i],
            ),
        r matches Err(why) ==> !(why is Faulted),
{
    let g = h.schema();
    if g.values.is_empty() {
        proof {
            assert forall|i: int| lo <= i < hi implies #[trigger] input_tokens_of(*g, keys@)[i]
                == token_of_key(g.links(), input_tokens_of(*g, keys@)[i]) by {
                lemma_token_of_key_none(g.links(), input_tokens_of(*g, keys@)[i]);
            }
        }
        return Ok(keys);
    }
    let token_ids: &'s [u8] = match h.request_of(root) {
        // The prompt's tokens were put under the client's number when the request was let in, and
        // stand there for all its runs. Under a later run's own number there is nothing: the keys
        // would then be taken for the tokens, and a position of a picture would be refused.
        Some(q) => match h.aux_input_prompt_token_ids(h.client_of(&q)) {
            Some(w) => w.as_slice(),
            None => keys,
        },
        None => keys,
    };
    proof {
        h.lemma_schema();
    }
    if g.says(keys, token_ids, lo, hi) {
        Ok(token_ids)
    } else {
        Err(CallRefusal::BadBinding)
    }
}

/// **The input tokens that the steps of the part `p` take in**, one for each step, where they lie:
/// in the request's own input, in what was delivered to its client, or in the tokens that the link
/// brings. Empty: they take in none. The answer borrows the engine's part of the session and the
/// part, and nothing else, so the path may be written to while it is held.
pub(super) fn step_inputs_of_link<'s, O: OpList, R: StepRule<O>>(
    h: &'s EngineHandle<O, R>,
    p: &'s InvocationPart<'_>,
) -> (r: Result<StepInputs<'s>, CallRefusal>)
    requires
        h.inv() && h.steps().inv() && h.steps().schema().input_form.codec is Int,
        link_ready(h.steps(), p.link),
    ensures
        r matches Ok(v) ==> v.tokens_in_bounds() && taken_as(h.steps(), p.link, v@),
        r matches Err(why) ==> !(why is Faulted),
{
    proof {
        Lineage::lemma_shape(h.steps().schema(), p.link);
        h.steps().lemma_fits(p.link);
        h.steps().lemma_input_in(p.link);
        reveal(taken_as);
    }
    let form = h.step_input_form();
    let none = h.schema().filler_bytes();
    let (bytes, from, count) = match &p.link.take {
        LinkInputs::Input { root, lo, hi } => match h.input_token_ids(root) {
            Some(b) => (
                token_ids_of_keys(h, root, b, *lo as usize, *hi as usize)?,
                *lo as usize,
                (*hi - *lo) as usize,
            ),
            None => return Err(CallRefusal::NotLive),
        },
        LinkInputs::Delivered { root, lo, hi } => match h.delivered_tokens(root) {
            Some(b) => (b, *lo as usize, (*hi - *lo) as usize),
            None => return Err(CallRefusal::NotLive),
        },
        LinkInputs::Fed { token_count: tokens, token_id } => (
            leaf_bytes(none, token_id),
            0,
            *tokens as usize,
        ),
        LinkInputs::Parent => (none, 0, 0),
    };
    let step_inputs = StepInputs { form, bytes, from, count };
    let there = match from.checked_add(count) {
        Some(n) => match n.checked_mul(form.width) {
            Some(b) => b <= bytes.len(),
            None => false,
        },
        None => false,
    };
    if !there {
        return Err(CallRefusal::OutOfRange);
    }
    proof {
        if let LinkInputs::Input { root, lo, hi } = p.link.take {
            let (g, keys) = (h.steps().schema(), h.steps().fact(*root)->0.input);
            assert forall|j: int| 0 <= j < step_inputs@.len() implies #[trigger] step_inputs@[j]
                == token_of_key(g.links(), row_at(g.input_form, keys, lo + j)) by {
                let (i, w, n) = (lo + j, g.input_form.width as int, keys.len() as int);
                assert(i < n / w) by {
                    vstd::arithmetic::div_mod::lemma_div_by_multiple(hi as int, w);
                    vstd::arithmetic::div_mod::lemma_div_is_ordered(hi * w, n, w);
                }
                assert(input_tokens_of(g, step_inputs.bytes@)[i] == token_of_key(
                    g.links(),
                    input_tokens_of(g, keys)[i],
                ));
            }
        }
    }
    Ok(step_inputs)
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
    /// **What `env` has, the run takes in once the links `ls` are made**, whatever numbers their
    /// tokens get. The record is made before the links are, so this speaks of every session that
    /// they may leave.
    pub(in crate::execution_state) open(in crate::execution_state) spec fn env_ahead(
        &self,
        w: Served,
        ls: Seq<StepsToLink>,
        env: Env,
    ) -> bool {
        forall|b: Lineage, o: Ragged<StepHandle>| #[trigger]
            linked_in_turn(self.handle.steps(), ls, b, o) && b.inv() ==> env_grows(
                env,
                took_env(
                    took_next(
                        b,
                        w,
                        self.links(),
                        leaf_value_rules::<L::Ops, R>(self.handle.rule()),
                        b.step_graph().steps.len(),
                    ),
                ),
            )
    }

    /// **What the rule gives the batched requests that are numbered `xs` and end as `ends` says**,
    /// by step and leaf (`runs::ruled_env`). No token is in it, and a wait changes nothing that it
    /// is made of.
    pub(super) open(super) spec fn ruled(
        &self,
        xs: Seq<BatchedRequestNumbers>,
        ends: Seq<BatchedRequestEnds>,
    ) -> Env {
        ruled_env::<L::Ops, R>(
            self.handle.rule(),
            self.handle.steps(),
            xs,
            ends,
            self.path.startup().spec_step_facts().spec_rule_leaves(),
            self.path.startup().served().pe().codecs,
        )
    }

    /// What fed tokens mean in the leaves of this session.
    pub(in crate::execution_state) open(in crate::execution_state) spec fn fed_at(
        &self,
    ) -> FedInputMeaning {
        let g = self.handle.steps().schema();
        (
            self.path.startup().served().pe().codecs,
            g.input_form,
            self.links().input_node,
            g.filler(),
        )
    }

    /// What the functions here read of the invariant: the engine's own, and its rule, which the
    /// graph and the links are of.
    proof fn lemma_value_ground(&self)
        requires
            self.holds(),
        ensures
            self.handle.inv() && self.handle.steps().inv(),
            self.links() == R::links(self.handle.rule().words()),
            schema_links(self.handle.steps().schema()) == step_graph_links(self.links())
                && self.handle.steps().schema().input_form.codec is Int,
    {
        self.lemma_engine_right();
        reveal(engine_right);
        self.handle.lemma_steps();
    }

    /// What the values of the record `c` rest on, of this session.
    #[verifier::opaque]
    closed spec fn values_from(&self, c: InvocationBeforeLinks<'_, R>) -> bool {
        &&& c.known::<L::Ops>() && c.a == self.handle.steps() && c.rule == self.handle.rule()
            && c.w.d == self.path.startup().served().d()
        &&& self.spec_requests_by_run().right::<L::Ops, R>(self.handle.rule()) && reqs_admitted(
            self.spec_requests_by_run().admitted(),
            self.handle.steps().requests(),
        )
    }

    /// **What the values of a record rest on**, off the invariant and what verified startup found.
    proof fn lemma_coming(&self, w: Served, parts: Seq<InvocationPart>, x: ResolvedBatchedRequests)
        requires
            self.holds() && self.fault is None && self.is_run(w),
            ready(self.handle, parts, x),
            rule_checked::<L::Ops, R>(
                self.path.startup().served().d(),
                self.path.startup().served().pe(),
                self.path.startup().step_rule(),
            ),
        ensures
            self.values_from(
                InvocationBeforeLinks {
                    a: self.handle.steps(),
                    w,
                    rule: self.handle.rule(),
                    requests: parts,
                    xs: x.requests@,
                },
            ),
    {
        let (a, rule, d) = (
            self.handle.steps(),
            self.handle.rule(),
            self.path.startup().served().d(),
        );
        self.lemma_value_ground();
        assert(parts_linkable_in_order(a, parts, x.requests@)) by {
            reveal(parts_linkable_in_order);
        }
        assert(self.run_holds(w));
        assert(self.delivery.emitter().inv(&rule)) by {
            reveal(ExecutionState::run_holds);
            reveal(delivery_right);
            self.delivery.lemma_emit(&self.handle.outputs(), &rule, a.schema(), self.stitched(w));
        }
        assert(requests_admitted(self.delivery.emitter(), self.handle, self.later()) && leaf_ground(
            d,
            self.links(),
        ) && d.reference_graph.padding.pad is None && self.ran() == a.step_graph().steps.len()
            && rule == self.path.startup().step_rule()) by {
            self.lemma_requests_admitted();
            self.lemma_engine_and_leaf_ground();
            self.lemma_verified();
            self.lemma_caught_up();
            reveal(engine_right);
            reveal(caught_up);
        }
        assert(reqs_admitted(self.spec_requests_by_run().admitted(), a.requests())) by {
            reveal(requests_admitted);
        }
        assert(whose_right(self.handle.outputs().client_by_later_run(), self.later())) by {
            self.lemma_whose_right();
        }
        assert(w.d == d && w.r.step_graph.steps.len() == a.step_graph().steps.len()) by {
            reveal(ExecutionState::is_run);
        }
        assert(requests_right(a, w, rule)) by {
            reveal(ExecutionState::run_holds);
        }
        assert(askers_admitted::<L::Ops, R>(rule, a.requests())) by {
            lemma_registered_admitted::<L::Ops, R, W>(
                self.delivery.emitter(),
                self.handle,
                self.later(),
                rule,
            );
        }
        reveal(run_kept);
        reveal(requests_right);
        reveal(leaf_ground);
        reveal(steps_ground);
        reveal(rule_checked);
        lemma_derive_fields(d.reference_graph, d.cert);
        reveal(ExecutionState::values_from);
    }

    /// **What the runs of a record's batched requests rest on**, of this session
    /// (`runs::runs_from`), and where they stand in the batch `batch`.
    pub(super) proof fn lemma_runs_from(
        &self,
        w: Served,
        parts: Seq<InvocationPart>,
        x: ResolvedBatchedRequests,
        ends: Seq<BatchedRequestEnds>,
        batch: Batch,
    ) -> (c: InvocationBeforeLinks<'_, R>)
        requires
            self.holds() && self.fault is None && self.is_run(w) && ready(self.handle, parts, x)
                && table_order(parts),
            rule_checked::<L::Ops, R>(
                self.path.startup().served().d(),
                self.path.startup().served().pe(),
                self.path.startup().step_rule(),
            ),
            self.path.startup().spec_step_facts().right(
                self.path.startup().served().d(),
                self.path.startup().served().pe().codecs,
                self.links(),
                self.path.startup().spec_opened_plans(),
            ),
            ends.len() == parts.len() && forall|i: int|
                0 <= i < parts.len() ==> stages_match_link(
                    self.handle.steps(),
                    (#[trigger] parts[i]).link,
                    self.links(),
                    ends[i],
                ),
            batch_as(self.handle.steps(), parts, x.requests@, ends, batch),
        ensures
            c == (InvocationBeforeLinks {
                a: self.handle.steps(),
                w,
                rule: self.handle.rule(),
                requests: parts,
                xs: x.requests@,
            }),
            runs_from(
                self.handle,
                self.spec_requests_by_run(),
                self.path.startup().spec_step_facts().spec_rule_leaves(),
                c,
            ) && batched_requests_placed::<L::Ops, R>(c, ends, batch),
            c.fed_at(R::links(c.rule.words())) == self.fed_at() && c.w.sem.codecs
                == self.path.startup().served().pe().codecs,
    {
        let c = InvocationBeforeLinks {
            a: self.handle.steps(),
            w,
            rule: self.handle.rule(),
            requests: parts,
            xs: x.requests@,
        };
        self.lemma_coming(w, parts, x);
        self.lemma_value_ground();
        reveal(ExecutionState::values_from);
        assert(c.fed_at(self.links()) == self.fed_at() && w.d == self.path.startup().served().d()
            && w.sem.codecs == self.path.startup().served().pe().codecs) by {
            reveal(ExecutionState::is_run);
        }
        assert(runs_from(
            self.handle,
            self.spec_requests_by_run(),
            self.path.startup().spec_step_facts().spec_rule_leaves(),
            c,
        )) by {
            reveal(StepFacts::right);
            reveal(token_ids_from);
            reveal(runs_from);
        }
        assert(batched_requests_placed::<L::Ops, R>(c, ends, batch)) by {
            reveal(parts_linkable_in_order);
            reveal(batched_requests_placed);
        }
        c
    }

    /// The map that the runs of a record say is what the run takes in: they say it of every session
    /// that the links may leave.
    pub(super) proof fn lemma_env_ahead(&self, c: InvocationBeforeLinks<'_, R>, env: Env)
        requires
            self.holds() && c.a == self.handle.steps() && c.rule == self.handle.rule(),
            forall|b: Lineage, o: Ragged<StepHandle>| #[trigger]
                c.leaves(b, o) ==> env == c.env_of::<L::Ops>(b),
        ensures
            self.env_ahead(c.w, links_of(c.requests), env),
    {
        self.lemma_value_ground();
        assert forall|b: Lineage, o: Ragged<StepHandle>| #[trigger]
            linked_in_turn(self.handle.steps(), links_of(c.requests), b, o)
                && b.inv() implies env_grows(
            env,
            took_env(
                took_next(
                    b,
                    c.w,
                    self.links(),
                    leaf_value_rules::<L::Ops, R>(self.handle.rule()),
                    b.step_graph().steps.len(),
                ),
            ),
        ) by {
            assert(c.leaves(b, o));
            reveal(env_grows);
        }
    }

    /// The values of batched request `i`, added to the list so far. `g`: the record, the batched
    /// request's place in it, and what the list was made for.
    fn push_values_of_request(
        &self,
        p: &InvocationPart<'_>,
        s: &BatchedRequestSteps,
        e: &BatchedRequestEnds,
        out: &mut Vec<LeafValue>,
        Ghost(g): Ghost<(InvocationBeforeLinks<'_, R>, int, Env)>,
    ) -> (r: Result<Ghost<Env>, CallRefusal>)
        requires
            self.holds(),
            self.values_from(g.0),
            0 <= g.1 < g.0.requests.len() && *p == g.0.requests[g.1] && *s == g.0.xs[g.1].steps,
            stages_match_link(self.handle.steps(), p.link, self.links(), *e),
            listed::<L::Ops, R>(g.0, g.2, old(out)@, g.1),
        ensures
            r matches Ok(v) ==> listed::<L::Ops, R>(g.0, v@, final(out)@, g.1 + 1),
            r matches Err(why) ==> !(why is Faulted),
    {
        let ghost (c, i, before) = (g.0, g.1, out@);
        let rule = self.handle.rule_ref();
        let leaves = self.path.startup_ref().step_facts().rule_leaves();
        proof {
            reveal(ExecutionState::values_from);
            self.lemma_value_ground();
            assert(leaves.wf(self.links()) && leaves.graph() == c.w.d.reference_graph) by {
                reveal(StepFacts::right);
            }
            assert(link_ready(self.handle.steps(), p.link)) by {
                reveal(parts_linkable_in_order);
            }
        }
        let asked = match self.requests_by_run().asked::<L::Ops, R>(rule, &s.req) {
            Some((q, seed, _)) => (q, seed),
            None => return Err(CallRefusal::NotLive),
        };
        let step_inputs = self.step_inputs_of(p)?;
        let row = BatchedRequestAddedSteps {
            first: s.first,
            count: s.count as usize,
            chain_steps_before: s.previous_step_count as u64,
            inner: e.inner,
            last: e.last,
            step_inputs,
        };
        let ghost request = (asked.0.den(), asked.1);
        let ghost mut want: (RunLeafValues, spec_fn(int) -> Depth) = arbitrary();
        proof {
            lemma_batched_request_matches::<L::Ops, R>(c, i, *e, row);
            lemma_emitter_asked::<L::Ops, R>(c, i, self.spec_requests_by_run().admitted());
            want = lemma_listed_want::<L::Ops, R>(c, g.2, before, i, row, request, *leaves);
        }
        if !push_leaves::<L::Ops, R>(out, rule, leaves, asked, &row, Ghost(want.0), Ghost(want.1)) {
            return Err(CallRefusal::BadBinding);
        }
        proof {
            lemma_listed_next::<L::Ops, R>(c, (before, g.2, out@), i, row, request, *leaves, want);
        }
        Ok(Ghost(want.0.env))
    }

    /// The stages of the steps that a batched request adds, and which of them give an output.
    pub(in crate::execution_state) fn ends_of(&self, p: &InvocationPart<'_>) -> (r:
        BatchedRequestEnds)
        requires
            self.holds(),
            link_ready(self.handle.steps(), p.link),
        ensures
            stages_match_link(self.handle.steps(), p.link, self.links(), r),
    {
        proof {
            self.lemma_value_ground();
            self.handle.steps().lemma_fits(p.link);
            Lineage::lemma_shape(self.handle.steps().schema(), p.link);
            reveal(stages_match_link);
        }
        let g = self.handle.schema();
        let d = self.handle.steps_ref();
        let ghost l = p.link;
        let (one, many) = d.outputs(&p.link);
        // Nobody reads the output at the end of a later run's prompt, so it is not marked as a
        // first output.
        let first = d.check_ends_at_first_output(&p.link) && many > 0;
        let gives = OutputSteps { first: one, count: many };
        let r = match &p.link.take {
            // Not by its outputs: a later run's first output step gives none.
            LinkInputs::Input { .. } => BatchedRequestEnds {
                inner: StepStage::Input,
                last: if d.check_ends_in_output(&p.link) {
                    StepStage::First
                } else {
                    StepStage::Input
                },
                gives,
                first,
            },
            LinkInputs::Fed { .. } | LinkInputs::Delivered { .. } => BatchedRequestEnds {
                inner: StepStage::Later,
                last: StepStage::Later,
                gives,
                first,
            },
            LinkInputs::Parent => {
                // Without `input_first` a step that keeps the last input step as its parent there
                // is at the first output stage.
                let input = p.link.parents[g.input].1[0];
                let after_input = !g.rule.input_first && match d.step_stage(input) {
                    Some(s) => s == g.rule.input_stage,
                    None => false,
                };
                proof {
                    d.lemma_live_parent(l, g.input as int);
                    if d.fact_of(l.parent(g.input as int)).step is Some {
                        d.lemma_after_input(l, g.input as int);
                    }
                    d.lemma_stage_after(l, 0);
                    assert(after_input == (!g.rule.input_first && d.after_last_input(l)));
                }
                // Two batched requests may go on from the same last input step; `notes_of` marks
                // only one output of a request as its first.
                BatchedRequestEnds {
                    inner: StepStage::Later,
                    last: if after_input {
                        StepStage::First
                    } else {
                        StepStage::Later
                    },
                    gives,
                    first,
                }
            },
        };
        proof {
            lemma_ends(*d, l, r);
        }
        r
    }

    /// The input tokens that the steps of batched request `p` take in, one for each step, where
    /// they lie. Empty: they take in none.
    pub(in crate::execution_state) fn step_inputs_of<'s>(&'s self, p: &'s InvocationPart<'_>) -> (r:
        Result<StepInputs<'s>, CallRefusal>)
        requires
            self.holds(),
            link_ready(self.handle.steps(), p.link),
        ensures
            r matches Ok(v) ==> v.tokens_in_bounds() && taken_as(self.handle.steps(), p.link, v@),
            r matches Err(why) ==> !(why is Faulted),
    {
        proof {
            self.lemma_value_ground();
        }
        step_inputs_of_link(&self.handle, p)
    }

    /// The values of every client leaf at the steps of a record of one request, whose block is
    /// written from a list. A record with a batch has runs instead (`runs::token_numbers`).
    pub(in crate::execution_state) fn values_of(
        &self,
        parts: &[InvocationPart<'_>],
        x: &ResolvedBatchedRequests,
        ends: &[BatchedRequestEnds],
        Ghost(w): Ghost<Served>,
    ) -> (r: Result<Vec<LeafValue>, CallRefusal>)
        requires
            self.holds() && self.fault is None,
            self.is_run(w),
            ready(self.handle, parts@, *x),
            ends@.len() == parts@.len(),
            forall|i: int|
                0 <= i < parts@.len() ==> stages_match_link(
                    self.handle.steps(),
                    (#[trigger] parts@[i]).link,
                    self.links(),
                    ends@[i],
                ),
        ensures
            r matches Ok(v) ==> {
                &&& self.env_ahead(w, links_of(parts@), values_env(v@))
                &&& fed_tokens_in_env_below(
                    self.fed_at(),
                    parts@,
                    x.requests@,
                    values_env(v@),
                    parts@.len() as int,
                )
            },
            r matches Err(why) ==> !(why is Faulted),
    {
        self.path.startup_ref().facts();
        // The list gets its full size at once, also for a piece of a prompt: some 1,500 entries for
        // 500 tokens would be copied again and again while it grows.
        let a_step = self.path.startup_ref().step_facts().rule_leaves().max_values_per_step();
        let (mut steps, mut k): (usize, usize) = (0, 0);
        while k < x.requests.len()
            decreases x.requests@.len() - k,
        {
            steps = steps.saturating_add(x.requests[k].steps.count as usize);
            k += 1;
        }
        let mut out: Vec<LeafValue> = Vec::with_capacity(steps.checked_mul(a_step).unwrap_or(0));
        let mut i: usize = 0;
        let ghost c = InvocationBeforeLinks {
            a: self.handle.steps(),
            w,
            rule: self.handle.rule(),
            requests: parts@,
            xs: x.requests@,
        };
        let ghost mut env: Env = arbitrary();
        proof {
            self.lemma_coming(w, parts@, *x);
            assert(c.known::<L::Ops>()) by {
                reveal(ExecutionState::values_from);
            }
            env = lemma_listed_none::<L::Ops, R>(c);
            assert(out@ =~= Seq::empty());
        }
        while i < parts.len() && i < x.requests.len() && i < ends.len()
            invariant
                self.holds() && self.values_from(c) && c.requests == parts@ && c.xs == x.requests@,
                ends@.len() == parts@.len() && x.requests@.len() == parts@.len(),
                forall|j: int|
                    0 <= j < parts@.len() ==> stages_match_link(
                        self.handle.steps(),
                        (#[trigger] parts@[j]).link,
                        self.links(),
                        ends@[j],
                    ),
                i <= parts@.len(),
                listed::<L::Ops, R>(c, env, out@, i as int),
            decreases parts@.len() - i,
        {
            let now = self.push_values_of_request(
                &parts[i],
                &x.requests[i].steps,
                &ends[i],
                &mut out,
                Ghost((c, i as int, env)),
            )?;
            proof {
                env = now@;
            }
            i += 1;
        }
        proof {
            self.lemma_value_ground();
            lemma_listed_all::<L::Ops, R>(c, env, out@);
            assert(self.fed_at() == c.fed_at(self.links())) by {
                reveal(ExecutionState::is_run);
            }
            assert forall|b: Lineage, o: Ragged<StepHandle>| #[trigger]
                linked_in_turn(self.handle.steps(), links_of(parts@), b, o)
                    && b.inv() implies env_grows(
                values_env(out@),
                took_env(
                    took_next(
                        b,
                        w,
                        self.links(),
                        leaf_value_rules::<L::Ops, R>(self.handle.rule()),
                        b.step_graph().steps.len(),
                    ),
                ),
            ) by {
                assert(c.leaves(b, o));
                lemma_values_given(out@, c.env_of::<L::Ops>(b));
                reveal(env_grows);
            }
        }
        Ok(out)
    }
}

} // verus!
