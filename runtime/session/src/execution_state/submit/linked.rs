//! **A record whose batched requests were just linked**, as its notes read it
//! ([`LinkedBatchedRequests`]): the last step of each after the links, whether that step may be its
//! request's first output step, the steps that give outputs, and their places in the record. The
//! outputs are noted one batched request after another (`noted`).
#[cfg(verus_keep_ghost)]
use super::super::clauses::*;
#[cfg(verus_keep_ghost)]
use super::super::names::*;
use super::super::preempt::GhostResumptions;
#[cfg(verus_keep_ghost)]
use super::super::steps::submit::{
    parents_moved_to_client, kind_matches_links, last_step_matches_link, later_note, note_right,
    client_note, output_of,
};
#[cfg(verus_keep_ghost)]
use super::block::batch_as;
use super::super::*;
#[cfg(verus_keep_ghost)]
use super::notes::{
    no_first_output_missing, client, emit_reqs, outputs_given_below, has_note, more_of, notes_as,
    notes_new,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::staged::gives_as;
use coral_runtime_table_checks::batch::OutputSteps;
#[cfg(verus_keep_ghost)]
use super::parts::stages_match_link;
use super::parts::BatchedRequestEnds;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::deliver::StepNote;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::deliver::places::{
    lemma_no_notes, lemma_note_more, note_reqs,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::last_input_tokens_once;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::rows::{
    lemma_next_first, lemma_numbers_at, lemma_steps_chain, link_ready, next_are, steps_are,
    BatchedRequestSteps,
};
use coral_runtime_execution::session::control::rows::{InvocationPart, BatchedRequestNumbers};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::writes::ResolvedBatchedRequests;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::writes::{in_turn, links_of as record_links, ready};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::{
    lemma_one_rows, table_order, StepsToLink, StepSchema, LinkInputs,
};
use coral_runtime_execution::session::control::Lineage;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::readouts::emit::output_place;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::request_table::{self, is_first_out};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::batch::Batch;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_picks::{output_count_before, gives, output_step};
use coral_runtime_execution::session::control::StepHandle;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::{EngineHandle, OpList, StepRule};
use coral_collections::ragged::Ragged;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::linked_steps::step_input_taken;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{
    fed_bytes, feeds_input_tokens, last_step_as_foretold, input_edge, linked_each, linked_through,
    first_out_ok, schema_links, last_ok, lemma_step_graph_links, lemma_first_before,
    lemma_first_ends, lemma_first_of_batched_request, lemma_linked_in_turn, line, linked_in_turn,
    links_of, step_owners_ok, may_link, new_steps, parents_known, record_below,
    batched_request_made, links_compatible, shape_ok, handle_names_marked_step,
    all_handles_name_steps,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::tensor::TensorData;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{edge_chain, ReqId};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::request_map::{lemma_chain_first, lemma_chain_step};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::request_map::resumption::later_of;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{parent, EdgeId, StepGraph};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::StepId;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::StageId;
#[cfg(verus_keep_ghost)]
use vstd::multiset::Multiset;
use vstd::prelude::*;

verus! {

/// The number of the last step of a batched request.
pub(in crate::execution_state) open spec fn last_of(x: BatchedRequestNumbers) -> int {
    x.steps.first + x.steps.count - 1
}

/// **Which outputs the record `kind` names**, before the batched requests are linked: a batch names
/// those of its batched requests, and a record of one request names that of its one batched
/// request, if it has one.
#[verifier::opaque]
pub(in crate::execution_state) open spec fn kind_emits(
    d: Lineage,
    parts: Seq<InvocationPart>,
    xs: Seq<BatchedRequestNumbers>,
    ends: Seq<BatchedRequestEnds>,
    kind: SubmittedAs,
) -> bool {
    match kind {
        SubmittedAs::Tokens(b) => batch_as(d, parts, xs, ends, b),
        SubmittedAs::OneRequest { last_step, .. } => parts.len() == 1 && last_step_matches_link(
            d,
            parts[0].link,
            last_step,
        ) && gives_as(d, parts[0].link, ends[0].gives) && (ends[0].gives.count > 0) == (
        last_step.last is Some),
        _ => false,
    }
}

/// **The batch of the last of `kinds`, if it has one, has the outputs of the batched requests that
/// were linked**: `ends[i]` says those of `parts[i]`.
#[verifier::opaque]
pub(in crate::execution_state) open spec fn batch_sent(
    kinds: Seq<SubmittedAs>,
    parts: Seq<InvocationPart>,
    ends: Seq<BatchedRequestEnds>,
) -> bool {
    kinds.len() > 0 && (kinds.last() matches SubmittedAs::Tokens(b) ==> forall|i: int|
        0 <= i < parts.len() ==> (#[trigger] parts[i]).batch_index < b.requests@.len()
            && b.requests@[parts[i].batch_index as int].gives == ends[i].gives)
}

/// **What the batched requests of later runs give.** Such a run is its client's newest one, and
/// none of its outputs is marked as the first. What it gives comes after the tokens delivered to
/// the client: its first token at the step that took in the last of them, and only that step comes
/// from a link of delivered tokens.
#[verifier::opaque]
pub(in crate::execution_state) open spec fn later_batched_requests(
    r: GhostResumptions,
    parts: Seq<InvocationPart>,
    xs: Seq<BatchedRequestNumbers>,
    ends: Seq<BatchedRequestEnds>,
) -> bool {
    forall|i: int|
        0 <= i < xs.len() && r.whose.contains_key((#[trigger] xs[i]).steps.req.0) ==> {
            let (c, g, at) = (
                r.whose[xs[i].steps.req.0],
                ends[i].gives,
                xs[i].steps.previous_step_count + ends[i].gives.first,
            );
            let delivered = later_of(r.later, ReqId(c)).last().before.len();
            &&& !ends[i].first && r.now.contains_key(c) && r.now[c].run == xs[i].steps.req.0
            &&& g.count > 0 ==> delivered <= at && (at == delivered) == (
            parts[i].link.take is Delivered) && (parts[i].link.take is Delivered ==> g.count == 1)
                && feeds_input_tokens(parts[i].link)
        }
}

/// No request of a batched request with an output has a first output step before the record, except
/// for those in `begun`, and for later runs, whose first output step gives nothing.
#[verifier::opaque]
pub(in crate::execution_state) open spec fn first_outputs_all_noted(
    d: Lineage,
    at: (LinksV, GhostResumptions),
    xs: Seq<BatchedRequestNumbers>,
    ends: Seq<BatchedRequestEnds>,
    begun: Map<u64, usize>,
) -> bool {
    forall|i: int|
        0 <= i < xs.len() && ends[i].gives.count > 0 && !begun.contains_key(
            (#[trigger] xs[i]).steps.req.0,
        ) && !at.1.whose.contains_key(xs[i].steps.req.0) ==> !request_table::has_first(
            d.requests(),
            d.step_graph(),
            at.0,
            xs[i].steps.req,
        )
}

/// The link `l` marks its output steps: output `j` of `g` is the step of the token that is
/// `g.count - j` from the end of the batched request's tokens.
pub(in crate::execution_state) open spec fn out_marked(
    d: Lineage,
    l: StepsToLink,
    g: OutputSteps,
    j: int,
) -> bool {
    d.marked(l, l.marks@.len() + 1 - g.count + j) == g.first + j
}

/// **Each output's step has a token**: the last step tokens of a batched request are those of its
/// outputs' steps. With one output that is always its last token. One that is fed several token IDs
/// marks each of their steps.
#[verifier::opaque]
pub(in crate::execution_state) open spec fn outputs_marked(
    d: Lineage,
    l: StepsToLink,
    g: OutputSteps,
) -> bool {
    g.count <= l.marks@.len() + 1 && forall|j: int|
        0 <= j < g.count ==> #[trigger] out_marked(d, l, g, j)
}

/// A batched request with one output at most needs no mark.
pub(in crate::execution_state) proof fn lemma_one_marked(d: Lineage, l: StepsToLink, g: OutputSteps)
    requires
        shape_ok(d.schema(), l),
        gives_as(d, l, g),
        g.count <= 1,
    ensures
        outputs_marked(d, l, g),
{
    reveal(outputs_marked);
    Lineage::lemma_shape(d.schema(), l);
    assert forall|j: int| 0 <= j < g.count implies #[trigger] out_marked(d, l, g, j) by {
        assert(d.marked(l, l.marks@.len() as int) == new_steps(d.schema(), l) - 1);
    }
}

/// A batched request that is fed several token IDs and marks each of its steps has a token for each
/// of its outputs, which are those steps.
pub(in crate::execution_state) proof fn lemma_each_marked(
    d: Lineage,
    l: StepsToLink,
    g: OutputSteps,
)
    requires
        gives_as(d, l, g),
        l.take is Fed && new_steps(d.schema(), l) > 1,
        super::checks::fed_marked(l),
    ensures
        outputs_marked(d, l, g),
{
    reveal(outputs_marked);
    let n = new_steps(d.schema(), l) as int;
    assert(l.marks@.len() == n - 1);
    assert forall|j: int| 0 <= j < g.count implies #[trigger] out_marked(d, l, g, j) by {
        if j < n - 1 {
            assert(l.marks@[j] == j);
        }
    }
}

/// A record whose batched requests were just linked: the lineage before, `a`, and after, `b`.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "only proofs read it"))]
pub(in crate::execution_state) ghost struct LinkedBatchedRequests<'t> {
    pub(in crate::execution_state) lineage_before: Lineage,
    pub(in crate::execution_state) lineage_after: Lineage,
    pub(in crate::execution_state) rule_links: LinksV,
    pub(in crate::execution_state) runs: GhostResumptions,
    pub(in crate::execution_state) parts: Seq<InvocationPart<'t>>,
    pub(in crate::execution_state) numbers: Seq<BatchedRequestNumbers>,
    pub(in crate::execution_state) ends: Seq<BatchedRequestEnds>,
    pub(in crate::execution_state) added_steps: Ragged<StepHandle>,
    pub(in crate::execution_state) kind: SubmittedAs,
    pub(in crate::execution_state) first_output_steps: Map<u64, usize>,
}

impl LinkedBatchedRequests<'_> {
    /// How many steps ran or were linked before the record.
    pub(super) open spec fn n0(self) -> nat {
        self.lineage_before.step_graph().steps.len()
    }

    /// What `notes_of` is given.
    #[verifier::opaque]
    pub(in crate::execution_state) open spec fn linked(self) -> bool {
        let n = self.parts.len();
        &&& n > 0 && self.numbers.len() == n && self.ends.len() == n && self.added_steps@.len() == n
        &&& self.lineage_before.inv() && self.lineage_after.inv() && links_of(
            self.lineage_before.schema(),
            self.rule_links,
        )
        &&& linked_in_turn(
            self.lineage_before,
            record_links(self.parts),
            self.lineage_after,
            self.added_steps,
        )
        &&& last_input_tokens_once(self.lineage_before, self.parts) && in_turn(
            self.numbers,
            self.lineage_before.step_graph().steps.len() as int,
        ) && table_order(self.parts)
        &&& forall|i: int|
            0 <= i < n ==> {
                &&& link_ready(self.lineage_before, (#[trigger] self.parts[i]).link)
                    && stages_match_link(
                    self.lineage_before,
                    self.parts[i].link,
                    self.rule_links,
                    self.ends[i],
                )
                &&& next_are(
                    self.lineage_before,
                    self.parts[i].link,
                    self.numbers[i].steps.first as int,
                    self.numbers[i].steps,
                ) && self.numbers[i].steps.first + self.numbers[i].steps.count <= usize::MAX
            }
        &&& forall|i: int|
            0 <= i < n ==> (#[trigger] self.added_steps@[i]).len() >= 1 && steps_are(
                self.lineage_after,
                self.added_steps@[i].last(),
                self.numbers[i].steps,
            )
        &&& forall|i: int|
            0 <= i < n ==> outputs_marked(
                self.lineage_before,
                (#[trigger] self.parts[i]).link,
                self.ends[i].gives,
            )
        &&& kind_emits(self.lineage_before, self.parts, self.numbers, self.ends, self.kind)
            && first_outputs_all_noted(
            self.lineage_before,
            (self.rule_links, self.runs),
            self.numbers,
            self.ends,
            self.first_output_steps,
        )
        &&& later_batched_requests(self.runs, self.parts, self.numbers, self.ends)
    }

    /// **Batched request `i` after the links**: its last step, that step's request and input token,
    /// and whether it may be the request's first output step.
    pub(super) open spec fn batched_request_at_end(self, i: int) -> bool {
        let (x, l) = (self.numbers[i], self.parts[i].link);
        &&& self.n0() <= x.steps.first && x.steps.count >= 1 && x.steps.count == new_steps(
            self.lineage_before.schema(),
            l,
        ) && last_of(x) < usize::MAX
        &&& self.added_steps@[i].len() > 0
        &&& self.lineage_after.fact(self.added_steps@[i].last()) matches Some(f) && f.req
            == x.steps.req && f.step == Some(StepId(last_of(x) as nat)) && x.steps.req
            == self.lineage_before.taker(l)
        &&& last_step_as_foretold(
            self.lineage_before,
            self.lineage_after,
            l,
            StepId(last_of(x) as nat),
            self.rule_links,
        ) && self.ends[i].first == (self.lineage_before.may_end_at_first_output(l)
            && self.ends[i].gives.count > 0)
    }

    /// The step of output `j` of batched request `i`.
    pub(super) open spec fn out_of(self, i: int, j: int) -> int {
        self.numbers[i].steps.first + self.ends[i].gives.first + j
    }

    /// **Output `j` of batched request `i` after the links**: the token of its step, and that
    /// step's request and the input token that it took in.
    pub(super) open spec fn output_at(self, i: int, j: int) -> bool {
        let (x, l, g, o) = (
            self.numbers[i],
            self.parts[i].link,
            self.ends[i].gives,
            self.added_steps@[i],
        );
        let (s, t) = (StepId(self.out_of(i, j) as nat), self.lineage_after.requests());
        &&& g.count <= o.len() && g.first + j < x.steps.count && self.n0() <= s.0 < usize::MAX
        &&& self.lineage_after.fact(o[o.len() - g.count + j]) matches Some(f) && f.step == Some(s)
        &&& s.0 < t.steps.len() && s.0 < self.lineage_after.step_graph().steps.len()
            && t.reqs.contains_key(x.steps.req)
        &&& line(t.steps, s).req == Some(x.steps.req) && line(t.steps, s).token == step_input_taken(
            self.lineage_before,
            l,
            g.first + j,
        ) && line(t.steps, s).fed == feeds_input_tokens(l)
        &&& edge_chain(self.lineage_after.step_graph(), self.rule_links.input_edge, s).len()
            == x.steps.previous_step_count + g.first + j + 1
    }

    /// `output_at` holds of each output of batched request `i`, and which steps they are: if it is
    /// fed, each of its steps.
    #[verifier::opaque]
    pub(super) open spec fn batched_request_gives(self, i: int) -> bool {
        let g = self.ends[i].gives;
        &&& g.first + g.count <= self.numbers[i].steps.count
        &&& self.parts[i].link.take is Fed ==> g.first == 0 && g.count == new_steps(
            self.lineage_before.schema(),
            self.parts[i].link,
        )
        &&& self.parts[i].link.take matches LinkInputs::Delivered { lo, hi, .. } ==> g.count > 0
            ==> g.count == 1 && g.first + 1 == hi - lo
        &&& forall|j: int| 0 <= j < g.count ==> #[trigger] self.output_at(i, j)
    }

    /// What is known of the batched requests after the links, and of the outputs that the record
    /// names.
    #[verifier::opaque]
    pub(super) open spec fn rows_known(self) -> bool {
        let n = self.parts.len();
        &&& self.numbers.len() == n && self.ends.len() == n && self.added_steps@.len() == n
        &&& forall|i: int| 0 <= i < n ==> #[trigger] self.batched_request_at_end(i)
        &&& forall|i: int| 0 <= i < n ==> #[trigger] self.batched_request_gives(i)
        &&& forall|i: int, j: int|
            0 <= i < j < n ==> last_of(#[trigger] self.numbers[i]) < (
            #[trigger] self.numbers[j]).steps.first
        &&& outputs_of(self.kind) == outputs_given_below(self.ends, n as int)
            && later_batched_requests(self.runs, self.parts, self.numbers, self.ends)
        &&& forall|i: int, j: int|
            0 <= i < n && 0 <= j < self.ends[i].gives.count ==> output_place(
                self.kind,
                outputs_given_below(self.ends, i) + j,
                StepId(#[trigger] self.out_of(i, j) as nat),
            )
        &&& forall|i: int|
            0 <= i < n && (#[trigger] self.ends[i]).first ==> self.ends[i].gives.count == 1
                && self.out_of(i, 0) == last_of(
                self.numbers[i],
            )
        // Where the first output step takes in no input token: a step that may be one, of the
        // request of a batched request with an output, is the last step of a batched request that
        // said so.
        &&& !self.rule_links.input_first ==> forall|i: int, g: StepId|
            0 <= i < n && self.ends[i].gives.count > 0 && !self.first_output_steps.contains_key(
                self.numbers[i].steps.req.0,
            ) && !self.runs.whose.contains_key(self.numbers[i].steps.req.0)
                && #[trigger] self.may_begin(i, g) ==> exists|k: int|
                0 <= k < n && last_of(#[trigger] self.numbers[k]) == g.0 && self.ends[k].first
                    && self.numbers[k].steps.req == self.numbers[i].steps.req
    }

    /// Step `g` may be the first output step of batched request `i`'s request.
    pub(super) open spec fn may_begin(self, i: int, g: StepId) -> bool {
        let (t, q) = (self.lineage_after.requests(), self.numbers[i].steps.req);
        t.reqs[q].last matches Some(x) && first_out_ok(
            t,
            self.lineage_after.step_graph(),
            self.rule_links,
            q,
            x,
            g,
        )
    }

    /// `notes` are the notes of the first `k` batched requests, and of the first `j` outputs of
    /// batched request `k`.
    #[verifier::opaque]
    pub(super) open spec fn noted(self, notes: Seq<(StepNote, u32)>, k: int, j: int) -> bool {
        &&& notes.len() == outputs_given_below(self.ends, k) + j && note_reqs(notes) == more_of(
            emit_reqs(self.runs, self.numbers, self.ends, k),
            client(self.runs, self.numbers[k].steps.req),
            j as nat,
        )
        &&& forall|i: int|
            0 <= i < notes.len() ==> client_note(
                self.lineage_after,
                self.rule_links,
                self.runs,
                (#[trigger] notes[i]).0,
            ) && output_of(self.kind, i, notes[i].0) && self.n0() <= notes[i].0.step && (k
                < self.numbers.len() ==> notes[i].0.step < self.out_of(k, j))
        &&& forall|i: int, m: int|
            0 <= i < m < notes.len() ==> (#[trigger] notes[i]).0.step < (#[trigger] notes[m]).0.step
        &&& forall|i: int|
            0 <= i < notes.len() && (#[trigger] notes[i]).0.is_first_output
                ==> !self.first_output_steps.contains_key(notes[i].0.req.0)
        &&& forall|i: int, m: int|
            0 <= i < m < notes.len() && (#[trigger] notes[i]).0.is_first_output && (
            #[trigger] notes[m]).0.is_first_output ==> notes[i].0.req != notes[m].0.req
        &&& forall|r: int|
            (0 <= r < k || r == k && j > 0) && (#[trigger] self.ends[r]).first
                && !self.first_output_steps.contains_key(self.numbers[r].steps.req.0) ==> has_note(
                notes,
                self.numbers[r].steps.req,
            )
    }

    /// Batched request `k` is of a later run.
    pub(super) open spec fn runs_later(self, k: int) -> bool {
        self.runs.whose.contains_key(self.numbers[k].steps.req.0)
    }

    /// The parents that a note of a step of batched request `k` names: those that the step has,
    /// `ps`. For a later run's step that took in the last delivered token, the client's last step
    /// stands in place of each.
    pub(super) open spec fn noted_parents(self, k: int, ps: Seq<Option<usize>>) -> Seq<
        Option<usize>,
    > {
        if self.runs_later(k) && self.parts[k].link.take is Delivered {
            parents_moved_to_client(
                ps,
                self.runs.now[self.runs.whose[self.numbers[k].steps.req.0]].behind,
            )
        } else {
            ps
        }
    }

    /// `x` is the note of output `j` of batched request `k`, as the loop makes it after `notes`.
    pub(super) open spec fn note_is(
        self,
        notes: Seq<(StepNote, u32)>,
        k: int,
        j: int,
        x: StepNote,
    ) -> bool {
        let (q, l) = (self.numbers[k].steps.req, self.parts[k].link);
        &&& x.step == self.out_of(k, j) && x.req == client(self.runs, q)
        &&& x.step < self.lineage_after.step_graph().steps.len()
            && self.lineage_after.step_graph().steps[x.step as int].stage == StageId(x.stage as nat)
        &&& exists|ps: Seq<Option<usize>>| #[trigger]
            parents_known(
                self.lineage_after.step_graph(),
                self.lineage_after.schema(),
                StepId(x.step as nat),
                ps,
            ) && x.parents@ == self.noted_parents(k, ps)
        &&& x.is_first_output == (self.ends[k].first && !self.first_output_steps.contains_key(q.0)
            && !has_note(notes, q))
        &&& match x.fed {
            Some(v) => feeds_input_tokens(l) && step_input_taken(
                self.lineage_before,
                l,
                self.ends[k].gives.first + j,
            ) == Some(v@),
            None => !feeds_input_tokens(l),
        }
    }

    // ------------------------------------------------------------ From the links
    /// The links as `lineage::lemma_first_ends` asks for them.
    proof fn lemma_apart(self)
        requires
            self.linked(),
        ensures
            links_compatible(self.lineage_before, record_links(self.parts), 0),
    {
        reveal(LinkedBatchedRequests::linked);
        reveal(links_compatible);
        reveal(last_input_tokens_once);
        let ls = record_links(self.parts);
        assert forall|i: int| 0 <= i < ls.len() implies may_link(
            self.lineage_before,
            #[trigger] ls[i],
        ) by {
            assert(ls[i] == self.parts[i].link);
        }
        assert forall|i: int, j: int|
            0 <= i < j < ls.len() && self.lineage_before.completed_input_request(
                #[trigger] ls[i],
            ) is Some implies self.lineage_before.completed_input_request(ls[i])
            != self.lineage_before.completed_input_request(#[trigger] ls[j]) by {
            assert(ls[i] == self.parts[i].link && ls[j] == self.parts[j].link);
        }
    }

    /// What `linked` says of batched request `i` alone, and what the links left of it.
    spec fn one_linked(self, i: int) -> bool {
        let (x, l, e, o) = (
            self.numbers[i],
            self.parts[i].link,
            self.ends[i],
            self.added_steps@[i],
        );
        &&& self.lineage_after.inv() && input_edge(self.lineage_after.schema()) == Some(
            self.rule_links.input_edge,
        )
        &&& link_ready(self.lineage_before, l) && stages_match_link(
            self.lineage_before,
            l,
            self.rule_links,
            e,
        ) && outputs_marked(self.lineage_before, l, e.gives) && steps_are(
            self.lineage_after,
            o.last(),
            x.steps,
        )
        &&& self.batched_request_at_end(i) && all_handles_name_steps(
            self.lineage_before,
            self.lineage_after,
            l,
            o,
        )
    }

    /// `one_linked` holds of each batched request.
    proof fn lemma_one_linked(self, i: int)
        requires
            self.linked(),
            0 <= i < self.parts.len(),
        ensures
            self.one_linked(i),
    {
        self.lemma_apart();
        self.lemma_rows_end();
        assert(self.batched_request_at_end(i));
        reveal(LinkedBatchedRequests::linked);
        let ls = record_links(self.parts);
        assert(ls[i] == self.parts[i].link);
        assert(all_handles_name_steps(
            self.lineage_before,
            self.lineage_after,
            ls[i],
            self.added_steps@[i],
        )) by {
            lemma_first_ends(
                self.lineage_before,
                ls,
                self.lineage_after,
                self.added_steps,
                self.rule_links,
            );
        }
        assert(input_edge(self.lineage_after.schema()) == Some(self.rule_links.input_edge)) by {
            lemma_linked_in_turn(self.lineage_before, ls, self.lineage_after, self.added_steps);
            self.lineage_after.lemma_input_edge_at();
            lemma_step_graph_links(self.rule_links);
            reveal(links_of);
        }
    }

    /// Output `j` of batched request `i` after the links.
    proof fn lemma_output_at(self, i: int, j: int)
        requires
            self.one_linked(i),
            0 <= j < self.ends[i].gives.count,
        ensures
            self.output_at(i, j),
    {
        let (x, l, g, o) = (
            self.numbers[i],
            self.parts[i].link,
            self.ends[i].gives,
            self.added_steps@[i],
        );
        assert(gives_as(self.lineage_before, l, g)) by {
            reveal(stages_match_link);
        }
        reveal(outputs_marked);
        reveal(all_handles_name_steps);
        assert(out_marked(self.lineage_before, l, g, j));
        assert(handle_names_marked_step(
            self.lineage_before,
            self.lineage_after,
            l,
            o,
            o.len() - g.count + j,
        ));
        lemma_chain_to(
            self.lineage_after,
            o.last(),
            x.steps,
            g.first + j,
            self.rule_links.input_edge,
        );
    }

    /// The outputs of batched request `i` after the links.
    proof fn lemma_gives_at(self, i: int)
        requires
            self.linked(),
            0 <= i < self.parts.len(),
        ensures
            self.batched_request_gives(i),
    {
        self.lemma_one_linked(i);
        let (l, g) = (self.parts[i].link, self.ends[i].gives);
        assert(gives_as(self.lineage_before, l, g)) by {
            reveal(stages_match_link);
        }
        // Which of its steps give the outputs.
        if l.take is Fed || l.take is Parent {
            self.lineage_before.lemma_word_gives(l);
        } else {
            self.lineage_before.lemma_one_output(l);
        }
        self.lineage_before.lemma_delivered_in(l);
        assert(g.first + g.count <= self.numbers[i].steps.count);
        assert(l.take is Fed ==> g.first == 0 && g.count == new_steps(
            self.lineage_before.schema(),
            l,
        ));
        assert(l.take matches LinkInputs::Delivered { lo, hi, .. } ==> g.count > 0 ==> g.count == 1
            && g.first + 1 == hi - lo);
        assert forall|j: int| 0 <= j < g.count implies #[trigger] self.output_at(i, j) by {
            self.lemma_output_at(i, j);
        }
        reveal(LinkedBatchedRequests::batched_request_gives);
    }

    /// Every batched request after the links.
    proof fn lemma_rows_end(self)
        requires
            self.linked(),
        ensures
            forall|i: int| 0 <= i < self.parts.len() ==> #[trigger] self.batched_request_at_end(i),
    {
        self.lemma_apart();
        reveal(LinkedBatchedRequests::linked);
        let ls = record_links(self.parts);
        lemma_first_ends(
            self.lineage_before,
            ls,
            self.lineage_after,
            self.added_steps,
            self.rule_links,
        );
        assert forall|i: int|
            0 <= i < self.parts.len() implies #[trigger] self.batched_request_at_end(i) by {
            let (x, l, t) = (self.numbers[i], self.parts[i].link, self.added_steps@[i].last());
            assert(ls[i] == l);
            assert(batched_request_made(
                self.lineage_before,
                self.lineage_after,
                ls[i],
                self.added_steps@[i],
                self.rule_links,
            ));
            lemma_next_first(self.lineage_before, l, x.steps.first as int, x.steps);
            lemma_rows_from(self.numbers, self.lineage_before.step_graph().steps.len() as int, i);
            lemma_batched_request_last(self.lineage_after, t, x.steps);
            assert(stages_match_link(self.lineage_before, l, self.rule_links, self.ends[i]));
            reveal(stages_match_link);
        }
    }

    /// Where the first output step takes in no input token: a step that may be one, of the request
    /// of a batched request with an output, is the end of a batched request that said so.
    proof fn lemma_begins_in_batched_request(self, i: int, g: StepId) -> (k: int)
        requires
            self.linked(),
            !self.rule_links.input_first,
            0 <= i < self.parts.len(),
            self.ends[i].gives.count > 0 && !self.first_output_steps.contains_key(
                self.numbers[i].steps.req.0,
            ) && !self.runs.whose.contains_key(self.numbers[i].steps.req.0),
            self.may_begin(i, g),
        ensures
            0 <= k < self.parts.len(),
            last_of(self.numbers[k]) == g.0,
            self.ends[k].first,
            self.numbers[k].steps.req == self.numbers[i].steps.req,
    {
        self.lemma_apart();
        self.lemma_rows_end();
        reveal(LinkedBatchedRequests::linked);
        let ls = record_links(self.parts);
        let q = self.numbers[i].steps.req;
        assert(self.batched_request_at_end(i));
        if g.0 < self.lineage_before.step_graph().steps.len() {
            // Then the request had one before the record.
            lemma_first_ends(
                self.lineage_before,
                ls,
                self.lineage_after,
                self.added_steps,
                self.rule_links,
            );
            assert(ls[i] == self.parts[i].link);
            assert(self.lineage_before.ends_in_output(ls[i])) by {
                assert(stages_match_link(
                    self.lineage_before,
                    self.parts[i].link,
                    self.rule_links,
                    self.ends[i],
                ));
                reveal(stages_match_link);
            }
            assert(self.lineage_before.schema().rule.input_first == self.rule_links.input_first)
                by {
                lemma_input_first(self.lineage_before.schema(), self.rule_links);
            }
            assert(self.lineage_before.requests().reqs[q].last is Some);
            lemma_first_before(
                self.lineage_before,
                ls,
                self.lineage_after,
                self.added_steps,
                self.rule_links,
                q,
                g,
            );
            assert(request_table::has_first(
                self.lineage_before.requests(),
                self.lineage_before.step_graph(),
                self.rule_links,
                q,
            ));
            reveal(first_outputs_all_noted);
            assert(self.numbers[i].steps.req == q);
            assert(false);
            0
        } else {
            self.lineage_after.lemma_lines();
            assert(self.lineage_before.schema().rule.input_first == self.rule_links.input_first)
                by {
                lemma_input_first(self.lineage_before.schema(), self.rule_links);
            }
            let k = lemma_first_of_batched_request(
                self.lineage_before,
                ls,
                self.lineage_after,
                self.added_steps,
                self.rule_links,
                g,
            );
            assert(ls[k] == self.parts[k].link);
            assert(self.batched_request_at_end(k));
            // Such a batched request takes in nothing, so it owes no delivered token and gives its
            // one output.
            assert(self.ends[k].gives.count == 1) by {
                assert(link_ready(self.lineage_before, ls[k]) && stages_match_link(
                    self.lineage_before,
                    ls[k],
                    self.rule_links,
                    self.ends[k],
                ));
                self.lineage_before.lemma_one_output(ls[k]);
                reveal(stages_match_link);
            }
            k
        }
    }

    /// What is known of the batched requests once they are linked.
    pub(super) proof fn lemma_known(self)
        requires
            self.linked(),
        ensures
            self.rows_known(),
    {
        self.lemma_rows_end();
        lemma_kind_places(self);
        assert(self.numbers.len() == self.parts.len() && self.ends.len() == self.parts.len()
            && self.added_steps@.len() == self.parts.len() && later_batched_requests(
            self.runs,
            self.parts,
            self.numbers,
            self.ends,
        )) by {
            reveal(LinkedBatchedRequests::linked);
        }
        assert forall|i: int|
            0 <= i < self.parts.len() implies #[trigger] self.batched_request_gives(i) by {
            self.lemma_gives_at(i);
        }
        assert forall|i: int, j: int| 0 <= i < j < self.parts.len() implies last_of(
            #[trigger] self.numbers[i],
        ) < (#[trigger] self.numbers[j]).steps.first by {
            reveal(LinkedBatchedRequests::linked);
            lemma_rows_rise(
                self.numbers,
                self.lineage_before.step_graph().steps.len() as int,
                i,
                j,
            );
        }
        assert forall|i: int|
            0 <= i < self.parts.len() && (
            #[trigger] self.ends[i]).first implies self.ends[i].gives.count == 1 && self.out_of(
            i,
            0,
        ) == last_of(self.numbers[i]) by {
            assert(self.batched_request_at_end(i));
            reveal(LinkedBatchedRequests::linked);
            assert(stages_match_link(
                self.lineage_before,
                self.parts[i].link,
                self.rule_links,
                self.ends[i],
            ));
            reveal(stages_match_link);
        }
        if !self.rule_links.input_first {
            assert forall|i: int, g: StepId|
                0 <= i < self.parts.len() && self.ends[i].gives.count > 0
                    && !self.first_output_steps.contains_key(self.numbers[i].steps.req.0)
                    && !self.runs.whose.contains_key(self.numbers[i].steps.req.0)
                    && #[trigger] self.may_begin(i, g) implies exists|k: int|
                0 <= k < self.parts.len() && last_of(#[trigger] self.numbers[k]) == g.0
                    && self.ends[k].first && self.numbers[k].steps.req
                    == self.numbers[i].steps.req by {
                let k = self.lemma_begins_in_batched_request(i, g);
                assert(last_of(self.numbers[k]) == g.0);
            }
        }
        reveal(LinkedBatchedRequests::rows_known);
    }

    /// How many batched requests there are, and that each has a last step.
    pub(super) proof fn lemma_lens(self)
        requires
            self.linked(),
        ensures
            self.parts.len() == self.numbers.len() == self.ends.len() == self.added_steps@.len(),
            forall|i: int| 0 <= i < self.parts.len() ==> #[trigger] self.batched_request_at_end(i),
    {
        self.lemma_rows_end();
        reveal(LinkedBatchedRequests::linked);
    }

    // ------------------------------------------------------------ Note by note
    /// No output is noted before the first batched request.
    pub(super) proof fn lemma_none_noted(self, notes: Seq<(StepNote, u32)>)
        requires
            notes.len() == 0,
        ensures
            self.noted(notes, 0, 0),
    {
        reveal(LinkedBatchedRequests::noted);
        lemma_no_notes(notes);
    }

    /// All outputs of batched request `k` are noted, so the next one is reached.
    proof fn lemma_row_noted(self, notes: Seq<(StepNote, u32)>, k: int)
        requires
            self.rows_known() && 0 <= k < self.parts.len(),
            self.noted(notes, k, self.ends[k].gives.count as int),
        ensures
            self.noted(notes, k + 1, 0),
    {
        reveal(LinkedBatchedRequests::noted);
        reveal(LinkedBatchedRequests::rows_known);
        assert(self.batched_request_gives(k));
        reveal(LinkedBatchedRequests::batched_request_gives);
        if k + 1 < self.numbers.len() {
            assert(last_of(self.numbers[k]) < self.numbers[k + 1].steps.first);
        }
    }

    /// Batched request `k`, as the loop begins with it: one that is fed gives an output at each of
    /// its steps.
    pub(super) proof fn lemma_row_known(self, k: int)
        requires
            self.rows_known() && 0 <= k < self.parts.len(),
        ensures
            self.batched_request_at_end(k) && self.batched_request_gives(k),
            self.parts[k].link.take is Fed ==> self.ends[k].gives.first == 0
                && self.ends[k].gives.count == new_steps(
                self.lineage_before.schema(),
                self.parts[k].link,
            ),
            self.parts[k].link.take matches LinkInputs::Delivered { lo, hi, .. }
                ==> self.ends[k].gives.count > 0 ==> self.ends[k].gives.count == 1
                && self.ends[k].gives.first + 1 == hi - lo,
    {
        reveal(LinkedBatchedRequests::rows_known);
        assert(self.batched_request_at_end(k) && self.batched_request_gives(k));
        reveal(LinkedBatchedRequests::batched_request_gives);
    }

    /// The numbers with which the loop reads output `j` of batched request `k`.
    proof fn lemma_out_numbers(self, k: int, j: int)
        requires
            self.rows_known() && 0 <= k < self.parts.len() && 0 <= j < self.ends[k].gives.count,
        ensures
            self.output_at(k, j),
            self.parts[k].link.take is Fed ==> self.ends[k].gives.first == 0
                && self.ends[k].gives.count == new_steps(
                self.lineage_before.schema(),
                self.parts[k].link,
            ),
            self.parts[k].link.take matches LinkInputs::Delivered { lo, hi, .. }
                ==> self.ends[k].gives.count > 0 ==> self.ends[k].gives.count == 1
                && self.ends[k].gives.first + 1 == hi - lo,
    {
        reveal(LinkedBatchedRequests::rows_known);
        assert(self.batched_request_gives(k));
        reveal(LinkedBatchedRequests::batched_request_gives);
    }

    /// **A note that is marked as the first output is of the oldest step that may be it.**
    proof fn lemma_first_right(self, notes: Seq<(StepNote, u32)>, k: int, s: StepId)
        requires
            self.rows_known() && self.noted(notes, k, 0),
            0 <= k < self.parts.len() && !self.runs_later(k),
            s.0 == last_of(self.numbers[k]),
            self.ends[k].first && !self.first_output_steps.contains_key(self.numbers[k].steps.req.0)
                && !has_note(notes, self.numbers[k].steps.req),
        ensures
            ({
                let (t, q) = (self.lineage_after.requests(), self.numbers[k].steps.req);
                t.reqs[q].last matches Some(x) && is_first_out(
                    t,
                    self.lineage_after.step_graph(),
                    self.rule_links,
                    q,
                    x,
                    s,
                )
            }),
    {
        reveal(LinkedBatchedRequests::rows_known);
        let (t, q) = (self.lineage_after.requests(), self.numbers[k].steps.req);
        assert(self.batched_request_at_end(k));
        let x = t.reqs[q].last->0;
        assert(first_out_ok(t, self.lineage_after.step_graph(), self.rule_links, q, x, s));
        if !self.rule_links.input_first {
            assert forall|g: StepId| #[trigger]
                first_out_ok(
                    t,
                    self.lineage_after.step_graph(),
                    self.rule_links,
                    q,
                    x,
                    g,
                ) implies s.0 <= g.0 by {
                assert(self.ends[k].gives.count > 0 && !self.runs_later(k) && self.may_begin(k, g));
                let r = choose|r: int|
                    0 <= r < self.parts.len() && last_of(#[trigger] self.numbers[r]) == g.0
                        && self.ends[r].first && self.numbers[r].steps.req == q;
                if r < k {
                    reveal(LinkedBatchedRequests::noted);
                    assert(has_note(notes, self.numbers[r].steps.req));
                } else if r > k {
                    assert(last_of(self.numbers[k]) < self.numbers[r].steps.first
                        && self.batched_request_at_end(r));
                }
            }
        }
    }

    /// The note of output `j` of batched request `k` is right.
    proof fn lemma_note_right(self, notes: Seq<(StepNote, u32)>, k: int, j: int, x: StepNote)
        requires
            self.rows_known() && self.noted(notes, k, j),
            0 <= k < self.parts.len() && 0 <= j < self.ends[k].gives.count,
            self.note_is(notes, k, j, x),
        ensures
            client_note(self.lineage_after, self.rule_links, self.runs, x),
            output_of(self.kind, outputs_given_below(self.ends, k) + j, x),
            self.n0() <= x.step,
            x.is_first_output ==> !self.runs_later(k),
    {
        self.lemma_out_numbers(k, j);
        assert(self.ends[k].first ==> j == 0 && self.out_of(k, 0) == last_of(self.numbers[k])) by {
            reveal(LinkedBatchedRequests::rows_known);
        }
        assert(later_batched_requests(self.runs, self.parts, self.numbers, self.ends)
            && self.numbers.len() == self.parts.len()) by {
            reveal(LinkedBatchedRequests::rows_known);
        }
        assert(self.runs_later(k) ==> !self.ends[k].first) by {
            reveal(later_batched_requests);
        }
        if x.is_first_output {
            self.lemma_first_right(notes, k, StepId(x.step as nat));
        }
        assert(output_place(
            self.kind,
            outputs_given_below(self.ends, k) + j,
            StepId(self.out_of(k, j) as nat),
        )) by {
            reveal(LinkedBatchedRequests::rows_known);
        }
        let ps = choose|ps: Seq<Option<usize>>| #[trigger]
            parents_known(
                self.lineage_after.step_graph(),
                self.lineage_after.schema(),
                StepId(x.step as nat),
                ps,
            ) && x.parents@ == self.noted_parents(k, ps);
        if self.runs_later(k) {
            reveal(later_batched_requests);
            reveal(later_note);
            assert(parents_known(
                self.lineage_after.step_graph(),
                self.lineage_after.schema(),
                StepId(x.step as nat),
                ps,
            ));
            assert(self.numbers[k].steps.previous_step_count + self.ends[k].gives.first + j + 1
                == edge_chain(
                self.lineage_after.step_graph(),
                self.rule_links.input_edge,
                StepId(x.step as nat),
            ).len());
            assert(later_note(
                self.lineage_after,
                self.rule_links,
                self.runs,
                self.numbers[k].steps.req,
                x,
            ));
        } else {
            assert(note_right(self.lineage_after, self.rule_links, x));
        }
    }

    /// One output more is noted.
    proof fn lemma_note_next(
        self,
        notes: Seq<(StepNote, u32)>,
        k: int,
        j: int,
        x: StepNote,
        batch_index: u32,
    )
        requires
            self.rows_known() && self.noted(notes, k, j),
            0 <= k < self.parts.len() && 0 <= j < self.ends[k].gives.count,
            self.note_is(notes, k, j, x),
        ensures
            self.noted(notes.push((x, batch_index)), k, j + 1),
    {
        self.lemma_note_right(notes, k, j, x);
        lemma_note_more(notes, (x, batch_index));
        let more = notes.push((x, batch_index));
        let q = self.numbers[k].steps.req;
        assert(x.is_first_output ==> client(self.runs, q) == q);
        assert(self.numbers.len() == self.parts.len()) by {
            reveal(LinkedBatchedRequests::rows_known);
        }
        reveal(LinkedBatchedRequests::noted);
        let n = notes.len() as int;
        assert(more[n] == (x, batch_index));
        assert forall|i: int| 0 <= i < n implies #[trigger] more[i] == notes[i] by {}
        assert forall|i: int| 0 <= i < more.len() implies client_note(
            self.lineage_after,
            self.rule_links,
            self.runs,
            (#[trigger] more[i]).0,
        ) && output_of(self.kind, i, more[i].0) && self.n0() <= more[i].0.step && more[i].0.step
            < self.out_of(k, j + 1) by {
            if i < n {
                assert(more[i] == notes[i]);
            }
        }
        assert forall|i: int, m: int| 0 <= i < m < more.len() implies (#[trigger] more[i]).0.step
            < (#[trigger] more[m]).0.step by {
            assert(more[i] == notes[i]);
            if m < n {
                assert(more[m] == notes[m]);
            }
        }
        assert forall|p: ReqId| has_note(notes, p) implies #[trigger] has_note(more, p) by {
            let i = choose|i: int|
                0 <= i < notes.len() && (#[trigger] notes[i]).0.is_first_output && notes[i].0.req
                    == p;
            assert(more[i].0.is_first_output && more[i].0.req == p);
        }
        if x.is_first_output {
            assert(has_note(more, q));
        }
        assert forall|i: int, m: int|
            0 <= i < m < more.len() && (#[trigger] more[i]).0.is_first_output && (
            #[trigger] more[m]).0.is_first_output implies more[i].0.req != more[m].0.req by {
            assert(more[i] == notes[i]);
            if m < n {
                assert(more[m] == notes[m]);
            } else {
                assert(notes[i].0.is_first_output);
            }
        }
        assert forall|r: int|
            0 <= r <= k && (#[trigger] self.ends[r]).first && !self.first_output_steps.contains_key(
                self.numbers[r].steps.req.0,
            ) implies has_note(more, self.numbers[r].steps.req) by {
            if r < k {
                assert(has_note(notes, self.numbers[r].steps.req));
            } else {
                assert(x.is_first_output || has_note(notes, q));
            }
        }
    }

    // ------------------------------------------------------------ One row's outputs, one after the
    // other
    /// The tokens that a fed batched request `k` takes in are there, by the bytes of its link. The
    /// step schema is the same before and after the links.
    pub(super) open spec fn fed_tokens_present(self, k: int) -> bool {
        let g = self.lineage_before.schema();
        // The root of a later run has the tokens delivered to its client, after the links as before
        // them.
        &&& self.parts[k].link.take matches LinkInputs::Delivered { root, lo, hi } ==> (
        self.lineage_before.fact(*root) matches Some(f) && lo < hi && self.lineage_after.fact(*root)
            == Some(f) && hi * g.input_form.width <= f.delivered.len())
        &&& self.lineage_after.schema() == g && (self.parts[k].link.take matches LinkInputs::Fed {
            token_count: tokens,
            token_id,
        } ==> fed_bytes(g.filler(), token_id).len() == tokens * g.input_form.width)
    }

    /// `fed_tokens_present` holds of batched request `k`.
    proof fn lemma_one_fed(self, k: int)
        requires
            self.linked() && self.lineage_after.schema() == self.lineage_before.schema(),
            0 <= k < self.parts.len(),
        ensures
            self.fed_tokens_present(k),
    {
        let l = self.parts[k].link;
        assert(link_ready(self.lineage_before, l) && linked_in_turn(
            self.lineage_before,
            record_links(self.parts),
            self.lineage_after,
            self.added_steps,
        )) by {
            reveal(LinkedBatchedRequests::linked);
        }
        self.lineage_before.lemma_fed_in(l);
        self.lineage_before.lemma_delivered_in(l);
        if let LinkInputs::Delivered { root, .. } = l.take {
            lemma_root_stays(
                self.lineage_before,
                record_links(self.parts),
                self.lineage_after,
                self.added_steps,
                *root,
            );
        }
    }

    /// `fed_tokens_present` holds of each batched request.
    pub(super) proof fn lemma_fed_tokens_present(self)
        requires
            self.linked() && self.lineage_after.schema() == self.lineage_before.schema(),
        ensures
            forall|k: int| 0 <= k < self.parts.len() ==> #[trigger] self.fed_tokens_present(k),
    {
        assert forall|k: int| 0 <= k < self.parts.len() implies #[trigger] self.fed_tokens_present(
            k,
        ) by {
            self.lemma_one_fed(k);
        }
    }

    /// **The loop is at output `j` of batched request `k`**: the notes of its first `j` outputs
    /// stand after those of the batched requests before it.
    #[verifier::opaque]
    pub(super) open spec fn batched_request_going(
        self,
        k: int,
        j: int,
        notes: Seq<(StepNote, u32)>,
    ) -> bool {
        self.rows_known() && 0 <= k < self.parts.len() && 0 <= j <= self.ends[k].gives.count
            && self.noted(notes, k, j)
    }

    /// The loop begins a batched request with none of its outputs noted.
    pub(super) proof fn lemma_batched_request_goes(self, k: int, notes: Seq<(StepNote, u32)>)
        requires
            self.rows_known() && 0 <= k < self.parts.len() && self.noted(notes, k, 0),
        ensures
            self.batched_request_going(k, 0, notes),
    {
        self.lemma_row_known(k);
        reveal(LinkedBatchedRequests::batched_request_going);
    }

    /// What the loop reads of output `j`: its token is there, its step's number fits, and a batched
    /// request that is fed gives an output at each of its steps.
    pub(super) proof fn lemma_row_reads(self, k: int, j: int, notes: Seq<(StepNote, u32)>)
        requires
            self.batched_request_going(k, j, notes),
            j < self.ends[k].gives.count,
        ensures
            ({
                let (g, o) = (self.ends[k].gives, self.added_steps@[k]);
                &&& g.count <= o.len() && self.out_of(k, j) < usize::MAX
                &&& self.lineage_after.fact(o[o.len() - g.count + j]) matches Some(f)
                    && f.step matches Some(s) && s.0 == self.out_of(k, j)
                &&& self.parts[k].link.take matches LinkInputs::Fed { token_count: tokens, .. }
                    ==> g.first == 0 && g.count == tokens
                &&& self.parts[k].link.take matches LinkInputs::Delivered { lo, hi, .. } ==> g.count
                    == 1 && g.first + 1 == hi - lo
            }),
    {
        reveal(LinkedBatchedRequests::batched_request_going);
        self.lemma_out_numbers(k, j);
    }

    /// **One output more**: `n`, the note of output `j` with its batch index, goes after `notes`.
    pub(super) proof fn lemma_row_on(
        self,
        k: int,
        j: int,
        notes: Seq<(StepNote, u32)>,
        n: (StepNote, u32),
    )
        requires
            self.batched_request_going(k, j, notes),
            j < self.ends[k].gives.count,
            self.note_is(notes, k, j, n.0),
        ensures
            self.batched_request_going(k, j + 1, notes.push(n)),
    {
        reveal(LinkedBatchedRequests::batched_request_going);
        self.lemma_note_next(notes, k, j, n.0, n.1);
    }

    /// The same for a note whose step has the parents `ps`.
    pub(super) proof fn lemma_row_on_from(
        self,
        k: int,
        j: int,
        notes: Seq<(StepNote, u32)>,
        n: (StepNote, u32),
        ps: Seq<Option<usize>>,
    )
        requires
            self.batched_request_going(k, j, notes),
            j < self.ends[k].gives.count,
            n.0.step == self.out_of(k, j) && n.0.req == client(
                self.runs,
                self.numbers[k].steps.req,
            ),
            n.0.step < self.lineage_after.step_graph().steps.len()
                && self.lineage_after.step_graph().steps[n.0.step as int].stage == StageId(
                n.0.stage as nat,
            ),
            parents_known(
                self.lineage_after.step_graph(),
                self.lineage_after.schema(),
                StepId(n.0.step as nat),
                ps,
            ) && n.0.parents@ == self.noted_parents(k, ps),
            n.0.is_first_output == (self.ends[k].first && !self.first_output_steps.contains_key(
                self.numbers[k].steps.req.0,
            ) && !has_note(notes, self.numbers[k].steps.req)),
            match n.0.fed {
                Some(v) => feeds_input_tokens(self.parts[k].link) && step_input_taken(
                    self.lineage_before,
                    self.parts[k].link,
                    self.ends[k].gives.first + j,
                ) == Some(v@),
                None => !feeds_input_tokens(self.parts[k].link),
            },
        ensures
            self.batched_request_going(k, j + 1, notes.push(n)),
    {
        assert(self.note_is(notes, k, j, n.0));
        self.lemma_row_on(k, j, notes, n);
    }

    /// All outputs of batched request `k` are noted.
    pub(super) proof fn lemma_batched_request_done(self, k: int, notes: Seq<(StepNote, u32)>)
        requires
            self.batched_request_going(k, self.ends[k].gives.count as int, notes),
        ensures
            self.noted(notes, k + 1, 0),
    {
        reveal(LinkedBatchedRequests::batched_request_going);
        self.lemma_row_noted(notes, k);
    }

    /// The outputs of every batched request are noted.
    pub(super) proof fn lemma_all_noted(self, notes: Seq<(StepNote, u32)>)
        requires
            self.rows_known() && self.noted(notes, self.parts.len() as int, 0),
        ensures
            notes_as(
                self.lineage_after,
                (self.rule_links, self.runs),
                self.numbers,
                self.ends,
                self.kind,
                self.first_output_steps,
                notes,
            ),
            notes_new(notes, self.lineage_before.step_graph().steps.len()),
            no_first_output_missing(
                self.lineage_after,
                self.rule_links,
                (self.added_steps, self.ends),
                self.first_output_steps,
                notes,
            ),
    {
        reveal(LinkedBatchedRequests::rows_known);
        reveal(LinkedBatchedRequests::noted);
        reveal(notes_as);
        reveal(notes_new);
        reveal(no_first_output_missing);
        assert forall|r: int|
            0 <= r < self.added_steps@.len() && self.ends[r].gives.count > 0 implies (
        self.lineage_after.fact((#[trigger] self.added_steps@[r]).last()) matches Some(f) && (
        f.step is Some && !self.first_output_steps.contains_key(f.req.0)
            && self.lineage_after.requests().reqs[f.req].last is Some && first_out_ok(
            self.lineage_after.requests(),
            self.lineage_after.step_graph(),
            self.rule_links,
            f.req,
            self.lineage_after.requests().reqs[f.req].last->0,
            f.step->0,
        ) ==> has_note(notes, f.req))) by {
            assert(self.batched_request_at_end(r));
            if self.ends[r].first && !self.first_output_steps.contains_key(
                self.numbers[r].steps.req.0,
            ) {
                assert(has_note(notes, self.numbers[r].steps.req));
            }
        }
    }
}

/// A live step or root has its facts after the links as before them.
proof fn lemma_root_stays(
    a: Lineage,
    links: Seq<StepsToLink>,
    b: Lineage,
    o: Ragged<StepHandle>,
    t: StepHandle,
)
    requires
        linked_in_turn(a, links, b, o),
        a.fact(t) is Some,
    ensures
        b.fact(t) == a.fact(t),
{
    reveal(linked_in_turn);
    let ls = choose|ls: Seq<Lineage>| #[trigger] linked_through(ls, a, links, b, o);
    assert(linked_each(ls, links, o) && ls.len() == links.len() + 1 && ls[0] == a
        && ls[links.len() as int] == b) by {
        reveal(linked_through);
        reveal(linked_each);
    }
    lemma_root_through(ls, links, o, links.len() as int, t);
}

/// The same after the first `i` links.
proof fn lemma_root_through(
    ls: Seq<Lineage>,
    links: Seq<StepsToLink>,
    o: Ragged<StepHandle>,
    i: int,
    t: StepHandle,
)
    requires
        linked_each(ls, links, o) && ls.len() == links.len() + 1,
        0 <= i <= links.len(),
        ls[0].fact(t) is Some,
    ensures
        ls[i].fact(t) == ls[0].fact(t),
    decreases i,
{
    if i > 0 {
        lemma_root_through(ls, links, o, i - 1, t);
        reveal(linked_each);
        assert(ls[i - 1].inv() && ls[(i - 1) + 1].linked(ls[i - 1], links[i - 1], o@[i - 1]));
        Lineage::lemma_fact_kept(ls[i - 1], ls[i], links[i - 1], o@[i - 1], t);
    }
}

/// Step `i` of a chain has the chain's first `i + 1` steps up to it.
proof fn lemma_len_at(d: StepGraph, e: EdgeId, c: Seq<StepId>, i: int)
    requires
        0 <= i < c.len(),
        forall|k: int|
            0 <= k < c.len() ==> parent(d, #[trigger] c[k], e) == if k == 0 {
                None
            } else {
                Some(c[k - 1])
            },
    ensures
        edge_chain(d, e, c[i]).len() == i + 1,
    decreases i,
{
    assert(parent(d, c[i], e) == if i == 0 {
        None
    } else {
        Some(c[i - 1])
    });
    if i == 0 {
        lemma_chain_first(d, e, c[i]);
    } else {
        lemma_len_at(d, e, c, i - 1);
        lemma_chain_step(d, e, c[i], c[i - 1]);
    }
}

/// How many steps of its request's chain there are up to and including step `i` of a batched
/// request, by its numbers.
proof fn lemma_chain_to(b: Lineage, last: StepHandle, r: BatchedRequestSteps, i: int, e: EdgeId)
    requires
        b.inv(),
        steps_are(b, last, r),
        0 <= i < r.count,
        input_edge(b.schema()) == Some(e),
    ensures
        edge_chain(b.step_graph(), e, StepId((r.first + i) as nat)).len() == r.previous_step_count
            + i + 1,
{
    lemma_steps_chain(b, last, r);
    b.lemma_chain_parents(last);
    let c = b.fact_of(last).chain;
    lemma_numbers_at(c, r, i);
    lemma_len_at(b.step_graph(), e, c, r.previous_step_count + i);
}

/// The links of a rule say what its schema says of the first output step.
proof fn lemma_input_first(g: StepSchema, lk: LinksV)
    requires
        links_of(g, lk),
    ensures
        g.rule.input_first == lk.input_first,
{
    reveal(links_of);
    reveal(schema_links);
    lemma_step_graph_links(lk);
}

/// The last step of a batched request, by its numbers.
proof fn lemma_batched_request_last(b: Lineage, last: StepHandle, r: BatchedRequestSteps)
    requires
        b.inv(),
        steps_are(b, last, r),
        r.count >= 1,
    ensures
        b.fact(last) matches Some(f) && f.step == Some(StepId((r.first + r.count - 1) as nat)),
{
    lemma_steps_chain(b, last, r);
    lemma_chain_ends(b, last);
    lemma_numbers_at(b.fact(last)->0.chain, r, r.count - 1);
}

/// A live step is the last of its chain. It is a lemma of its own because the chain's parents name
/// one another.
proof fn lemma_chain_ends(b: Lineage, last: StepHandle)
    requires
        b.inv(),
        b.fact(last) matches Some(f) && f.step is Some,
    ensures
        b.fact(last)->0.chain.len() > 0,
        b.fact(last)->0.step == Some(b.fact(last)->0.chain.last()),
{
    b.lemma_chain_parents(last);
}

/// Batched requests that are numbered one after another start at `n0`.
proof fn lemma_rows_from(xs: Seq<BatchedRequestNumbers>, n0: int, i: int)
    requires
        in_turn(xs, n0),
        0 <= i < xs.len(),
    ensures
        n0 <= xs[i].steps.first,
        xs[i].steps.count >= 1,
    decreases i,
{
    if i > 0 {
        lemma_rows_from(xs, n0, i - 1);
        assert(xs[i].steps.first == xs[i - 1].steps.first + xs[i - 1].steps.count);
    }
}

/// A batched request that is numbered after another one starts after its last step.
proof fn lemma_rows_rise(xs: Seq<BatchedRequestNumbers>, n0: int, i: int, j: int)
    requires
        in_turn(xs, n0),
        0 <= i < j < xs.len(),
    ensures
        last_of(xs[i]) < xs[j].steps.first,
    decreases j,
{
    if i < j - 1 {
        lemma_rows_rise(xs, n0, i, j - 1);
    }
    assert(xs[j].steps.first == xs[j - 1].steps.first + xs[j - 1].steps.count);
    assert(xs[j - 1].steps.count >= 1);
}

/// Each batched request of the record gives what its batch entry gives.
#[verifier::opaque]
spec fn entries_give(b: Batch, parts: Seq<InvocationPart>, ends: Seq<BatchedRequestEnds>) -> bool {
    forall|k: int|
        0 <= k < parts.len() && (#[trigger] parts[k]).batch_index < b.requests@.len()
            ==> b.requests@[parts[k].batch_index as int].gives == ends[k].gives
}

/// A batch entry that no batched request of the record has gives nothing.
#[verifier::opaque]
spec fn others_give_none(b: Batch, parts: Seq<InvocationPart>) -> bool {
    forall|x: int|
        0 <= x < b.requests@.len() && (forall|k: int|
            0 <= k < parts.len() ==> (#[trigger] parts[k]).batch_index != x) ==> (
        #[trigger] b.requests@[x]).gives.count == 0
}

/// `lemma_emitting`, with its two conditions on the entries by name: open together, each would give
/// the other new entries to speak of.
proof fn lemma_emitting_by_name(
    b: Batch,
    parts: Seq<InvocationPart>,
    ends: Seq<BatchedRequestEnds>,
    s: int,
    i: int,
)
    requires
        0 <= s <= b.requests@.len(),
        0 <= i <= parts.len(),
        table_order(parts),
        forall|k: int| 0 <= k < i ==> (#[trigger] parts[k]).batch_index < s,
        forall|k: int| i <= k < parts.len() ==> (#[trigger] parts[k]).batch_index >= s,
        entries_give(b, parts, ends),
        others_give_none(b, parts),
    ensures
        output_count_before(b, s) == outputs_given_below(ends, i),
    decreases s,
{
    if s > 0 {
        b.requests@[s - 1].lemma_gives();
        if i > 0 && parts[i - 1].batch_index == s - 1 {
            assert forall|k: int| 0 <= k < i - 1 implies (#[trigger] parts[k]).batch_index < s
                - 1 by {
                assert(parts[k].batch_index < parts[i - 1].batch_index);
            }
            lemma_emitting_by_name(b, parts, ends, s - 1, i - 1);
            assert(b.requests@[s - 1].gives == ends[i - 1].gives) by {
                reveal(entries_give);
            }
        } else {
            assert forall|k: int| 0 <= k < i implies (#[trigger] parts[k]).batch_index < s - 1 by {
                if k < i - 1 {
                    assert(parts[k].batch_index < parts[i - 1].batch_index);
                }
            }
            lemma_emitting_by_name(b, parts, ends, s - 1, i);
            assert(b.requests@[s - 1].gives.count == 0) by {
                assert forall|k: int| 0 <= k < parts.len() implies (#[trigger] parts[k]).batch_index
                    != s - 1 by {
                    if k < i {
                        assert(parts[k].batch_index < s - 1);
                    }
                }
                reveal(others_give_none);
            }
        }
    } else if i > 0 {
        assert(parts[0].batch_index < s);
    }
}

/// The batch entries below `s` give as many outputs as the first `i` batched requests of the
/// record, when those are the ones whose batch index is below `s`.
proof fn lemma_emitting(
    b: Batch,
    parts: Seq<InvocationPart>,
    ends: Seq<BatchedRequestEnds>,
    s: int,
    i: int,
)
    requires
        0 <= s <= b.requests@.len(),
        0 <= i <= parts.len(),
        ends.len() == parts.len(),
        table_order(parts),
        forall|k: int| 0 <= k < i ==> (#[trigger] parts[k]).batch_index < s,
        forall|k: int| i <= k < parts.len() ==> (#[trigger] parts[k]).batch_index >= s,
        forall|k: int|
            0 <= k < parts.len() && (#[trigger] parts[k]).batch_index < b.requests@.len()
                ==> b.requests@[parts[k].batch_index as int].gives == ends[k].gives,
        forall|x: int|
            0 <= x < b.requests@.len() && (forall|k: int|
                0 <= k < parts.len() ==> (#[trigger] parts[k]).batch_index != x) ==> (
            #[trigger] b.requests@[x]).gives.count == 0,
    ensures
        output_count_before(b, s) == outputs_given_below(ends, i),
{
    assert(entries_give(b, parts, ends)) by {
        reveal(entries_give);
    }
    assert(others_give_none(b, parts)) by {
        reveal(others_give_none);
    }
    lemma_emitting_by_name(b, parts, ends, s, i);
}

/// `lemma_kind_places` of a batch.
proof fn lemma_batch_places(c: LinkedBatchedRequests, b: Batch)
    requires
        c.parts.len() == c.numbers.len() == c.ends.len(),
        table_order(c.parts),
        batch_as(c.lineage_before, c.parts, c.numbers, c.ends, b),
        forall|i: int| 0 <= i < c.numbers.len() ==> (#[trigger] c.numbers[i]).steps.count >= 1,
    ensures
        output_count_before(b, b.requests@.len() as int) == outputs_given_below(
            c.ends,
            c.parts.len() as int,
        ),
        forall|i: int, j: int|
            0 <= i < c.parts.len() && 0 <= j < c.ends[i].gives.count ==> output_place(
                SubmittedAs::Tokens(b),
                outputs_given_below(c.ends, i) + j,
                StepId(#[trigger] c.out_of(i, j) as nat),
            ),
{
    hide(kind_matches_links);
    reveal(batch_as);
    let n = c.parts.len() as int;
    assert forall|k: int| 0 <= k < n implies (#[trigger] c.parts[k]).batch_index < b.requests@.len()
        && b.requests@[c.parts[k].batch_index as int].gives == c.ends[k].gives by {}
    lemma_emitting(b, c.parts, c.ends, b.requests@.len() as int, n);
    assert forall|i: int, j: int| 0 <= i < n && 0 <= j < c.ends[i].gives.count implies output_place(
        SubmittedAs::Tokens(b),
        outputs_given_below(c.ends, i) + j,
        StepId(#[trigger] c.out_of(i, j) as nat),
    ) by {
        let s = c.parts[i].batch_index as int;
        assert forall|k: int| 0 <= k < i implies (#[trigger] c.parts[k]).batch_index < s by {
            assert(c.parts[k].batch_index < c.parts[i].batch_index);
        }
        assert forall|k: int| i <= k < n implies (#[trigger] c.parts[k]).batch_index >= s by {
            if i < k {
                assert(c.parts[i].batch_index < c.parts[k].batch_index);
            }
        }
        lemma_emitting(b, c.parts, c.ends, s, i);
        // The output, as `output_place` names it.
        b.requests@[s].lemma_gives();
        let kind = SubmittedAs::Tokens(b);
        let e = StepId(c.out_of(i, j) as nat);
        assert(gives(kind->Tokens_0, s, j) && output_count_before(b, s) + j == outputs_given_below(
            c.ends,
            i,
        ) + j && e == output_step(b, s, j));
        assert(output_place(kind, outputs_given_below(c.ends, i) + j, e));
    }
}

/// The record names the outputs of its batched requests, in their order and in the order of each
/// one's steps, and no other.
proof fn lemma_kind_places(c: LinkedBatchedRequests)
    requires
        c.linked(),
    ensures
        outputs_of(c.kind) == outputs_given_below(c.ends, c.parts.len() as int),
        forall|i: int, j: int|
            0 <= i < c.parts.len() && 0 <= j < c.ends[i].gives.count ==> output_place(
                c.kind,
                outputs_given_below(c.ends, i) + j,
                StepId(#[trigger] c.out_of(i, j) as nat),
            ),
{
    hide(in_turn);
    c.lemma_rows_end();
    c.lemma_lens();
    assert(c.parts.len() > 0 && table_order(c.parts) && kind_emits(
        c.lineage_before,
        c.parts,
        c.numbers,
        c.ends,
        c.kind,
    )) by {
        reveal(LinkedBatchedRequests::linked);
    }
    assert forall|i: int| 0 <= i < c.numbers.len() implies (#[trigger] c.numbers[i]).steps.count
        >= 1 by {
        assert(c.batched_request_at_end(i));
    }
    reveal(kind_emits);
    match c.kind {
        SubmittedAs::Tokens(b) => {
            lemma_batch_places(c, b);
        },
        SubmittedAs::OneRequest { last_step, .. } => {
            assert(c.numbers[0].steps.first == c.lineage_before.step_graph().steps.len()) by {
                reveal(LinkedBatchedRequests::linked);
                reveal(in_turn);
            }
            lemma_one_rows(c.lineage_before, c.parts[0].link);
            assert(outputs_given_below(c.ends, 1) == outputs_given_below(c.ends, 0)
                + c.ends[0].gives.count);
            assert(outputs_given_below(c.ends, 0) == 0);
            assert(c.batched_request_at_end(0));
            // A record of one request runs a link of its whole input, which names no output, or one
            // step that goes on.
            assert(link_ready(c.lineage_before, c.parts[0].link)) by {
                reveal(LinkedBatchedRequests::linked);
            }
            c.lineage_before.lemma_one_output(c.parts[0].link);
        },
        _ => {},
    }
}

/// The request record of all steps is the lineage's: a first output step in the one is one in the
/// other.
pub(super) proof fn lemma_record_below_all(d: Lineage, lk: LinksV, q: ReqId)
    requires
        d.inv(),
        request_table::has_first(d.requests(), d.step_graph(), lk, q),
        d.requests().reqs.contains_key(q),
    ensures
        request_table::has_first(
            record_below(d.requests(), d.step_graph().steps.len()),
            d.step_graph(),
            lk,
            q,
        ),
{
    let (t, n) = (d.requests(), d.step_graph().steps.len());
    let tn = record_below(t, n);
    d.lemma_lines();
    reveal(step_owners_ok);
    assert(last_ok(t, q));
    assert(tn.steps =~= t.steps);
    let x = t.reqs[q].last->0;
    let f = choose|f: StepId| #[trigger] first_out_ok(t, d.step_graph(), lk, q, x, f);
    assert(tn.reqs[q].last == Some(x));
    assert(first_out_ok(tn, d.step_graph(), lk, q, x, f));
}

/// A batched request with an output is counted.
pub(super) proof fn lemma_emit_count(
    r: GhostResumptions,
    xs: Seq<BatchedRequestNumbers>,
    ends: Seq<BatchedRequestEnds>,
    n: int,
    i: int,
)
    requires
        0 <= i < n,
        ends[i].gives.count > 0,
    ensures
        emit_reqs(r, xs, ends, n).count(client(r, xs[i].steps.req)) > 0,
    decreases n,
{
    let q = client(r, xs[i].steps.req);
    lemma_more_count(
        emit_reqs(r, xs, ends, n - 1),
        client(r, xs[n - 1].steps.req),
        ends[n - 1].gives.count as nat,
        q,
    );
    if i < n - 1 {
        lemma_emit_count(r, xs, ends, n - 1, i);
    }
}

/// How often `p` is in `more_of(m, q, k)`.
pub(super) proof fn lemma_more_count(m: Multiset<ReqId>, q: ReqId, k: nat, p: ReqId)
    ensures
        more_of(m, q, k).count(p) == m.count(p) + if p == q {
            k
        } else {
            0
        },
    decreases k,
{
    broadcast use vstd::multiset::group_multiset_axioms;

    if k > 0 {
        lemma_more_count(m, q, (k - 1) as nat, p);
    }
}

/// **What `notes_of` asks of the links**, from what `resolve`, `ends_of` and
/// `record_batched_requests` answer. `a`: the engine before the links, `b`: after.
pub(in crate::execution_state) proof fn lemma_batched_requests_linked<O: OpList, R: StepRule<O>>(
    a: EngineHandle<O, R>,
    b: EngineHandle<O, R>,
    x: ResolvedBatchedRequests,
    c: LinkedBatchedRequests,
)
    requires
        a.inv() && b.inv() && links_of(a.steps().schema(), c.rule_links),
        c.lineage_before == a.steps() && c.lineage_after == b.steps() && c.numbers == x.requests@,
        c.parts.len() > 0 && ready(a, c.parts, x) && table_order(c.parts) && c.ends.len()
            == c.parts.len(),
        linked_in_turn(c.lineage_before, record_links(c.parts), c.lineage_after, c.added_steps),
        c.added_steps@.len() == c.parts.len(),
        forall|i: int|
            0 <= i < c.parts.len() ==> (#[trigger] c.added_steps@[i]).len() >= 1 && steps_are(
                c.lineage_after,
                c.added_steps@[i].last(),
                x.requests@[i].steps,
            ),
        forall|i: int|
            0 <= i < c.parts.len() ==> stages_match_link(
                c.lineage_before,
                (#[trigger] c.parts[i]).link,
                c.rule_links,
                c.ends[i],
            ),
        forall|i: int|
            0 <= i < c.parts.len() ==> outputs_marked(
                c.lineage_before,
                (#[trigger] c.parts[i]).link,
                c.ends[i].gives,
            ),
        kind_emits(c.lineage_before, c.parts, c.numbers, c.ends, c.kind) && first_outputs_all_noted(
            c.lineage_before,
            (c.rule_links, c.runs),
            c.numbers,
            c.ends,
            c.first_output_steps,
        ),
        later_batched_requests(c.runs, c.parts, c.numbers, c.ends),
    ensures
        c.linked(),
{
    a.lemma_steps();
    b.lemma_steps();
    reveal(LinkedBatchedRequests::linked);
}

} // verus!
