//! **An answer in segments**: what `client_output_valid` says of a request that was set aside and
//! run anew, and that it says of any other what one chain says
//! (`lemma_client_output_from_one_chain`).
//!
//! A later run takes in the tokens that the client has, each as the client got it, and gives the
//! ones after them. So each token of the answer was given by one step of one run, on the prompt and
//! the tokens before it.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_imports, reason = "proofs: plain cargo erases what reads them")
)]
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::optimized_graph;
use coral_spec::model::graph::{StepId, ValueId};
#[cfg(verus_keep_ghost)]
use coral_spec::model::explanation::{answer_by, first_of, was_answered};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::response::{
    clean_outputs, giving_steps, one_client, reference_of, segment_of, steps_to,
    client_output_from_segments,
};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::one_word_place;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::{
    output_chain_reads_own_only, output_chain_valid_from, chain_ok, gave, given_before,
    token_came_from_host, goes_on, later_run, resumption_ids_unique_and_fresh, put_out_unread,
    rule_run, request_id_of_attempt, runs_after, segment_ok, segments_ok, client_output_valid,
    output_tokens_in_order,
};
#[cfg(verus_keep_ghost)]
use coral_spec::claim::release_claim;
use coral_spec::execution::session::{ClaimRule, SessionTrace};
use coral_spec::serving::session::{ItemV, Segment, ClientOutput};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{feed_parent, read_path};
use coral_spec::serving::request::{ReqId, Served};
use coral_spec::model::value::TensorDataV;
use vstd::prelude::*;

verus! {

/// **The chain of one run of a request's text**: the run's number, its steps, the outputs that they
/// stand for, and how many of these an earlier run gave.
pub ghost struct RunChain {
    /// The number of the run in the table.
    pub q: ReqId,
    /// Its steps.
    pub steps: Seq<StepId>,
    /// The outputs, one for each step.
    pub outs: Seq<TensorDataV>,
    /// So many of them were given before.
    pub from: nat,
}

impl RunChain {
    /// It is one, in the run `w` of `rule`.
    // verus-lint: allow(no-new-open-spec-theorems): the core's own sentence, over the four together
    pub open spec fn right(self, w: Served, rule: ClaimRule) -> bool {
        output_chain_valid_from(w, rule.links, rule.valid, self.q, self.steps, self.outs, self.from)
    }
}

/// A chain of which no output was given before is a chain in the sense of `chain_ok`.
pub proof fn lemma_chain_from_first(
    w: Served,
    rule: ClaimRule,
    q: ReqId,
    c: Seq<StepId>,
    outs: Seq<TensorDataV>,
)
    ensures
        output_chain_valid_from(w, rule.links, rule.valid, q, c, outs, 0) == chain_ok(
            w,
            rule.links,
            rule.valid,
            q,
            c,
            outs,
        ),
{
    reveal(output_chain_valid_from);
    reveal(chain_ok);
    assert(put_out_unread(w, rule.links, c, 0)) by {
        reveal(put_out_unread);
    }
}

/// Without a later run there is one segment, and it is one chain of the request's own.
pub proof fn lemma_one_segment(
    w: Served,
    rule: ClaimRule,
    q: ReqId,
    segs: Seq<Segment>,
    outs: Seq<TensorDataV>,
)
    requires
        segments_ok(w, rule, q, Seq::empty(), segs, outs),
    ensures
        segs.len() == 1,
        chain_ok(w, rule.links, rule.valid, q, segs[0].steps, outs) && output_chain_reads_own_only(
            w,
            rule.links,
            q,
            segs[0].steps,
        ),
{
    reveal(segments_ok);
    reveal(segment_ok);
    assert(segment_ok(w, rule, q, Seq::empty(), segs, outs, 0));
    if segs.len() > 1 {
        assert(segment_ok(w, rule, q, Seq::empty(), segs, outs, 1));
        assert(segs[0].run < segs[1].run);
    }
    assert(outs.take(outs.len() as int) =~= outs);
    lemma_chain_from_first(w, rule, q, segs[0].steps, outs);
}

/// **For a request that was never set aside the claim says what it says of one chain**: the tokens
/// that its client was given are tokens of the outputs of one chain of its own steps, cut as the
/// rule says, and that chain reads from outside itself only what `output_chain_reads_own_only` lets
/// it.
pub proof fn lemma_client_output_from_one_chain(
    w: Served,
    rule: ClaimRule,
    q: ReqId,
    x: ClientOutput,
)
    ensures
        client_output_valid(w, rule, Seq::empty(), q, x) <==> (x.chunks.len() > 0 || x.done
            ==> w.m.contains_key(q) && exists|c: Seq<StepId>, outs: Seq<TensorDataV>| #[trigger]
            chain_ok(w, rule.links, rule.valid, q, c, outs) && output_chain_reads_own_only(
                w,
                rule.links,
                q,
                c,
            ) && output_tokens_in_order(x, outs) && (rule.cut)(w.m[q].input, x, outs)),
{
    reveal(client_output_valid);
    if x.chunks.len() > 0 || x.done {
        if client_output_valid(w, rule, Seq::empty(), q, x) {
            let (segs, outs) = choose|segs: Seq<Segment>, outs: Seq<TensorDataV>| #[trigger]
                segments_ok(w, rule, q, Seq::empty(), segs, outs) && output_tokens_in_order(x, outs)
                    && (rule.cut)(w.m[q].input, x, outs);
            lemma_one_segment(w, rule, q, segs, outs);
        }
        if w.m.contains_key(q) && exists|c: Seq<StepId>, outs: Seq<TensorDataV>| #[trigger]
            chain_ok(w, rule.links, rule.valid, q, c, outs) && output_chain_reads_own_only(
                w,
                rule.links,
                q,
                c,
            ) && output_tokens_in_order(x, outs) && (rule.cut)(w.m[q].input, x, outs) {
            let (c, outs) = choose|c: Seq<StepId>, outs: Seq<TensorDataV>| #[trigger]
                chain_ok(w, rule.links, rule.valid, q, c, outs) && output_chain_reads_own_only(
                    w,
                    rule.links,
                    q,
                    c,
                ) && output_tokens_in_order(x, outs) && (rule.cut)(w.m[q].input, x, outs);
            let segs = lemma_segment_of_chain(w, rule, q, c, outs);
            assert(segments_ok(w, rule, q, Seq::empty(), segs, outs));
        }
    }
}

/// One chain of a request's own steps is an answer in one segment.
pub proof fn lemma_segment_of_chain(
    w: Served,
    rule: ClaimRule,
    q: ReqId,
    c: Seq<StepId>,
    outs: Seq<TensorDataV>,
) -> (segs: Seq<Segment>)
    requires
        w.m.contains_key(q) && chain_ok(w, rule.links, rule.valid, q, c, outs)
            && output_chain_reads_own_only(w, rule.links, q, c),
    ensures
        segments_ok(w, rule, q, Seq::empty(), segs, outs) && segs == seq![
            Segment { run: 0, steps: c },
        ],
{
    let segs = seq![Segment { run: 0, steps: c }];
    assert(c.len() == outs.len()) by {
        reveal(chain_ok);
    }
    assert(outs.take(outs.len() as int) =~= outs);
    lemma_chain_from_first(w, rule, q, c, outs);
    assert(segment_ok(w, rule, q, Seq::empty(), segs, outs, 0)) by {
        reveal(segment_ok);
    }
    reveal(segments_ok);
    segs
}

/// What was emitted to the client of a request that was never set aside is of one chain.
pub proof fn lemma_client_output_chain(w: Served, rule: ClaimRule, q: ReqId, x: ClientOutput) -> (r:
    (Seq<StepId>, Seq<TensorDataV>))
    requires
        client_output_valid(w, rule, Seq::empty(), q, x) && (x.chunks.len() > 0 || x.done),
    ensures
        w.m.contains_key(q) && chain_ok(w, rule.links, rule.valid, q, r.0, r.1)
            && output_chain_reads_own_only(w, rule.links, q, r.0),
        output_tokens_in_order(x, r.1) && (rule.cut)(w.m[q].input, x, r.1),
{
    lemma_client_output_from_one_chain(w, rule, q, x);
    choose|c: Seq<StepId>, outs: Seq<TensorDataV>| #[trigger]
        chain_ok(w, rule.links, rule.valid, q, c, outs) && output_chain_reads_own_only(
            w,
            rule.links,
            q,
            c,
        ) && output_tokens_in_order(x, outs) && (rule.cut)(w.m[q].input, x, outs)
}

/// **For a request that was never set aside `one_client` says what it says of one chain**: the
/// steps that gave its outputs are that chain, and an output is clean where it is clean there. That
/// there is one place where steps take a token on the device it says in the same words.
pub proof fn lemma_client_in_one(t: SessionTrace, w: Served, q: ReqId, items: Seq<ItemV>)
    requires
        runs_after(t, q).len() == 0,
    ensures
        ({
            let k = t.asked[q].rule.0 as int;
            let (rule, c) = (t.opened.rules[k], rule_run(t, w, k));
            one_client(t, w, q, items) <==> one_word_place(t.opened) && first_of(
                items,
                t.client_outputs[q],
            ) && (was_answered(items) ==> exists|s: Seq<StepId>, y: Seq<TensorDataV>| #[trigger]
                client_output_from_one_chain(c, rule, q, t.client_outputs[q], s, y) && answer_by(
                    reference_of(t.opened),
                    rule,
                    t.asked[q],
                    items,
                    y,
                    clean_outputs(c, rule.links, s),
                ))
        }),
{
    let k = t.asked[q].rule.0 as int;
    let (rule, c, x) = (t.opened.rules[k], rule_run(t, w, k), t.client_outputs[q]);
    let again = runs_after(t, q);
    assert(again =~= Seq::<ReqId>::empty());
    reveal(one_client);
    reveal(client_output_from_segments);
    let m = reference_of(t.opened);
    if one_client(t, w, q, items) && was_answered(items) {
        let (segs, y) = choose|segs: Seq<Segment>, y: Seq<TensorDataV>| #[trigger]
            client_output_from_segments(c, rule, again, q, x, segs, y) && answer_by(
                m,
                rule,
                t.asked[q],
                items,
                y,
                clean_outputs(c, rule.links, giving_steps(segs)),
            );
        lemma_one_segment(c, rule, q, segs, y);
        lemma_gives_one(segs);
        assert(client_output_from_one_chain(c, rule, q, x, segs[0].steps, y));
    }
    if was_answered(items) && exists|s: Seq<StepId>, y: Seq<TensorDataV>| #[trigger]
        client_output_from_one_chain(c, rule, q, x, s, y) && answer_by(
            m,
            rule,
            t.asked[q],
            items,
            y,
            clean_outputs(c, rule.links, s),
        ) {
        let (s, y) = choose|s: Seq<StepId>, y: Seq<TensorDataV>| #[trigger]
            client_output_from_one_chain(c, rule, q, x, s, y) && answer_by(
                m,
                rule,
                t.asked[q],
                items,
                y,
                clean_outputs(c, rule.links, s),
            );
        let segs = lemma_segment_of_chain(c, rule, q, s, y);
        lemma_gives_one(segs);
        assert(client_output_from_segments(c, rule, again, q, x, segs, y));
    }
}

/// What was emitted to the client of `q` are the outputs `y` of its steps `s`, one chain.
// verus-lint: allow(no-new-open-spec-theorems): what `client_output_from_segments` says of a request that was never set aside, written out
pub open spec fn client_output_from_one_chain(
    w: Served,
    rule: ClaimRule,
    q: ReqId,
    x: ClientOutput,
    s: Seq<StepId>,
    y: Seq<TensorDataV>,
) -> bool {
    &&& w.m.contains_key(q) && chain_ok(w, rule.links, rule.valid, q, s, y)
        && output_chain_reads_own_only(w, rule.links, q, s)
    &&& output_tokens_in_order(x, y) && (rule.cut)(w.m[q].input, x, y)
}

/// One segment's steps gave its outputs, and output `i` stands on the first `i + 1` of them.
proof fn lemma_gives_one(segs: Seq<Segment>)
    requires
        segs.len() == 1,
    ensures
        giving_steps(segs) == segs[0].steps,
        forall|i: nat|
            i < segs[0].steps.len() ==> #[trigger] steps_to(segs, i) == segs[0].steps.take(
                i as int + 1,
            ),
{
    assert(giving_steps(segs) =~= segs[0].steps);
}

/// **The segment that gave output `i`** has it after those that were given before.
pub proof fn lemma_segment_at(
    w: Served,
    rule: ClaimRule,
    q: ReqId,
    again: Seq<ReqId>,
    segs: Seq<Segment>,
    outs: Seq<TensorDataV>,
    i: nat,
) -> (k: int)
    requires
        segments_ok(w, rule, q, again, segs, outs) && i < outs.len(),
    ensures
        k == segment_of(segs, i) && 0 <= k < segs.len() && segment_ok(
            w,
            rule,
            q,
            again,
            segs,
            outs,
            k,
        ),
        given_before(segs, k) <= i < segs[k].steps.len() <= outs.len(),
        giving_steps(segs).len() == outs.len() && giving_steps(segs)[i as int]
            == segs[k].steps[i as int],
        steps_to(segs, i) == segs[k].steps.take(i as int + 1),
{
    reveal(segments_ok);
    lemma_segment_of(segs, i);
    let k = segment_of(segs, i);
    assert(segment_ok(w, rule, q, again, segs, outs, k));
    assert(segs[k].steps.len() <= outs.len()) by {
        reveal(segment_ok);
    }
    k
}

/// Where that is, by the lengths alone.
proof fn lemma_segment_of(segs: Seq<Segment>, i: nat)
    requires
        segs.len() > 0 && i < segs.last().steps.len(),
    ensures
        0 <= segment_of(segs, i) < segs.len() && given_before(segs, segment_of(segs, i)) <= i
            < segs[segment_of(segs, i)].steps.len(),
    decreases segs.len(),
{
    if segs.len() >= 2 && i < segs[segs.len() - 2].steps.len() {
        let few = segs.drop_last();
        assert(few.last() == segs[segs.len() - 2]);
        lemma_segment_of(few, i);
    }
}

/// The run that gave output `i`, and its chain.
pub proof fn lemma_given_at(
    w: Served,
    rule: ClaimRule,
    q: ReqId,
    again: Seq<ReqId>,
    segs: Seq<Segment>,
    outs: Seq<TensorDataV>,
    i: nat,
) -> (p: ReqId)
    requires
        segments_ok(w, rule, q, again, segs, outs) && i < outs.len(),
    ensures
        p == request_id_of_attempt(q, again, segs[segment_of(segs, i)].run) && w.m.contains_key(p)
            && w.m[p].own.contains(giving_steps(segs)[i as int]),
        gave(w, rule.links, giving_steps(segs)[i as int], outs[i as int]) && rule.valid.contains(
            outs[i as int],
        ),
        giving_steps(segs).len() == outs.len(),
{
    let k = lemma_segment_at(w, rule, q, again, segs, outs, i);
    let p = request_id_of_attempt(q, again, segs[k].run);
    reveal(segment_ok);
    reveal(output_chain_valid_from);
    reveal(chain_ok);
    let ys = outs.take(segs[k].steps.len() as int);
    assert(ys[i as int] == outs[i as int]);
    assert(w.m[p].own.contains(segs[k].steps[i as int]));
    p
}

// ---------------------------------------------------------------- Controls
/// Control: **a later run took in another token than the output at its place**: one is left out,
/// one is put in, or two changed places. In each case some step was fed something else than the
/// output before it. That each output before a break is one that was emitted to the client is the
/// rule's cut to say, of all outputs of the answer (`control_cut_of_a_part`): a token rule emits as
/// many tokens as there are outputs.
proof fn control_other_word_before(w: Served, rule: ClaimRule, run: RunChain, i: int)
    requires
        0 < i < run.steps.len() && rule.links.fed && feed_parent(
            w.r.step_graph,
            rule.links,
            run.steps[i],
        ) is None,
        TensorDataV::meaning(run.outs[i - 1], w.sem.codecs) != Some(
            w.r.ingress[ValueId { step: run.steps[i], node: rule.links.input_node }],
        ),
    ensures
        !run.right(w, rule),
{
    reveal(output_chain_valid_from);
    reveal(chain_ok);
    if run.right(w, rule) {
        assert(goes_on(w, rule.links, run.steps[i], run.steps[i - 1], run.outs[i - 1]));
    }
}

/// Control: **a later run took an emitted token on the GPU, from its own step before**, and not
/// from the host: that is what it put out itself there, and need not be the token that the client
/// has.
proof fn control_output_word_from_the_gpu(w: Served, rule: ClaimRule, run: RunChain, i: int)
    requires
        0 < i <= run.from && i < run.steps.len() && feed_parent(
            w.r.step_graph,
            rule.links,
            run.steps[i],
        ) is Some,
    ensures
        !run.right(w, rule),
{
    reveal(output_chain_valid_from);
    reveal(chain_ok);
    if run.right(w, rule) {
        assert(token_came_from_host(w, rule.links, run.steps[i]));
    }
}

/// Control: **a new token was computed from what the later run put out at the place of a token
/// already emitted to the client**, and not from the token that the client has there: value `m` of
/// a path of reads that starts at output `at.0` is the output at `at.1`.
proof fn control_put_out_read(
    w: Served,
    rule: ClaimRule,
    run: RunChain,
    p: Seq<ValueId>,
    m: int,
    at: (int, int),
)
    requires
        read_path(optimized_graph(w.d), w.r.step_graph, p) && 0 <= m < p.len() && 0 <= at.1
            < run.from <= at.0 < run.steps.len(),
        p[0] == (ValueId { step: run.steps[at.0], node: rule.links.output }) && p[m] == (ValueId {
            step: run.steps[at.1],
            node: rule.links.output,
        }),
    ensures
        !run.right(w, rule),
{
    // Said of any run, and not of `run`: a step of `run` that is named here leads the solver to the
    // one before it, and so on without an end when the clause is gone.
    assert forall|x: RunChain| x.from > 0 && #[trigger] x.right(w, rule) implies put_out_unread(
        w,
        rule.links,
        x.steps,
        x.from,
    ) by {
        reveal(output_chain_valid_from);
    }
    if run.right(w, rule) {
        assert(p[m] != (ValueId { step: run.steps[at.1], node: rule.links.output })) by {
            reveal(put_out_unread);
        }
    }
}

/// Control: **an answer has a segment that the invocation does not have**: more segments than one
/// and the later runs that the trace names.
proof fn control_segment_nobody_ran(
    w: Served,
    rule: ClaimRule,
    q: ReqId,
    again: Seq<ReqId>,
    segs: Seq<Segment>,
    outs: Seq<TensorDataV>,
)
    requires
        segs.len() > again.len() + 1,
    ensures
        !segments_ok(w, rule, q, again, segs, outs),
{
    if segments_ok(w, rule, q, again, segs, outs) {
        lemma_runs_rise(w, rule, q, again, segs, outs, segs.len() - 1);
        reveal(segments_ok);
        reveal(segment_ok);
        assert(segment_ok(w, rule, q, again, segs, outs, segs.len() - 1));
    }
}

/// Segment `k` is of run `k` or a later one.
proof fn lemma_runs_rise(
    w: Served,
    rule: ClaimRule,
    q: ReqId,
    again: Seq<ReqId>,
    segs: Seq<Segment>,
    outs: Seq<TensorDataV>,
    k: int,
)
    requires
        segments_ok(w, rule, q, again, segs, outs) && 0 <= k < segs.len(),
    ensures
        segs[k].run >= k,
    decreases k,
{
    reveal(segments_ok);
    if k > 0 {
        lemma_runs_rise(w, rule, q, again, segs, outs, k - 1);
        assert(segs[k - 1].run < segs[k].run);
    }
}

/// Control: **a later run draws with another seed**, or answers another prompt: it is no run of the
/// same text, so a token that it gave has no place in the answer.
proof fn control_other_seed(
    w: Served,
    rule: ClaimRule,
    q: ReqId,
    again: Seq<ReqId>,
    segs: Seq<Segment>,
    outs: Seq<TensorDataV>,
    k: int,
)
    requires
        0 <= k < segs.len(),
        ({
            let p = request_id_of_attempt(q, again, segs[k].run);
            w.m[p].resolved_seed != w.m[q].resolved_seed || w.m[p].input != w.m[q].input
        }),
    ensures
        !segments_ok(w, rule, q, again, segs, outs),
{
    reveal(segments_ok);
    reveal(segment_ok);
    if segments_ok(w, rule, q, again, segs, outs) {
        assert(segment_ok(w, rule, q, again, segs, outs, k));
    }
}

/// Control: **the end was read off the last segment alone**: a budget that begins anew, or a stop
/// string whose first half an earlier run gave. The rule's cut is asked of all outputs of the
/// answer.
proof fn control_cut_of_a_part(
    w: Served,
    rule: ClaimRule,
    again: Seq<ReqId>,
    q: ReqId,
    x: ClientOutput,
)
    requires
        x.chunks.len() > 0 || x.done,
        forall|segs: Seq<Segment>, outs: Seq<TensorDataV>| #[trigger]
            segments_ok(w, rule, q, again, segs, outs) && output_tokens_in_order(x, outs) ==> !(
            rule.cut)(w.m[q].input, x, outs),
    ensures
        !client_output_valid(w, rule, again, q, x),
{
    reveal(client_output_valid);
}

/// Control: **a client asked by the number of a later run**, or one number is a later run of two
/// requests: the tokens of one could be emitted to the other.
proof fn control_number_of_two(t: SessionTrace, a: ReqId, k: int, b: ReqId, j: int, q: ReqId)
    requires
        later_run(t, a, k, q) && (t.asked.contains_key(q) || later_run(t, b, j, q) && a != b),
    ensures
        !resumption_ids_unique_and_fresh(t) && !release_claim(t),
{
    reveal(resumption_ids_unique_and_fresh);
    reveal(release_claim);
}

} // verus!
