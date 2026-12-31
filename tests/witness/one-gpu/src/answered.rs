//! **The theorem of one client says something of a real session** (`the_answer_is_explained`). The
//! core's `theorem_one_client` speaks of the outputs that are clean in a run, on the claim, its two
//! conditions and what verified startup found of the graph (`graph_fits`). If those could not hold
//! together, or if no output were clean, it would say nothing. Here is the session of `claimed`:
//! all of it holds, its client read two words and the end, and every output of its answer is clean.
//! So each of the two words is explained by the graph that the server runs, a rewrite of the
//! reference model, on this request alone; in exact arithmetic the two graphs have the same values.
//!
//! What `claimed` leaves open this leaves open too: the run is written down and not observed on a
//! GPU, and that a session gets there is a test (`reached::one_reaches`).
#[cfg(verus_keep_ghost)]
use {
    super::claimed::*,
    super::deploy::one_d,
    super::linked::{OneOps, OneRule},
    super::opens::{startup_is, Opens},
    super::reached::One,
    super::together::parts_hold,
    coral_runtime_execution::session::{
        control::{Stream, PageReusePolicy},
        premises::lemma_graph_opened,
    },
    coral_runtime_session::execution_state::{
        built_of::parts_of,
        session_gate::{claim_right, read_right},
    },
    coral_runtime_plugin::plugin::{
        backend::Backend,
        checkpoint::CheckpointFormat,
        serving::{
            gate::Gate,
            seal::rule_served,
            stream::{names_of, TokenReader},
        },
    },
    coral_plan_ir::served_rewrite::{
        lemma_reference_rewritten, library_of, model_of, rewriting_of,
    },
    coral_theorems::serving::by_model::theorem_session_by_model,
    coral_theorems::serving::response_semantics::{
        coral_semantics, events_of, lemma_allowed_by_iff, lemma_answer_by_all_indices,
        lemma_answer_iff,
    },
    coral_theorems::serving::response::join::theorem_one_client,
    coral_spec::model::explanation::{answer_by, answer_explained, first_of, was_answered},
    coral_spec::model::graph::{StepId, ValueId},
    coral_spec::serving::response::{
        clean_outputs, client_output_from_segments, giving_steps, graph_fits, one_client,
        outputs_untainted, reference_of,
    },
    coral_spec::claim::*,
    coral_spec::execution::session::*,
    coral_spec::serving::session::*,
    coral_spec::serving::request::{ChunkV, ReqId, ReqInput, Served},
    coral_spec::execution::run::*,
    coral_spec::serving::response_semantics::{allowed_by, answer_allowed, AnswerRead},
    coral_spec::serving::by_model::{
        answer_untainted, answers_by_model, rewritten, session_by_model, ReferenceModel, Rewriting,
    },
    coral_spec::model::value::TensorDataV,
};
use vstd::prelude::*;

verus! {

/// **The answer of request `q`, whose client read `items`, is explained whole**: there are outputs,
/// two at least, that the items are the words of; each is clean in the run; and each that is clean
/// is explained by the graph that the server runs, a rewrite of the reference model (`answer_by`).
pub open spec fn answered(t: SessionTrace, w: Served, q: ReqId, items: Seq<ItemV>) -> bool {
    let k = t.asked[q].rule.0 as int;
    let rule = t.opened.rules[k];
    let c = rule_run(t, w, k);
    exists|segs: Seq<Segment>, y: Seq<TensorDataV>| #[trigger]
        client_output_from_segments(c, rule, runs_after(t, q), q, t.client_outputs[q], segs, y)
            && y.len() >= 2 && (forall|i: nat|
            i < y.len() ==> #[trigger] clean_outputs(c, rule.links, giving_steps(segs)).contains(i))
            && answer_by(
            reference_of(t.opened),
            rule,
            t.asked[q],
            items,
            y,
            clean_outputs(c, rule.links, giving_steps(segs)),
        )
}

/// **The first two outputs of the answer of request `q` are in the set of those that are clean**,
/// by name: so what `answered` says of the clean ones is said of both words, and an empty set could
/// not pass.
pub open spec fn both_clean(t: SessionTrace, w: Served, q: ReqId) -> bool {
    let k = t.asked[q].rule.0 as int;
    let rule = t.opened.rules[k];
    let c = rule_run(t, w, k);
    exists|segs: Seq<Segment>, y: Seq<TensorDataV>| #[trigger]
        client_output_from_segments(c, rule, runs_after(t, q), q, t.client_outputs[q], segs, y)
            && y.len() >= 2 && clean_outputs(c, rule.links, giving_steps(segs)).contains(0nat)
            && clean_outputs(c, rule.links, giving_steps(segs)).contains(1nat)
}

/// **The answer to request `q`, each output of it explained**: there exists a logical output
/// sequence `y` (at least two outputs) for which `answer_by` holds over `ISet::full()` and
/// `allowed_by` holds under `coral_semantics`, covering the entire `y` without truncating `y` or
/// assuming `cut` is prefix-closed.
pub open spec fn answered_and_all_explained(t: SessionTrace, q: ReqId, items: Seq<ItemV>) -> bool {
    let k = t.asked[q].rule.0 as int;
    let rule = t.opened.rules[k];
    exists|y: Seq<TensorDataV>| #[trigger]
        y.len() >= 2 && answer_by(reference_of(t.opened), rule, t.asked[q], items, y, ISet::full())
            && allowed_by(
            coral_semantics(reference_of(t.opened), rule),
            t.asked[q],
            events_of(items),
            y,
        )
}

/// **In some run of which all holds that is assumed, the answer that `items` are the words of is
/// explained whole**, both its outputs being clean.
pub open spec fn explained_in_a_run(t: SessionTrace, q: ReqId, items: Seq<ItemV>) -> bool {
    exists|w: Served| #[trigger] answered(t, w, q, items) && both_clean(t, w, q) && claim_met(t, w)
}

/// **The client of stream `x` has its answer explained**: `x` gives the words of the gate `g`,
/// whose files, session and questions are those of the session's trace; what was read from it are
/// two words and the end, and the session's trace tells exactly these to its request; and the
/// answer that these items are the words of is explained (`explained_in_a_run`). It speaks of what
/// the client read, and not only of what the trace says that somebody was told.
pub open spec fn client_answered<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    s: One<'a, P, F, B>,
    g: Gate,
    x: Stream<u64>,
) -> bool {
    let t = s.trace(Gate::opened(&g).pins);
    &&& (TokenReader::gate(&x), TokenReader::asks(&x)) == names_of(&g) && claim_right(&g, s)
        && read_right(&x, &g, s) && read_two(TokenReader::read(&x))
    &&& explained_in_a_run(t, TokenReader::req(&x), TokenReader::read(&x))
}

// ---------------------------------------------------------------- What verified startup found of
// the graph
/// The one rule that the trace names stands in the graph as the theorem asks: verified startup's
/// checks say so, of every deployment (`lemma_graph_opened`).
proof fn lemma_rule_fits<'a, F: CheckpointFormat, B: Backend>(t: SessionTrace, o: Opens<'a, F, B>)
    requires
        startup_is(o),
        t.opened == o.says(t.opened.pins),
    ensures
        forall|k: int| #[trigger]
            t.opened.rules.contains_key(k) ==> graph_fits(t.opened.d, t.opened.rules[k].links),
{
    hide(one_d);
    reveal(rule_served);
    lemma_graph_opened::<OneOps, OneRule>(o.served().d(), o.served().pe(), o.step_rule());
}

// ---------------------------------------------------------------- The answer
/// Every output of steps `s` is clean, in a run without a fault or a miss.
proof fn lemma_every_output_clean(t: SessionTrace, w: Served, k: int, s: Seq<StepId>)
    requires
        run_of(t, w) && run_taint(w.sem, w.d, w.r) == ISet::<ValueId>::empty(),
        t.upto < w.r.invocations.len(),
    ensures
        forall|i: nat|
            i < s.len() ==> #[trigger] clean_outputs(
                rule_run(t, w, k),
                t.opened.rules[k].links,
                s,
            ).contains(i),
{
    let (x, l) = (rule_run(t, w, k), t.opened.rules[k].links);
    lemma_cut_clean(t, w);
    reveal(clean_outputs);
    assert forall|i: nat| i < s.len() implies #[trigger] clean_outputs(x, l, s).contains(i) by {
        lemma_all_clean(
            evaluation_context_of(x.sem, x.d, x.r),
            ValueId { step: s[i as int], node: l.output },
        );
    }
}

/// **The answer is explained.** Of a session that served the example's request, on verified startup
/// `o`, whose client read its two words: the theorem's premises hold together, and each output of
/// the client's answer is clean and explained, so all of the logical `y` is explained
/// (`ISet::full()`).
pub proof fn the_answer_is_explained<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    s: One<'a, P, F, B>,
    o: Opens<'a, F, B>,
    pins: PinnedFiles,
    q: ReqId,
    items: Seq<ItemV>,
) -> (w: Served)
    requires
        s.holds() && !parts_of(s).stopped && parts_hold(parts_of(s), parts_of(s).path.opened.1, o),
        release_claim(s.trace(pins)) && s.trace(pins).opened == o.says(pins),
        client_may_have_read(s.trace(pins), q, items) && read_two(items),
    ensures
        claim_met(s.trace(pins), w) && answered(s.trace(pins), w, q, items),
        both_clean(s.trace(pins), w, q),
        answered_and_all_explained(s.trace(pins), q, items),
{
    hide(one_d);
    let t = s.trace(pins);
    let w = lemma_claim_met(s, o, pins);
    reveal(claim_met);
    lemma_rule_fits(t, o);
    theorem_one_client(t, w, q, items);
    lemma_two_chunks_in_output(t, q, items);
    assert(was_answered(items)) by {
        reveal(was_answered);
        assert(items[0] is Chunk);
    }
    reveal(one_client);
    let k = t.asked[q].rule.0 as int;
    let (rule, c) = (t.opened.rules[k], rule_run(t, w, k));
    let (segs, y) = choose|segs: Seq<Segment>, y: Seq<TensorDataV>| #[trigger]
        client_output_from_segments(c, rule, runs_after(t, q), q, t.client_outputs[q], segs, y)
            && answer_by(
            reference_of(t.opened),
            rule,
            t.asked[q],
            items,
            y,
            clean_outputs(c, rule.links, giving_steps(segs)),
        );
    let st = giving_steps(segs);
    lemma_every_output_clean(t, w, k, st);
    assert(y.len() == st.len() && y.len() >= 2) by {
        reveal(client_output_from_segments);
        lemma_two_steps(t, w, q, segs, y);
    }
    let clean = clean_outputs(c, rule.links, st);
    assert(clean.contains(0nat) && clean.contains(1nat));
    lemma_answer_by_all_indices(reference_of(t.opened), rule, t.asked[q], items, y, clean);
    lemma_allowed_by_iff(reference_of(t.opened), rule, t.asked[q], items, y);
    w
}

/// What the client of `q` asked, and the items that it read, as the sentence by the model has them.
pub open spec fn answer_read(t: SessionTrace, q: ReqId, items: Seq<ItemV>) -> AnswerRead<
    ReqInput,
    ChunkV,
> {
    AnswerRead { rule: t.asked[q].rule.0 as int, request: t.asked[q], events: events_of(items) }
}

/// The model of the startup `o`, and the rewrite that its plans run.
pub open spec fn model_opened<'a, F: CheckpointFormat, B: Backend>(
    o: Opens<'a, F, B>,
    pins: PinnedFiles,
) -> (ReferenceModel, Rewriting) {
    (
        model_of(o.served().model(), o.says(pins).weights, o.says(pins).sem.codecs),
        rewriting_of(o.served().model(), o.served().raw()),
    )
}

/// **This answer is one of the model, and the sentence by the model says something of it**: the
/// client's two words and its end are an untainted answer of a run that is there
/// (`answer_untainted`), so of one client's answer it is proved, and not of an empty set, that the
/// served rewrite of the model allows it.
pub proof fn the_answer_is_the_models<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    s: One<'a, P, F, B>,
    o: Opens<'a, F, B>,
    pins: PinnedFiles,
    q: ReqId,
    items: Seq<ItemV>,
) -> (w: Served)
    requires
        s.holds() && !parts_of(s).stopped && parts_hold(parts_of(s), parts_of(s).path.opened.1, o),
        release_claim(s.trace(pins)) && s.trace(pins).opened == o.says(pins),
        client_may_have_read(s.trace(pins), q, items) && read_two(items),
    ensures
        ({
            let (t, (m, x)) = (s.trace(pins), model_opened(o, pins));
            let answers = IMap::<ReqId, AnswerRead<ReqInput, ChunkV>>::empty().insert(
                q,
                answer_read(t, q, items),
            );
            &&& run_of(t, w) && answer_untainted(t, w, q, answers[q])
            &&& session_by_model(t, m, library_of::<OneOps>(), ISet::<Rewriting>::empty().insert(x))
            &&& answers_by_model(
                m,
                library_of::<OneOps>(),
                t.opened.rules,
                ISet::<Rewriting>::empty().insert(x),
                answers,
            )
        }),
{
    hide(one_d);
    let (t, (m, x), lib) = (s.trace(pins), model_opened(o, pins), library_of::<OneOps>());
    let only = ISet::<Rewriting>::empty().insert(x);
    let a = answer_read(t, q, items);
    let answers = IMap::<ReqId, AnswerRead<ReqInput, ChunkV>>::empty().insert(q, a);
    let w = lemma_claim_met(s, o, pins);
    reveal(claim_met);
    lemma_rule_fits(t, o);
    let (k, v) = (t.asked[q].rule.0 as int, o.served());
    let (rule, c) = (t.opened.rules[k], rule_run(t, w, k));
    lemma_two_chunks_in_output(t, q, items);
    assert(answer_untainted(t, w, q, a)) by {
        assert forall|segs: Seq<Segment>, y: Seq<TensorDataV>| #[trigger]
            client_output_from_segments(
                c,
                rule,
                runs_after(t, q),
                q,
                t.client_outputs[q],
                segs,
                y,
            ) implies outputs_untainted(c, rule.links, segs, y) by {
            reveal(client_output_from_segments);
            lemma_two_steps(t, w, q, segs, y);
            lemma_every_output_clean(t, w, k, giving_steps(segs));
            reveal(outputs_untainted);
        }
        reveal(answer_untainted);
        assert(events_of(items) == a.events);
    }
    lemma_reference_rewritten::<OneOps>(
        v.model(),
        v.raw(),
        v.pe().policy,
        t.opened.weights,
        t.opened.sem.codecs,
    );
    assert(reference_of(t.opened) == rewritten(m, lib, x));
    theorem_session_by_model(t, m, lib, x, only);
    assert(answers_by_model(m, lib, t.opened.rules, only, answers)) by {
        reveal(session_by_model);
        assert(forall|r: ReqId| #[trigger] answers.contains_key(r) ==> r == q);
    }
    w
}

/// What the session claims by its gate: the release claim of its trace, which is of what the gate
/// was opened from.
proof fn lemma_claimed_by<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    s: One<'a, P, F, B>,
    g: Gate,
)
    requires
        claim_right(&g, s),
    ensures
        release_claim(s.trace(Gate::opened(&g).pins)) && s.trace(Gate::opened(&g).pins).opened
            == Gate::opened(&g),
{
    reveal(claim_right);
}

/// What was read from a stream of the gate is what the session's trace tells to its request.
proof fn lemma_read_is_client_output<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    s: One<'a, P, F, B>,
    g: Gate,
    x: Stream<u64>,
)
    requires
        (TokenReader::gate(&x), TokenReader::asks(&x)) == names_of(&g) && read_right(&x, &g, s),
    ensures
        client_may_have_read(
            s.trace(Gate::opened(&g).pins),
            TokenReader::req(&x),
            TokenReader::read(&x),
        ),
{
}

/// A run in which the answer is explained is some run.
proof fn lemma_in_a_run(t: SessionTrace, w: Served, q: ReqId, items: Seq<ItemV>)
    requires
        answered(t, w, q, items) && both_clean(t, w, q) && claim_met(t, w),
    ensures
        explained_in_a_run(t, q, items),
{
}

/// The parts of `client_answered`, put together.
proof fn lemma_client_answered<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    s: One<'a, P, F, B>,
    g: Gate,
    x: Stream<u64>,
)
    requires
        (TokenReader::gate(&x), TokenReader::asks(&x)) == names_of(&g),
        claim_right(&g, s) && read_right(&x, &g, s) && read_two(TokenReader::read(&x)),
        explained_in_a_run(
            s.trace(Gate::opened(&g).pins),
            TokenReader::req(&x),
            TokenReader::read(&x),
        ),
    ensures
        client_answered(s, g, x),
{
}

/// **The client of a stream has its answer explained**, and the release claim is reached with it:
/// of a session that served the example's request on verified startup `o`, by its gate `g`, whose
/// client read its two words and the end from the stream `x` of that gate.
pub proof fn the_client_is_answered<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend>(
    s: One<'a, P, F, B>,
    o: Opens<'a, F, B>,
    g: Gate,
    x: Stream<u64>,
)
    requires
        s.holds() && !parts_of(s).stopped && parts_hold(parts_of(s), parts_of(s).path.opened.1, o),
        // The gate names the files that the session's seal was made of.
        Gate::opened(&g) == o.says(Gate::opened(&g).pins),
        claim_right(&g, s),
        (TokenReader::gate(&x), TokenReader::asks(&x)) == names_of(&g),
        read_right(&x, &g, s),
        read_two(TokenReader::read(&x)),
    ensures
        client_answered(s, g, x),
        claim_reached(s.trace(Gate::opened(&g).pins)),
{
    hide(one_d);
    hide(parts_hold);
    hide(answered);
    hide(both_clean);
    hide(claim_reached);
    hide(explained_in_a_run);
    hide(client_answered);
    hide(read_two);
    let (pins, q, items) = (Gate::opened(&g).pins, TokenReader::req(&x), TokenReader::read(&x));
    lemma_claimed_by(s, g);
    lemma_read_is_client_output(s, g, x);
    the_claim_is_reached(s, o, pins, q, items);
    let w = the_answer_is_explained(s, o, pins, q, items);
    lemma_in_a_run(s.trace(pins), w, q, items);
    lemma_client_answered(s, g, x);
}

/// **What an external caller has: every output of the answer is explained (`ISet::full()`).**
/// Starting only from the public `client_answered` postcondition of `the_client_is_answered`, an
/// external caller obtains both `answered_and_all_explained` (with
/// `answer_by(..., y, ISet::full())` over the entire logical `y`) and
/// `answer_explained(..., ISet::full())` without referencing any internal run, segment, or
/// clean-set witness.
pub proof fn caller_has_every_output_explained<
    'a,
    P: PageReusePolicy,
    F: CheckpointFormat,
    B: Backend,
>(s: One<'a, P, F, B>, g: Gate, x: Stream<u64>)
    requires
        client_answered(s, g, x),
    ensures
        ({
            let t = s.trace(Gate::opened(&g).pins);
            let q = TokenReader::req(&x);
            let items = TokenReader::read(&x);
            let rule = t.opened.rules[t.asked[q].rule.0 as int];
            &&& answered_and_all_explained(t, q, items)
            &&& answer_explained(reference_of(t.opened), rule, t.asked[q], items, ISet::full())
            &&& answer_allowed(
                coral_semantics(reference_of(t.opened), rule),
                t.asked[q],
                events_of(items),
            )
        }),
{
    let t = s.trace(Gate::opened(&g).pins);
    let q = TokenReader::req(&x);
    let items = TokenReader::read(&x);
    let k = t.asked[q].rule.0 as int;
    let rule = t.opened.rules[k];
    let w = choose|w: Served| #[trigger]
        answered(t, w, q, items) && both_clean(t, w, q) && claim_met(t, w);
    let c = rule_run(t, w, k);
    let (segs, y) = choose|segs: Seq<Segment>, y: Seq<TensorDataV>| #[trigger]
        client_output_from_segments(c, rule, runs_after(t, q), q, t.client_outputs[q], segs, y)
            && y.len() >= 2 && (forall|i: nat|
            i < y.len() ==> #[trigger] clean_outputs(c, rule.links, giving_steps(segs)).contains(i))
            && answer_by(
            reference_of(t.opened),
            rule,
            t.asked[q],
            items,
            y,
            clean_outputs(c, rule.links, giving_steps(segs)),
        );
    let clean = clean_outputs(c, rule.links, giving_steps(segs));
    lemma_answer_by_all_indices(reference_of(t.opened), rule, t.asked[q], items, y, clean);
    lemma_allowed_by_iff(reference_of(t.opened), rule, t.asked[q], items, y);
    assert(answer_explained(reference_of(t.opened), rule, t.asked[q], items, ISet::full())) by {
        reveal(answer_by);
        reveal(answer_explained);
    }
    lemma_answer_iff(reference_of(t.opened), rule, t.asked[q], items);
}

// ---------------------------------------------------------------- What is refused
/// Control: **another client's word in the second place.** The first client reads its own word,
/// then a word that somebody else was told, then its end. The theorem's own words refuse it, in
/// every run: these items are not the first of what the trace says that this client was told.
proof fn control_token_of_another(
    t: SessionTrace,
    w: Served,
    q: ReqId,
    items: Seq<ItemV>,
    other: ChunkV,
)
    requires
        client_may_have_read(t, q, items) && read_two(items),
        TensorDataV::words(other.data) != seq![1int],
    ensures
        !one_client(t, w, q, items.update(1, ItemV::Chunk(other))),
{
    let bad = items.update(1, ItemV::Chunk(other));
    reveal(one_client);
    reveal(client_may_have_read);
    reveal(first_of);
    assert(items[1] is Chunk);
    if first_of(bad, t.client_outputs[q]) {
        assert(bad[1] == ItemV::Chunk(other));
        assert(items[1] == ItemV::Chunk(t.client_outputs[q].chunks[1]));
    }
}

} // verus!
