//! **What the client of a running session has, in the words of the rule that the session runs.**
//! `theorem_served` (`coral_runtime_serving::claim`) says that what a client read is its answer,
//! for any decode rule, and names no rule. Here it meets what each served rule makes of that:
//! tokens (`theorem_tokens_read`) and blocks (`theorem_blocks_read`).
//!
//! Each is of one run `w` that the session's trace can be, of which the rows about devices, host
//! and kernels hold, and of a client that was told something. The outputs are those of this very
//! client's answer (`client_output_from_segments`), and what is said of a clean output is said of
//! each that this run made clean (`clean_outputs`): neither is left open.
//!
//! Each is said by the served measure of what is an acceptable result and by every other that fits
//! (`measures`), such as one that refuses a result of a wrong mask. Of the rule's own operators the
//! other one accepts nothing that the served one does not (`accepts_no_more`), for what the rule
//! says of them is the served one's.
#[cfg(verus_keep_ghost)]
use coral_runtime_serving::claim::{answered, claimed, heard, theorem_served};
#[cfg(verus_keep_ghost)]
use coral_decode_rules::block::{
    families::{BlockIds, Unmask},
    refine::answer::{block_explained, block_items},
    rule::block_tensor,
    BlockRefine,
};
#[cfg(verus_keep_ghost)]
use coral_decode_rules::token::{
    rule::{steps_in, token_client_seed},
    sample_one::answer::{token_items, token_explained, tokens_in_order},
    sample_one::SampleOne,
    shared::token,
};
use coral_runtime_execution::session::control::PageReusePolicy;
use coral_runtime_table_checks::session_library::SessionLibrary;
#[cfg(verus_keep_ghost)]
use coral_op_dense::{feed_token::FeedToken, sample::Sample};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::decode::DecodeSpec;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::{At, Holds, PlaceIn};
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::verify::VerifiedDeployment;
use coral_plan_schema::open::OpenConfig;
#[cfg(verus_keep_ghost)]
use coral_runtime_serving::opened::{read_as, read_from};
use coral_runtime_serving::{RequestStream, RunningSession};
use coral_runtime_plugin::plugin::backend::HostKernel;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::checkpoint::file::CheckpointFile;
use coral_runtime_plugin::plugin::checkpoint::CheckpointFormat;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::serving::seal::rule_served;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::step_rule::rule_checked;
use coral_runtime_plugin::plugin::target::ServedTarget;
use coral_runtime_plugin::plugin::StepRule;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::all_runs::answered_by_any;
#[cfg(verus_keep_ghost)]
use coral_spec::model::explanation::{answer_by, was_answered, SeededRequest};
use coral_spec::serving::any_relation::Accepts;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::any_relation::{accepts_no_more, claimed_by_any, fits, judged_by};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{OpId, StepId};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::response::{
    clean_outputs, giving_steps, one_client, reference_of, client_output_from_segments,
};
use coral_spec::execution::session::ClaimRule;
use coral_spec::serving::session::Segment;
#[cfg(verus_keep_ghost)]
use coral_spec::claim::{release_claim, run_serves};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::{
    rule_run, runs_after, client_output_valid_in_trace, client_may_have_read,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::session::{run_of, execution_assumptions};
use coral_spec::serving::request::Served;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::session::kernel_assumption;
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::TensorDataV;
use vstd::prelude::*;

verus! {

/// The rule that session `s` runs, as the claim has it.
pub open spec fn rule_of<
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    T: ServedTarget,
    K: HostKernel<T::B>,
    P: PageReusePolicy,
>(s: RunningSession<L, R, F, T, K, P>) -> ClaimRule {
    let rule = s.execution_state().startup().step_rule();
    rule_served::<L::Ops, R>(rule, R::links(rule.words()))
}

/// `rel` is a measure by which the claim of `s` holds: the served library's own, or one that fits.
pub open spec fn measures<
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    T: ServedTarget,
    K: HostKernel<T::B>,
    P: PageReusePolicy,
>(s: RunningSession<L, R, F, T, K, P>, rel: Accepts) -> bool {
    rel == s.trace().opened.sem.policy.rel || fits(s.trace(), rel)
}

/// Operator `op` accepts by `rel` nothing that it does not by the served measure.
pub open spec fn no_more_at<
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    T: ServedTarget,
    K: HostKernel<T::B>,
    P: PageReusePolicy,
>(s: RunningSession<L, R, F, T, K, P>, rel: Accepts, op: OpId) -> bool {
    accepts_no_more(judged_by(s.trace(), rel).opened.sem.policy, s.trace().opened.sem.policy, op)
}

/// Run `w`, judged by `rel`, is one that the trace of `s` can be, the rows about devices, host and
/// kernels hold of it, and the client of `x` was told something.
pub open spec fn read_in<
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    T: ServedTarget,
    K: HostKernel<T::B>,
    P: PageReusePolicy,
>(s: RunningSession<L, R, F, T, K, P>, x: RequestStream, w: Served, rel: Accepts) -> bool {
    let t = judged_by(s.trace(), rel);
    run_of(t, w) && execution_assumptions(t, w.r) && kernel_assumption(t, w.r) && was_answered(
        x.read(),
    )
}

/// `a.1` are the outputs of the segments `a.0` of this very client's answer, in run `w`.
pub open spec fn outputs_of<
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    T: ServedTarget,
    K: HostKernel<T::B>,
    P: PageReusePolicy,
>(
    s: RunningSession<L, R, F, T, K, P>,
    x: RequestStream,
    w: Served,
    rel: Accepts,
    a: (Seq<Segment>, Seq<TensorDataV>),
) -> bool {
    let t = judged_by(s.trace(), rel);
    client_output_from_segments(
        rule_run(t, w, t.asked[x.req()].rule.0 as int),
        rule_of(s),
        runs_after(t, x.req()),
        x.req(),
        t.client_outputs[x.req()],
        a.0,
        a.1,
    )
}

/// Output `i` of the segments `at` of the client of `x` is clean in run `w`.
pub open spec fn clean_at<
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    T: ServedTarget,
    K: HostKernel<T::B>,
    P: PageReusePolicy,
>(
    s: RunningSession<L, R, F, T, K, P>,
    x: RequestStream,
    w: Served,
    rel: Accepts,
    at: Seq<Segment>,
) -> ISet<nat> {
    let t = judged_by(s.trace(), rel);
    clean_outputs(
        rule_run(t, w, t.asked[x.req()].rule.0 as int),
        rule_of(s).links,
        giving_steps(at),
    )
}

/// **What each rule's own lemma takes**, for any decode rule: the outputs of this client's answer,
/// with the deployment and the meanings that the rule was checked against when the server opened.
pub proof fn lemma_answer_of<
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    T: ServedTarget,
    K: HostKernel<T::B>,
    P: PageReusePolicy,
>(
    s: RunningSession<L, R, F, T, K, P>,
    c: OpenConfig,
    x: RequestStream,
    w: Served,
    rel: Accepts,
) -> (r: (VerifiedDeployment<'static, L>, (Seq<Segment>, Seq<TensorDataV>)))
    requires
        claimed(s, c) && heard(s, x) && answered(s, x) && measures(s, rel),
        read_in(s, x, w, rel),
    ensures
        rule_checked::<L::Ops, R>(r.0.d(), r.0.pe(), s.execution_state().startup().step_rule()),
        r.0.d() == s.trace().opened.d && r.0.pe().policy == s.trace().opened.sem.policy,
        outputs_of(s, x, w, rel, r.1),
        answer_by(
            reference_of(judged_by(s.trace(), rel).opened),
            rule_of(s),
            x.request(),
            x.read(),
            r.1.1,
            clean_at(s, x, w, rel, r.1.0),
        ),
{
    reveal(claimed);
    let (t0, t, q) = (s.trace(), judged_by(s.trace(), rel), x.req());
    assert(rel == t0.opened.sem.policy.rel ==> t == t0);
    let (o, at, k) = (
        t.opened,
        (
            s.execution_state().startup().spec_rule_index(),
            s.execution_state().startup().step_rule(),
        ),
        t.asked[q].rule.0 as int,
    );
    reveal(read_from);
    reveal(read_as);
    let (v, files) = choose|
        v: VerifiedDeployment<'static, L>,
        files: (Seq<CheckpointFile<F>>, Seq<[u8; 32]>),
    | #[trigger]
        read_as::<L, R, F>(t0.opened, c, v, at, files);
    // The one rule that the server runs is the one that this request names.
    assert(o.rules.contains_key(k)) by {
        assert(release_claim(t)) by {
            if fits(t0, rel) {
                reveal(claimed_by_any);
            }
        }
        reveal(release_claim);
        reveal(run_serves);
        reveal(client_may_have_read);
        assert(client_output_valid_in_trace(t, w, q));
    }
    assert(k == at.0.0 as int && o.rules[k] == rule_of(s));
    assert(one_client(t, w, q, x.read())) by {
        reveal(answered_by_any);
        reveal(coral_spec::serving::all_runs::is_answer_so_far);
    }
    reveal(one_client);
    let (segs, y) = choose|segs: Seq<Segment>, y: Seq<TensorDataV>| #[trigger]
        client_output_from_segments(
            rule_run(t, w, k),
            o.rules[k],
            runs_after(t, q),
            q,
            t.client_outputs[q],
            segs,
            y,
        ) && answer_by(
            reference_of(o),
            o.rules[k],
            t.asked[q],
            x.read(),
            y,
            clean_outputs(rule_run(t, w, k), o.rules[k].links, giving_steps(segs)),
        );
    (v, (segs, y))
}

/// **What the client of a session that gives tokens has.** The items are the outputs in order, none
/// after a stop token and no more than it asked for. Where a record adds one step to a request, as
/// the words of the session's rule say, they are one word a chunk, and the answer is called whole
/// exactly when it is; a server with draft tokens may send several in one. Each output is a token
/// of the vocabulary; and each clean one is a word that `Sample` accepts in an explanation of it
/// over the reference, on this client's own request and one seed, its own if it gave one.
pub proof fn theorem_tokens_read<
    L: SessionLibrary,
    H,
    F: CheckpointFormat,
    T: ServedTarget,
    K: HostKernel<T::B>,
    P: PageReusePolicy,
>(
    s: RunningSession<L, SampleOne<L::Ops, H>, F, T, K, P>,
    c: OpenConfig,
    x: RequestStream,
    w: Served,
    rel: Accepts,
) -> (r: ((Seq<Segment>, Seq<TensorDataV>), u64)) where
    L::Ops: At<Sample, PlaceIn<H, Sample>> + At<FeedToken, PlaceIn<H, FeedToken>> + Send + Sync,
    H: Holds<Sample> + Holds<FeedToken> + Send + Sync,

    requires
        claimed(s, c) && heard(s, x) && answered(s, x) && measures(s, rel),
        read_in(s, x, w, rel),
        no_more_at(s, rel, s.trace().opened.d.reference_graph.nodes[rule_of(s).links.output].op),
    ensures
        outputs_of(s, x, w, rel, r.0),
        tokens_in_order(x.request(), x.read(), r.0.1),
        steps_in(
            <SampleOne<L::Ops, H> as DecodeSpec<L::Ops>>::words(
                &s.execution_state().startup().step_rule(),
            ),
        ) == 1 ==> token_items(x.request(), x.read(), r.0.1),
        forall|i: int|
            0 <= i < r.0.1.len() ==> token(
                #[trigger] r.0.1[i],
                s.execution_state().startup().step_rule().vocab(),
            ),
        token_client_seed(x.request()) matches Some(seed) ==> r.1 == seed,
        forall|i: nat|
            i < r.0.1.len() && #[trigger] clean_at(s, x, w, rel, r.0.0).contains(i)
                ==> token_explained(
                reference_of(judged_by(s.trace(), rel).opened),
                rule_of(s),
                SeededRequest { input: x.request(), seed: r.1 },
                r.0.1,
                i,
                s.execution_state().startup().step_rule().vocab(),
            ),
{
    let rule = s.execution_state().startup().step_rule();
    reveal(rule_served);
    let (v, a) = lemma_answer_of(s, c, x, w, rel);
    let seed = rule.lemma_answer_read(
        reference_of(judged_by(s.trace(), rel).opened),
        x.request(),
        x.read(),
        a.1,
        clean_at(s, x, w, rel, a.0),
        v.d(),
        v.pe(),
    );
    (a, seed)
}

/// The same with nothing brought but the session and the stream: what the caller has of the two is
/// what `theorem_served` asks.
pub proof fn lemma_served_tokens_read<
    L: SessionLibrary,
    H,
    F: CheckpointFormat,
    T: ServedTarget,
    K: HostKernel<T::B>,
    P: PageReusePolicy,
>(
    s: RunningSession<L, SampleOne<L::Ops, H>, F, T, K, P>,
    c: OpenConfig,
    x: RequestStream,
    w: Served,
) -> (r: ((Seq<Segment>, Seq<TensorDataV>), u64)) where
    L::Ops: At<Sample, PlaceIn<H, Sample>> + At<FeedToken, PlaceIn<H, FeedToken>> + Send + Sync,
    H: Holds<Sample> + Holds<FeedToken> + Send + Sync,

    requires
        s.whole() && s.opened_for(c) && s.stream_read_and_claimed(x) && x.gate() == s.gate()
            && s.all_claimed(),
        read_in(s, x, w, s.trace().opened.sem.policy.rel),
    ensures
        tokens_in_order(x.request(), x.read(), r.0.1),
{
    let rel = s.trace().opened.sem.policy.rel;
    theorem_served(s, c, x);
    assert(judged_by(s.trace(), rel) == s.trace());
    reveal(accepts_no_more);
    theorem_tokens_read(s, c, x, w, rel)
}

/// **What the client of a session that gives blocks has.** The items are blocks of this rule's
/// rounds, and each clean output is explained round by round, from this client's own prompt.
pub proof fn theorem_blocks_read<
    L: SessionLibrary,
    H,
    F: CheckpointFormat,
    T: ServedTarget,
    K: HostKernel<T::B>,
    P: PageReusePolicy,
>(
    s: RunningSession<L, BlockRefine<H>, F, T, K, P>,
    c: OpenConfig,
    x: RequestStream,
    w: Served,
    rel: Accepts,
) -> (r: ((Seq<Segment>, Seq<TensorDataV>), u64)) where
    L::Ops: At<Unmask, PlaceIn<H, Unmask>> + At<BlockIds, PlaceIn<H, BlockIds>>,
    H: Holds<Unmask> + Holds<BlockIds> + Send + Sync,

    requires
        claimed(s, c) && heard(s, x) && answered(s, x) && measures(s, rel),
        read_in(s, x, w, rel),
        no_more_at(
            s,
            rel,
            s.trace().opened.d.reference_graph.nodes[s.execution_state().startup().step_rule().params().emit].op,
        ),
        no_more_at(
            s,
            rel,
            s.trace().opened.d.reference_graph.nodes[s.execution_state().startup().step_rule().params().ids_node].op,
        ),
    ensures
        outputs_of(s, x, w, rel, r.0),
        block_items(s.execution_state().startup().step_rule().params(), x.read(), r.0.1),
        forall|i: int|
            0 <= i < r.0.1.len() ==> block_tensor(
                s.execution_state().startup().step_rule().params(),
                #[trigger] r.0.1[i],
            ),
        <BlockRefine<H> as StepRule<L::Ops>>::client_seed(
            &s.execution_state().startup().step_rule(),
            x.request(),
        ) matches Some(seed) ==> r.1 == seed,
        forall|i: nat|
            i < r.0.1.len() && #[trigger] clean_at(s, x, w, rel, r.0.0).contains(i)
                ==> block_explained(
                reference_of(judged_by(s.trace(), rel).opened),
                s.execution_state().startup().step_rule().params(),
                rule_of(s),
                SeededRequest { input: x.request(), seed: r.1 },
                r.0.1,
                i,
            ),
{
    let rule = s.execution_state().startup().step_rule();
    reveal(rule_served);
    let (v, a) = lemma_answer_of(s, c, x, w, rel);
    let seed = rule.lemma_answer_read::<L::Ops>(
        reference_of(judged_by(s.trace(), rel).opened),
        x.request(),
        x.read(),
        a.1,
        clean_at(s, x, w, rel, a.0),
        v.d(),
        v.pe(),
    );
    (a, seed)
}

} // verus!
