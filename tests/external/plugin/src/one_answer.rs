//! **A step rule from outside** ([`OneAnswer`]): a request is given one output, whole, and is done,
//! whatever number of tokens it asks for. It is for a model that answers a text with one word, such
//! as a label.
//!
//! Its history and all proofs of it are its own. How its words name the graph, the position and the
//! settings, it takes from Coral's token rules by their public names, so the plan builder's words
//! fit it.
use coral_decode_rules::token::rule::{
    copy_words, position_exec, settings_exec, token_client_seed_exec, token_links_exec,
};
#[cfg(verus_keep_ghost)]
use coral_decode_rules::token::rule::{
    lemma_position, lemma_settings, lemma_token_links_input_first, lemma_token_place_leaf,
    settings, token_client_seed, token_links, token_place_leaf,
};
use coral_decode_rules::token::shared::{params_check, prompt_check};
#[cfg(verus_keep_ghost)]
use coral_decode_rules::token::shared::{params_ok, prompt_tokens};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
use coral_plan_ir::data::DeploymentData;
use coral_graph_ir::ids::NodeIx;
use coral_plan_ir::plugin::decode::DecodeSpec;
use coral_plan_ir::plugin::links::Links;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::links::feeds;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::{
    ClientOutput, chain_ok, comes_before, gave, output_has_token, output_tokens_in_order,
    tokens_placed,
};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::links::LinksV;
use coral_graph_ir::plugin::list::Named;
use coral_graph_ir::plugin::op::OpList;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::data::reference_node_id;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::checkpoint::nats;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::step_rule::*;
use coral_runtime_plugin::{
    Advance, Candidates, Chunk, Commit, CommitOutput, Depths, Ending, Few, StepOutput, Request,
    StepRule, TensorData, TensorRef,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::{
    GhostAdvance, GhostCandidates, GhostCommit, GhostCut, Delivered, Deliveries,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::{
    client_output_of, commit_ran, delivered, emitted_at, ended, entries_in, entry_owned, gated,
    lemma_emitted_below, lemma_emitted_extends, lemma_log_push, lemma_none_kept,
    lemma_output_has_entry, lemma_record_below, log_of, records_extend, requests_cut,
    requests_kept, run_below, run_extends, same_request, selection_ok, sent, state_after,
    steps_owned,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::request_map::reach::{
    committed_fed_ok,
    kept::{committed_closed, kept_by, lemma_all_is_first, lemma_kept_by, all_kept_steps},
    lemma_last_input_in_chain,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{Deployment, SemanticsEnv};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{EdgeId, GraphNodeId, StageId, StepId, ValueId};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::in_invocation;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{chain_of, ChunkV, ReqId, ReqInput, Served};
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::TensorDataV;
use coral_spec::serving::request::Depth;

verus! {

/// The rule: its words. They are private, so a rule has only words that [`OneAnswer::of_words`]
/// took.
pub struct OneAnswer {
    w: Vec<u64>,
}

impl Named for OneAnswer {
    open spec fn id() -> Seq<char> {
        "external.example/one-answer"@
    }

    fn id_exec() -> (s: &'static str) {
        "external.example/one-answer"
    }
}

impl OneAnswer {
    /// Seventeen words, as the token rule of one step has them, and no step takes its token from
    /// the device.
    #[verifier::type_invariant]
    spec fn inv(self) -> bool {
        self.w@.len() == 17 && self.w@[13] == 0
    }

    /// The vocabulary.
    pub closed spec fn vocab(&self) -> nat {
        self.w@[16] as nat
    }

    /// Its links are those of its words.
    pub closed spec fn own_links(&self) -> LinksV {
        token_links(attr_words(self.w@))
    }
}

impl<O: OpList> DecodeSpec<O> for OneAnswer {
    closed spec fn words(&self) -> Seq<nat> {
        attr_words(self.w@)
    }

    fn of_words(w: &[u64]) -> (r: Option<Self>) {
        if w.len() == 17 && w[13] == 0 {
            Some(OneAnswer { w: copy_words(w) })
        } else {
            None
        }
    }

    open spec fn links(w: Seq<nat>) -> LinksV {
        token_links(w)
    }

    fn links_exec(w: &[u64]) -> (l: Links) {
        token_links_exec(w)
    }

    /// No step takes its token from the device. Beside it nothing that a library does not check of
    /// every rule.
    open spec fn matches_deployment(w: Seq<nat>, d: DeploymentData) -> bool {
        token_links(w).feed is None
    }

    fn check_matches_deployment(w: &[u64], d: &DeploymentData) -> (r: Result<(), &'static str>) {
        if token_links_exec(w).feed.is_some() {
            return Err("this rule takes no token from the device");
        }
        Ok(())
    }
}

/// Each request has one entry, and that one is its first output, sent whole.
pub closed spec fn answer_log_ok(l: LinksV, w: Served, h: Deliveries<()>) -> bool {
    &&& forall|i: int| 0 <= i < h.len() ==> #[trigger] answer_entry_ok(l, w, h[i])
    &&& forall|i: int, j: int|
        0 <= i < j < h.len() ==> (#[trigger] h[i]).req != (#[trigger] h[j]).req
}

/// Entry `s` is the output of its request's first output step, which ran and gave it; the chunk is
/// that output, final, and ends the request.
pub closed spec fn answer_entry_ok(l: LinksV, w: Served, s: Delivered<()>) -> bool {
    &&& w.m.contains_key(s.req) && s.commit.steps == seq![StepId(w.m[s.req].first_out)]
        && s.commit.outs.len() == 1
    &&& commit_ran(w.sem, w.r, l.output, s)
    &&& s.cut.ending.done() && !s.stopped() && (s.cut.chunk matches Some(x) ==> x.settled && x.data
        == s.commit.outs[0])
}

/// An entry stays right when its request stays in the table and its step still ran.
proof fn lemma_entry_kept(l: LinksV, w: Served, w2: Served, s: Delivered<()>)
    requires
        answer_entry_ok(l, w, s),
        w2.sem == w.sem,
        w2.m.contains_key(s.req) && same_request(w2.m[s.req], w.m[s.req]),
        in_invocation(w2.r, s.record as int, s.commit.steps[0]),
        emitted_at(w2.sem, w2.r, s.record, s.commit.steps[0], l.output, s.commit.outs[0]),
    ensures
        answer_entry_ok(l, w2, s),
{
    reveal(commit_ran::<()>);
}

/// A request that has a state has an entry.
proof fn lemma_state_has_entry(h: Deliveries<()>, q: ReqId) -> (i: int)
    requires
        state_after(h, q) is Some,
    ensures
        0 <= i < h.len() && h[i].req == q,
    decreases h.len(),
{
    if h.last().req == q {
        h.len() - 1
    } else {
        let i = lemma_state_has_entry(h.drop_last(), q);
        assert(h.drop_last()[i] == h[i]);
        i
    }
}

/// What a request with the one entry `i` was told: the chunk of that entry, if it has one.
proof fn lemma_one_entry_output(l: LinksV, w: Served, h: Deliveries<()>, q: ReqId, i: int)
    requires
        answer_log_ok(l, w, h),
        0 <= i < h.len() && h[i].req == q,
    ensures
        client_output_of(h, q).chunks == h[i].chunks().map_values(|c: (ReqId, ChunkV)| c.1),
    decreases h.len(),
{
    let (p, s) = (h.drop_last(), h.last());
    assert(p.push(s) =~= h);
    assert(answer_log_ok(l, w, p)) by {
        assert forall|k: int| 0 <= k < p.len() implies #[trigger] answer_entry_ok(l, w, p[k]) by {
            assert(answer_entry_ok(l, w, h[k]));
        }
        assert forall|k: int, j: int| 0 <= k < j < p.len() implies (#[trigger] p[k]).req != (
        #[trigger] p[j]).req by {
            assert(h[k].req != h[j].req);
        }
    }
    lemma_log_push(p, s, q);
    if i < p.len() {
        assert(p[i] == h[i] && h[i].req != h[p.len() as int].req);
        lemma_one_entry_output(l, w, p, q, i);
    } else {
        if log_of(sent(p), q).len() > 0 {
            let k = lemma_output_has_entry(p, q);
            assert(h[k].req != h[i].req);
        }
        assert(log_of(sent(p), q) =~= Seq::empty());
    }
    assert(client_output_of(h, q).chunks =~= h[i].chunks().map_values(|c: (ReqId, ChunkV)| c.1));
}

impl<O: OpList> StepRule<O> for OneAnswer {
    type ReqState = ();

    open spec fn width(&self) -> nat {
        1
    }

    fn width_exec(&self) -> (n: u32) {
        1
    }

    open spec fn valid_set(&self) -> ISet<TensorDataV> {
        ISet::full()
    }

    fn valid(&self, out: &TensorRef<'_>) -> (b: bool) {
        true
    }

    /// A prompt of tokens of the vocabulary, with the parameters that Coral's token rules ask for.
    closed spec fn admits_ok(&self, q: ReqInput) -> bool {
        q.inputs.len() == 1 && params_ok(q) && prompt_tokens(q, self.vocab())
    }

    fn admits(&self, q: &Request) -> (b: bool) {
        proof {
            use_type_invariant(self);
        }
        q.inputs.len() == 1 && params_check(q) && prompt_check(q, self.w[16])
    }

    open spec fn max_steps(&self, q: ReqInput) -> nat {
        q.inputs[0].data.rows()
    }

    fn max_steps_exec(&self, q: &Request) -> (n: Option<u64>) {
        let shape = &q.inputs[0].data.shape;
        if shape.is_empty() {
            Some(0)
        } else {
            Some(shape[0])
        }
    }

    closed spec fn client_seed(&self, q: ReqInput) -> Option<u64> {
        token_client_seed(q)
    }

    fn client_seed_exec(&self, q: &Request) -> (s: Option<u64>) {
        token_client_seed_exec(q)
    }

    closed spec fn place_leaf(&self, at: Depth, n: GraphNodeId) -> TensorDataV {
        token_place_leaf(self.own_links(), at)
    }

    closed spec fn request_leaf(
        &self,
        q: ReqInput,
        resolved_seed: u64,
        at: Depth,
        n: GraphNodeId,
    ) -> TensorDataV {
        settings(q, resolved_seed)
    }

    /// The position is one integer, the settings are seven.
    closed spec fn leaf_shape(&self, n: GraphNodeId, by_place: bool) -> Seq<nat> {
        if by_place {
            seq![1nat]
        } else {
            seq![7nat]
        }
    }

    fn leaf_shape_exec(&self, n: NodeIx, by_place: bool) -> (s: Vec<u64>) {
        let s: Vec<u64> = if by_place {
            vec![1]
        } else {
            vec![7]
        };
        assert(nats(s@) =~= <Self as StepRule<O>>::leaf_shape(
            self,
            reference_node_id(n.0),
            by_place,
        ));
        s
    }

    proof fn lemma_leaf_named(&self, q: ReqInput, resolved_seed: u64, at: Depth, n: GraphNodeId) {
        lemma_token_place_leaf(self.own_links(), at);
        lemma_settings(q, resolved_seed);
    }

    proof fn lemma_leaf_by_links(
        &self,
        q: ReqInput,
        resolved_seed: u64,
        a: Depth,
        b: Depth,
        n: GraphNodeId,
    ) {
        reveal(same_depths);
        lemma_token_place_leaf(self.own_links(), a);
        lemma_token_place_leaf(self.own_links(), b);
    }

    fn place_leaf_exec(&self, on: &Depths, at: Ghost<Depth>, n: NodeIx) -> (t: TensorData) {
        proof {
            lemma_token_place_leaf(self.own_links(), at@);
        }
        position_exec(on.input)
    }

    /// The position is a step's plain place.
    fn is_place(&self, n: NodeIx) -> (r: bool) {
        proof {
            assert forall|at: Depth| at(self.own_links().input_edge) <= u32::MAX implies is_word(
                #[trigger] <Self as StepRule<O>>::place_leaf(self, at, reference_node_id(n.0)),
                at(self.own_links().input_edge) as int,
            ) by {
                lemma_token_place_leaf(self.own_links(), at);
                lemma_position(at(self.own_links().input_edge));
            }
        }
        true
    }

    fn request_leaf_exec(
        &self,
        q: &Request,
        resolved_seed: u64,
        on: &Depths,
        at: Ghost<Depth>,
        n: NodeIx,
    ) -> (t: TensorData) {
        settings_exec(q, resolved_seed)
    }

    /// The settings are the request's own.
    fn leaf_stays_exec(&self, n: NodeIx) -> (b: bool) {
        true
    }

    open spec fn starts_with(&self, q: ReqInput, s: ()) -> bool {
        true
    }

    fn start(&self, q: &Request) {
    }

    /// Nothing goes on from the first output, so nothing is fed.
    open spec fn feed_ok(
        &self,
        last: Seq<Option<TensorDataV>>,
        up: Seq<Option<u32>>,
        fed: Seq<TensorDataV>,
    ) -> bool {
        false
    }

    proof fn lemma_feed_meaning(
        &self,
        last: Seq<Option<TensorDataV>>,
        up: Seq<Option<u32>>,
        fed: Seq<TensorDataV>,
        cx: coral_spec::model::eval::CodecEnv,
        j: int,
    ) {
    }

    /// No step of it takes its token from the device: its links have no feed edge.
    proof fn lemma_join_either(
        &self,
        pe: SemanticsEnv,
        d: Deployment,
        join: GraphNodeId,
        x: Tensor,
        y: Tensor,
        v: Tensor,
    ) {
        reveal(rule_checked);
        reveal(feeds);
    }

    fn feed_check(
        &self,
        last: &[Option<TensorRef<'_>>],
        up: &[Option<u32>],
        fed: &[TensorRef<'_>],
    ) -> (ok: bool) {
        false
    }

    open spec fn commit_ok(
        &self,
        c: GhostCandidates,
        a: GhostAdvance,
        before: (),
        after: (),
    ) -> bool {
        a.kept.len() == 0
    }

    fn commit<'a>(&self, c: &Candidates<'a>, state: &mut ()) -> (a: Advance<'a>) {
        proof {
            reveal(selection_ok);
        }
        // Nothing goes on from the first output, which ends the request.
        let kept: Vec<u32> = Vec::new();
        let commit = c.keep(kept.as_slice());
        Advance { kept: Few::of(kept), next: Few::new(), commit }
    }

    /// The client is told the one output, or nothing of it, and is done only after an output.
    open spec fn output_cut_ok(
        &self,
        q: ReqInput,
        x: ClientOutput,
        outs: Seq<TensorDataV>,
    ) -> bool {
        x.chunks.len() <= 1 && (x.done ==> outs.len() >= 1)
    }

    /// Nobody is done before an output.
    proof fn lemma_cut_refuses(&self, q: ReqInput) -> (r: (ClientOutput, Seq<TensorDataV>)) {
        (ClientOutput { chunks: Seq::empty(), done: true }, Seq::empty())
    }

    open spec fn cut_ok(&self, c: GhostCommit, q: ReqInput, before: nat, x: GhostCut) -> bool {
        x.ending.done() && (x.chunk matches Some(k) ==> k.settled && k.data == c.outs[0])
    }

    fn cut(&self, c: &Commit<'_>, q: &Request, before: u64) -> (x: CommitOutput) {
        let outs = c.outputs();
        assert(c@.outs.len() == outs@.len() && c@.outs[0] == outs@[0]@);
        CommitOutput {
            chunk: Some(
                Chunk { at: before, data: StepOutput::of(outs[0].to_data()), settled: true },
            ),
            ending: Ending::Done,
        }
    }

    closed spec fn log_ok(&self, w: Served, h: Deliveries<()>) -> bool {
        answer_log_ok(self.own_links(), w, h)
    }

    proof fn lemma_kept_chain(&self, w: Served, h: Deliveries<()>, q: ReqId) {
        // Each request ends with its one entry, so one that goes on has none.
        assert forall|i: int| 0 <= i < h.len() implies (#[trigger] h[i]).req != q by {
            assert(answer_entry_ok(self.own_links(), w, h[i]));
            reveal(ended::<()>);
        }
        lemma_none_kept(h, q);
        reveal(chain_ok);
    }

    proof fn lemma_init(&self, w: Served) {
    }

    proof fn lemma_extend(&self, w: Served, w2: Served, h: Deliveries<()>) {
        reveal(requests_kept);
        reveal(run_extends);
        reveal(records_extend);
        reveal(commit_ran::<()>);
        assert forall|i: int| 0 <= i < h.len() implies #[trigger] answer_entry_ok(
            self.own_links(),
            w2,
            h[i],
        ) by {
            let s = h[i];
            assert(answer_entry_ok(self.own_links(), w, s));
            assert(w.m.contains_key(s.req));
            assert(in_invocation(w.r, s.record as int, s.commit.steps[0]));
            assert(w2.r.invocations[s.record as int].steps
                == w.r.invocations[s.record as int].steps);
            lemma_emitted_extends(
                w.sem,
                w.r,
                w2.r,
                s.record,
                s.commit.steps[0],
                self.own_links().output,
                s.commit.outs[0],
            );
            lemma_entry_kept(self.own_links(), w, w2, s);
        }
    }

    proof fn lemma_append(&self, w: Served, h: Deliveries<()>, s: Delivered<()>) {
        reveal(delivered::<()>);
        reveal(entry_owned::<()>);
        reveal(gated);
        assert(entry_owned(w.m, s));
        if s.judged is Some && s.judged->0.through.len() > 0 {
            // `gated` speaks of a place that `through` contains.
            assert(s.judged->0.through.contains(s.judged->0.through[0]));
            assert(s.judged->0.advance.kept.contains(s.judged->0.through[0]));
        }
        // The first output ended the request, so nothing comes after it.

        if s.judged is Some {
            let i = lemma_state_has_entry(h, s.req);
            assert(answer_entry_ok(self.own_links(), w, h[i]));
            reveal(ended::<()>);
            assert(ended(h, s.req));
        }
        let h2 = h.push(s);
        assert forall|i: int| 0 <= i < h2.len() implies #[trigger] answer_entry_ok(
            self.own_links(),
            w,
            h2[i],
        ) by {
            if i < h.len() {
                assert(answer_entry_ok(self.own_links(), w, h[i]));
            }
        }
        assert forall|i: int, j: int| 0 <= i < j < h2.len() implies (#[trigger] h2[i]).req != (
        #[trigger] h2[j]).req by {
            assert(h2[i] == h[i]);
            if j < h.len() {
                assert(h2[j] == h[j]);
            }
        }
    }

    proof fn lemma_settled(&self, w: Served, w2: Served, h: Deliveries<()>, f: nat) {
        reveal(entries_in::<()>);
        reveal(requests_cut);
        reveal(run_below);
        reveal(commit_ran::<()>);
        assert forall|i: int| 0 <= i < h.len() implies #[trigger] answer_entry_ok(
            self.own_links(),
            w2,
            h[i],
        ) by {
            let s = h[i];
            assert(answer_entry_ok(self.own_links(), w, s));
            assert(entries_in(h, w2.r.step_graph.steps.len(), w2.m));
            assert(w2.m.contains_key(s.req));
            assert(in_invocation(w.r, s.record as int, s.commit.steps[0]));
            assert(s.commit.steps[0].0 < w2.r.step_graph.steps.len());
            lemma_record_below(w.r, w2.r, f, s.record as int, s.commit.steps[0]);
            assert(w2.r.invocations[s.record as int].steps
                == w.r.invocations[s.record as int].steps);
            lemma_emitted_below(
                w.sem,
                w.r,
                w2.r,
                f,
                s.record,
                ValueId { step: s.commit.steps[0], node: self.own_links().output },
                s.commit.outs[0],
            );
            lemma_entry_kept(self.own_links(), w, w2, s);
        }
    }

    /// The request's one output, of its first output step.
    proof fn lemma_client_output_ok(&self, w: Served, h: Deliveries<()>, q: ReqId) -> (r: (
        Seq<StepId>,
        Seq<TensorDataV>,
    )) {
        let i = lemma_output_has_entry(h, q);
        let s = h[i];
        assert(answer_entry_ok(self.own_links(), w, s));
        lemma_one_entry_output(self.own_links(), w, h, q, i);
        let (c, outs, x) = (s.commit.steps, s.commit.outs, client_output_of(h, q));
        assert(chain_ok(w, self.own_links(), ISet::full(), q, c, outs)) by {
            reveal(chain_ok);
            reveal(steps_owned::<()>);
            reveal(entry_owned::<()>);
            reveal(commit_ran::<()>);
            assert(entry_owned(w.m, h[i]));
            assert(gave(w, self.own_links(), c[0], outs[0])) by {
                reveal(gave);
                reveal(emitted_at);
                assert(in_invocation(w.r, s.record as int, s.commit.steps[0]));
            }
        }
        assert(output_tokens_in_order(x, outs)) by {
            reveal(output_tokens_in_order);
            assert(tokens_placed(x, outs, |a: (int, int)| a)) by {
                reveal(tokens_placed);
            }
        }
        // The request has this one entry, so its step is all that it keeps.
        assert forall|t: StepId| #[trigger] c.contains(t) implies kept_by(h, q, t) by {
            lemma_kept_by(h, i, 0);
        }
        assert(all_kept_steps(h, q, c)) by {
            reveal(all_kept_steps);
            reveal(kept_by);
            assert forall|t: StepId| #[trigger] kept_by(h, q, t) implies c.contains(t) by {
                let (k, j) = choose|k: int, j: int|
                    0 <= k < h.len() && 0 <= j < h[k].commit.steps.len() && h[k].req == q
                        && #[trigger] h[k].commit.steps[j] == t;
                assert(k == i) by {
                    if k < i {
                        assert(h[k].req != h[i].req);
                    } else if i < k {
                        assert(h[i].req != h[k].req);
                    }
                }
            }
        }
        lemma_all_is_first(h, q, c);
        (c, outs)
    }

    /// Nothing goes on from a first output, so no step that is delivered was fed a word.
    proof fn lemma_committed_fed(&self, w: Served, h: Deliveries<()>) {
        reveal(committed_fed_ok);
        reveal(committed_closed);
        // The first output step is the last input step.
        lemma_token_links_input_first();
        assert forall|i: int, j: int|
            #![trigger h[i].commit.steps[j]]
            0 <= i < h.len() && 0 <= j < h[i].commit.steps.len() implies {
            let (q, s) = (h[i].req, h[i].commit.steps[j]);
            chain_of(w.r, self.own_links(), w.m[q]).contains(s)
        } by {
            assert(answer_entry_ok(self.own_links(), w, h[i]));
            lemma_last_input_in_chain(w, self.own_links(), h[i].req);
        }
    }
}

} // verus!
