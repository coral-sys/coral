//! A third-party step rule: every output is sent as it is, and the first one ends the request.
use coral_plan_ir::data::DeploymentData;
use coral_graph_ir::ids::NodeIx;
use coral_plan_ir::plugin::decode::DecodeSpec;
use coral_plan_ir::plugin::links::Links;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::links::feeds;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{Deployment, SemanticsEnv};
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

/// Every output is sent as it is, and the first one ends the request: a rule for a model that
/// answers in one step.
pub struct EchoRule;

impl Named for EchoRule {
    open spec fn id() -> Seq<char> {
        "external.example/echo"@
    }

    fn id_exec() -> (s: &'static str) {
        "external.example/echo"
    }
}

/// The steps have one edge, edge 0; the word goes in at node 0 and comes out at node 1, in stage 0.
/// An input step before the last row is of stage 2. Stage 1, on edge 1, holds the weights.
pub open spec fn echo_links() -> LinksV {
    LinksV {
        across: EdgeId(0),
        within: EdgeId(0),
        kept: Seq::empty(),
        input_edge: EdgeId(0),
        input_node: GraphNodeId { base: 0, sub: 0 },
        input_first: true,
        input_stage: StageId(2),
        first_stage: StageId(0),
        stage: StageId(0),
        fed: true,
        feed: None,
        output: GraphNodeId { base: 1, sub: 0 },
        leaves: Seq::empty(),
        load_edge: EdgeId(1),
        load_stage: StageId(1),
        aux_input_kinds: Seq::empty(),
    }
}

impl<O: OpList> DecodeSpec<O> for EchoRule {
    open spec fn words(&self) -> Seq<nat> {
        Seq::empty()
    }

    fn of_words(w: &[u64]) -> (r: Option<Self>) {
        if w.is_empty() {
            assert(coral_graph_ir::plugin::op::attr_words(w@) =~= Seq::empty());
            Some(EchoRule)
        } else {
            None
        }
    }

    open spec fn links(w: Seq<nat>) -> LinksV {
        echo_links()
    }

    fn links_exec(w: &[u64]) -> (l: Links) {
        let l = Links {
            across: 0,
            within: 0,
            kept: Vec::new(),
            input_edge: 0,
            input_node: NodeIx(0),
            input_first: true,
            input_stage: 2,
            first_stage: 0,
            stage: 0,
            fed: true,
            feed: None,
            output: NodeIx(1),
            leaves: Vec::new(),
            load_edge: 1,
            load_stage: 1,
            aux_input_kinds: Vec::new(),
        };
        assert(l@.kept =~= Seq::empty());
        assert(l@.leaves =~= Seq::empty());
        assert(l@.aux_input_kinds =~= Seq::empty());
        l
    }

    open spec fn matches_deployment(w: Seq<nat>, d: DeploymentData) -> bool {
        true
    }

    fn check_matches_deployment(w: &[u64], d: &DeploymentData) -> (r: Result<(), &'static str>) {
        Ok(())
    }
}

/// Each request has one entry, and that one is its first output, sent whole.
pub closed spec fn echo_log_ok(w: Served, h: Deliveries<()>) -> bool {
    &&& forall|i: int| 0 <= i < h.len() ==> #[trigger] echo_entry_ok(w, h[i])
    &&& forall|i: int, j: int|
        0 <= i < j < h.len() ==> (#[trigger] h[i]).req != (#[trigger] h[j]).req
}

/// Entry `s` is the output of its request's first output step, which ran and gave it; the chunk is
/// that output, final, and ends the request.
pub closed spec fn echo_entry_ok(w: Served, s: Delivered<()>) -> bool {
    &&& w.m.contains_key(s.req) && s.commit.steps == seq![StepId(w.m[s.req].first_out)]
        && s.commit.outs.len() == 1
    &&& commit_ran(w.sem, w.r, echo_links().output, s)
    &&& s.cut.ending.done() && !s.stopped() && (s.cut.chunk matches Some(x) ==> x.settled && x.data
        == s.commit.outs[0])
}

/// An entry stays right when its request stays in the table and its step still ran.
proof fn lemma_entry_kept(w: Served, w2: Served, s: Delivered<()>)
    requires
        echo_entry_ok(w, s),
        w2.sem == w.sem,
        w2.m.contains_key(s.req) && same_request(w2.m[s.req], w.m[s.req]),
        in_invocation(w2.r, s.record as int, s.commit.steps[0]),
        emitted_at(
            w2.sem,
            w2.r,
            s.record,
            s.commit.steps[0],
            echo_links().output,
            s.commit.outs[0],
        ),
    ensures
        echo_entry_ok(w2, s),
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
proof fn lemma_one_entry_output(w: Served, h: Deliveries<()>, q: ReqId, i: int)
    requires
        echo_log_ok(w, h),
        0 <= i < h.len() && h[i].req == q,
    ensures
        client_output_of(h, q).chunks == h[i].chunks().map_values(|c: (ReqId, ChunkV)| c.1),
    decreases h.len(),
{
    let (p, s) = (h.drop_last(), h.last());
    assert(p.push(s) =~= h);
    assert(echo_log_ok(w, p)) by {
        assert forall|k: int| 0 <= k < p.len() implies #[trigger] echo_entry_ok(w, p[k]) by {
            assert(echo_entry_ok(w, h[k]));
        }
        assert forall|k: int, j: int| 0 <= k < j < p.len() implies (#[trigger] p[k]).req != (
        #[trigger] p[j]).req by {
            assert(h[k].req != h[j].req);
        }
    }
    lemma_log_push(p, s, q);
    if i < p.len() {
        assert(p[i] == h[i] && h[i].req != h[p.len() as int].req);
        lemma_one_entry_output(w, p, q, i);
    } else {
        if log_of(sent(p), q).len() > 0 {
            let k = lemma_output_has_entry(p, q);
            assert(h[k].req != h[i].req);
        }
        assert(log_of(sent(p), q) =~= Seq::empty());
    }
    assert(client_output_of(h, q).chunks =~= h[i].chunks().map_values(|c: (ReqId, ChunkV)| c.1));
}

impl<O: OpList> StepRule<O> for EchoRule {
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

    open spec fn admits_ok(&self, q: ReqInput) -> bool {
        q.inputs.len() == 1
    }

    fn admits(&self, q: &Request) -> (b: bool) {
        q.inputs.len() == 1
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

    open spec fn client_seed(&self, q: ReqInput) -> Option<u64> {
        None
    }

    fn client_seed_exec(&self, q: &Request) -> (s: Option<u64>) {
        None
    }

    open spec fn place_leaf(&self, at: Depth, n: GraphNodeId) -> TensorDataV {
        arbitrary()
    }

    open spec fn request_leaf(
        &self,
        q: ReqInput,
        resolved_seed: u64,
        at: Depth,
        n: GraphNodeId,
    ) -> TensorDataV {
        arbitrary()
    }

    open spec fn leaf_shape(&self, n: GraphNodeId, by_place: bool) -> Seq<nat> {
        arbitrary()
    }

    fn leaf_shape_exec(&self, n: NodeIx, by_place: bool) -> (s: Vec<u64>) {
        // The links name no leaf, so nothing asks for one.
        proof {
            reveal(LinksV::names);
        }
        Vec::new()
    }

    proof fn lemma_leaf_named(&self, q: ReqInput, resolved_seed: u64, at: Depth, n: GraphNodeId) {
        reveal(LinksV::names);
    }

    proof fn lemma_leaf_by_links(
        &self,
        q: ReqInput,
        resolved_seed: u64,
        a: Depth,
        b: Depth,
        n: GraphNodeId,
    ) {
    }

    fn place_leaf_exec(&self, on: &Depths, at: Ghost<Depth>, n: NodeIx) -> (t: TensorData) {
        // The links name no leaf, so nothing asks for one.
        TensorData::of_u32s(&[])
    }

    fn request_leaf_exec(
        &self,
        q: &Request,
        resolved_seed: u64,
        on: &Depths,
        at: Ghost<Depth>,
        n: NodeIx,
    ) -> (t: TensorData) {
        TensorData::of_u32s(&[])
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

    proof fn lemma_join_either(
        &self,
        pe: SemanticsEnv,
        d: Deployment,
        join: GraphNodeId,
        x: Tensor,
        y: Tensor,
        v: Tensor,
    ) {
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
        echo_log_ok(w, h)
    }

    proof fn lemma_kept_chain(&self, w: Served, h: Deliveries<()>, q: ReqId) {
        // Each request ends with its one entry, so one that goes on has none.
        assert forall|i: int| 0 <= i < h.len() implies (#[trigger] h[i]).req != q by {
            assert(echo_entry_ok(w, h[i]));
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
        assert forall|i: int| 0 <= i < h.len() implies #[trigger] echo_entry_ok(w2, h[i]) by {
            let s = h[i];
            assert(echo_entry_ok(w, s));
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
                echo_links().output,
                s.commit.outs[0],
            );
            lemma_entry_kept(w, w2, s);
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
            assert(echo_entry_ok(w, h[i]));
            reveal(ended::<()>);
            assert(ended(h, s.req));
        }
        let h2 = h.push(s);
        assert forall|i: int| 0 <= i < h2.len() implies #[trigger] echo_entry_ok(w, h2[i]) by {
            if i < h.len() {
                assert(echo_entry_ok(w, h[i]));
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
        assert forall|i: int| 0 <= i < h.len() implies #[trigger] echo_entry_ok(w2, h[i]) by {
            let s = h[i];
            assert(echo_entry_ok(w, s));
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
                ValueId { step: s.commit.steps[0], node: echo_links().output },
                s.commit.outs[0],
            );
            lemma_entry_kept(w, w2, s);
        }
    }

    /// The request's one output, of its first output step.
    proof fn lemma_client_output_ok(&self, w: Served, h: Deliveries<()>, q: ReqId) -> (r: (
        Seq<StepId>,
        Seq<TensorDataV>,
    )) {
        let i = lemma_output_has_entry(h, q);
        let s = h[i];
        assert(echo_entry_ok(w, s));
        lemma_one_entry_output(w, h, q, i);
        let (c, outs, x) = (s.commit.steps, s.commit.outs, client_output_of(h, q));
        assert(chain_ok(w, echo_links(), ISet::full(), q, c, outs)) by {
            reveal(chain_ok);
            reveal(steps_owned::<()>);
            reveal(entry_owned::<()>);
            reveal(commit_ran::<()>);
            assert(entry_owned(w.m, h[i]));
            assert(gave(w, echo_links(), c[0], outs[0])) by {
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
        assert forall|i: int, j: int|
            #![trigger h[i].commit.steps[j]]
            0 <= i < h.len() && 0 <= j < h[i].commit.steps.len() implies {
            let (q, s) = (h[i].req, h[i].commit.steps[j]);
            chain_of(w.r, echo_links(), w.m[q]).contains(s)
        } by {
            assert(echo_entry_ok(w, h[i]));
            lemma_last_input_in_chain(w, echo_links(), h[i].req);
        }
    }
}

} // verus!
