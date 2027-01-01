//! **The step rule of this deployment**, `ArgmaxOne`: a request gives rows of two numbers, one a
//! step, and the word that the last row's step puts out is its token. Its history, its request
//! parameters and its cut are the token stream's (`coral-decode-rules`); what is its own is its
//! place in the graph and what it asks of a deployment.
//!
//! It is a rule for this crate alone. It differs from the served `SampleOne` in its output node,
//! which is an argmax and no sampler, and in having no leaf for a position or for settings. A token
//! cannot be fed back: the input leaf takes a row of two numbers.
use coral_runtime_plugin::plugin::step_rule::Few;
use coral_decode_rules::token::rule::*;
use coral_decode_rules::token::shared::*;
#[cfg(verus_keep_ghost)]
use coral_decode_rules::token::stream::*;
use coral_graph_ir::data::OpKindData;
use coral_plan_ir::data::DeploymentData;
use coral_graph_ir::ids::NodeIx;
use coral_plan_ir::plugin::decode::DecodeSpec;
use coral_plan_ir::plugin::links::Links;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::links::{feeds, keeps_values};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::ClientOutput;
#[cfg(verus_keep_ghost)]
use coral_decode_rules::token::cut;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::links::LinksV;
use coral_graph_ir::plugin::list::Named;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
use coral_graph_ir::plugin::op::OpList;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::checkpoint::nats;
use coral_runtime_plugin::plugin::step_rule::*;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{ReqId, ReqInput, Served};
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::TensorDataV;
use coral_runtime_plugin::plugin::{Request, TensorData, TensorRef};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{optimized_graph, Deployment, SemanticsEnv};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{EdgeId, GraphNodeId, StageId, StepId};
use vstd::prelude::*;
use coral_spec::serving::request::Depth;

verus! {

/// The rule. It takes no words: this crate has one graph.
pub struct ArgmaxOne;

/// Its place in the graph. A row goes in at node 0, in the prefill (stage 0) for every row but the
/// last, in the decode (stage 1) for the last, along edge 0. The decode puts the token out at
/// node 14. The weights and the table are of stage 2, on edge 1.
pub open spec fn argmax_links() -> LinksV {
    LinksV {
        across: EdgeId(0),
        within: EdgeId(0),
        kept: Seq::empty(),
        input_edge: EdgeId(0),
        input_node: GraphNodeId { base: 0, sub: 0 },
        input_first: true,
        input_stage: StageId(0),
        first_stage: StageId(1),
        stage: StageId(1),
        fed: true,
        feed: None,
        output: GraphNodeId { base: 14, sub: 0 },
        leaves: Seq::empty(),
        load_edge: EdgeId(1),
        load_stage: StageId(2),
        aux_input_kinds: Seq::empty(),
    }
}

/// The outputs it keeps: one of two tokens.
pub open spec fn argmax_tokens() -> ISet<TensorDataV> {
    ISet::new(|t: TensorDataV| token(t, 2))
}

/// What the token stream reads of the rule.
pub open spec fn argmax_shape() -> RuleShape {
    RuleShape { links: argmax_links(), valid: argmax_tokens() }
}

/// Node 14 of the plan data's graph makes a choice and has one element.
pub open spec fn puts_out_one(d: DeploymentData) -> bool {
    let g = d.reference_graph;
    &&& g.nodes@.len() > 14 && g.lens@.len() > 14 && g.lens@[14] == 1
    &&& g.nodes@[14].op < g.kinds@.len() && g.kinds@[g.nodes@[14].op as int] is Discrete
}

impl Named for ArgmaxOne {
    open spec fn id() -> Seq<char> {
        "coral-witness/argmax-one"@
    }

    fn id_exec() -> (s: &'static str) {
        "coral-witness/argmax-one"
    }
}

impl<O: OpList> DecodeSpec<O> for ArgmaxOne {
    open spec fn words(&self) -> Seq<nat> {
        Seq::empty()
    }

    fn of_words(w: &[u64]) -> (r: Option<Self>) {
        if w.is_empty() {
            assert(attr_words(w@) =~= Seq::empty());
            Some(ArgmaxOne)
        } else {
            None
        }
    }

    open spec fn links(w: Seq<nat>) -> LinksV {
        argmax_links()
    }

    fn links_exec(w: &[u64]) -> (l: Links) {
        let _ = w;
        let l = Links {
            across: 0,
            within: 0,
            kept: Vec::new(),
            input_edge: 0,
            input_node: NodeIx(0),
            input_first: true,
            input_stage: 0,
            first_stage: 1,
            stage: 1,
            fed: true,
            feed: None,
            output: NodeIx(14),
            leaves: Vec::new(),
            load_edge: 1,
            load_stage: 2,
            aux_input_kinds: Vec::new(),
        };
        assert(l@.kept =~= Seq::empty());
        assert(l@.leaves =~= Seq::empty());
        assert(l@.aux_input_kinds =~= Seq::empty());
        l
    }

    open spec fn matches_deployment(w: Seq<nat>, d: DeploymentData) -> bool {
        w.len() == 0 && puts_out_one(d)
    }

    fn check_matches_deployment(w: &[u64], d: &DeploymentData) -> (r: Result<(), &'static str>) {
        if !w.is_empty() {
            return Err("argmax-one takes no words");
        }
        let g = &d.reference_graph;
        if g.nodes.len() <= 14 || g.lens.len() <= 14 || g.lens[14] != 1 {
            return Err("argmax-one puts out node 14, of one element");
        }
        let op = g.nodes[14].op;
        if op >= g.kinds.len() as u64 {
            return Err("node 14 has no op");
        }
        match g.kinds[op as usize] {
            OpKindData::Discrete => Ok(()),
            _ => Err("node 14 makes no choice"),
        }
    }
}

impl<O: OpList> StepRule<O> for ArgmaxOne {
    type ReqState = ();

    open spec fn width(&self) -> nat {
        1
    }

    fn width_exec(&self) -> (n: u32) {
        1
    }

    open spec fn valid_set(&self) -> ISet<TensorDataV> {
        argmax_tokens()
    }

    fn valid(&self, out: &TensorRef<'_>) -> (b: bool) {
        match one_word(out) {
            Some(w) => w == 0 || w == 1,
            None => false,
        }
    }

    open spec fn admits_ok(&self, q: ReqInput) -> bool {
        params_ok(q)
    }

    fn admits(&self, q: &Request) -> (b: bool) {
        params_check(q)
    }

    open spec fn max_steps(&self, q: ReqInput) -> nat {
        token_max_steps(q)
    }

    fn max_steps_exec(&self, q: &Request) -> (n: Option<u64>) {
        token_max_steps_exec(q)
    }

    open spec fn client_seed(&self, q: ReqInput) -> Option<u64> {
        token_client_seed(q)
    }

    fn client_seed_exec(&self, q: &Request) -> (s: Option<u64>) {
        token_client_seed_exec(q)
    }

    /// No leaf is named by place, so nothing reads it.
    open spec fn place_leaf(&self, at: Depth, n: GraphNodeId) -> TensorDataV {
        token_place_leaf(argmax_links(), at)
    }

    /// No leaf is named by request, so nothing reads it.
    open spec fn request_leaf(
        &self,
        q: ReqInput,
        resolved_seed: u64,
        at: Depth,
        n: GraphNodeId,
    ) -> TensorDataV {
        token_place_leaf(argmax_links(), at)
    }

    open spec fn leaf_shape(&self, n: GraphNodeId, by_place: bool) -> Seq<nat> {
        seq![1nat]
    }

    fn leaf_shape_exec(&self, n: NodeIx, by_place: bool) -> (s: Vec<u64>) {
        let _ = (n, by_place);
        let s: Vec<u64> = vec![1];
        assert(nats(s@) =~= seq![1nat]);
        s
    }

    proof fn lemma_leaf_named(&self, q: ReqInput, resolved_seed: u64, at: Depth, n: GraphNodeId) {
        lemma_token_place_leaf(argmax_links(), at);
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
        lemma_token_place_leaf(argmax_links(), a);
        lemma_token_place_leaf(argmax_links(), b);
    }

    fn place_leaf_exec(&self, on: &Depths, at: Ghost<Depth>, n: NodeIx) -> (t: TensorData) {
        proof {
            lemma_token_place_leaf(argmax_links(), at@);
        }
        let _ = (at, n);
        position_exec(on.input)
    }

    fn request_leaf_exec(
        &self,
        q: &Request,
        resolved_seed: u64,
        on: &Depths,
        at: Ghost<Depth>,
        n: NodeIx,
    ) -> (t: TensorData) {
        proof {
            lemma_token_place_leaf(argmax_links(), at@);
        }
        let _ = (q, resolved_seed, at, n);
        position_exec(on.input)
    }

    open spec fn starts_with(&self, q: ReqInput, s: ()) -> bool {
        true
    }

    fn start(&self, q: &Request) {
        let _ = q;
    }

    open spec fn feed_ok(
        &self,
        last: Seq<Option<TensorDataV>>,
        up: Seq<Option<u32>>,
        fed: Seq<TensorDataV>,
    ) -> bool {
        token_feed_ok(last, up, fed, 2)
    }

    proof fn lemma_feed_meaning(
        &self,
        last: Seq<Option<TensorDataV>>,
        up: Seq<Option<u32>>,
        fed: Seq<TensorDataV>,
        cx: coral_spec::model::eval::CodecEnv,
        j: int,
    ) {
        lemma_token_feed(last, up, fed, 2, j);
        lemma_same_words_meaning(last[j]->0, fed[j], cx);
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
        token_feed_check(last, up, fed, 2)
    }

    open spec fn commit_ok(
        &self,
        c: GhostCandidates,
        a: GhostAdvance,
        before: (),
        after: (),
    ) -> bool {
        token_commit_ok(c, a)
    }

    fn commit<'a>(&self, c: &Candidates<'a>, state: &mut ()) -> (a: Advance<'a>) {
        proof {
            reveal(GhostCandidates::wf);
            reveal(selection_ok);
        }
        let kept: Few<u32> = Few::one(0);
        assert(c@.up[0] is None) by {
            if c@.up[0] is Some {
                assert(c@.up[0]->0 < 0);
            }
        }
        let row = c.rows[0];
        let commit = c.keep(kept.as_slice());
        let next: Few<Branch> = Few::one(Branch { candidate: 0, row });
        let a = Advance { kept, next, commit };
        proof {
            assert(a@.kept[0] == 0);
            assert(a@.kept.contains(0));
            lemma_chain_commit_ok(c@, a@);
        }
        let _ = state;
        a
    }

    open spec fn output_cut_ok(
        &self,
        q: ReqInput,
        x: ClientOutput,
        outs: Seq<TensorDataV>,
    ) -> bool {
        cut::cut_ok(q, x, outs)
    }

    proof fn lemma_cut_refuses(&self, q: ReqInput) -> (r: (ClientOutput, Seq<TensorDataV>)) {
        cut::lemma_cut_refuses(q)
    }

    open spec fn cut_ok(&self, c: GhostCommit, q: ReqInput, before: nat, x: GhostCut) -> bool {
        token_cut_ok(c, q, before, x)
    }

    fn cut(&self, c: &Commit<'_>, q: &Request, before: u64) -> (x: CommitOutput) {
        proof {
            assert forall|i: int| 0 <= i < c@.outs.len() implies token(
                #[trigger] c@.outs[i],
                2,
            ) by {
                assert(argmax_tokens().contains(c@.outs[i]));
            }
        }
        token_cut(c, q, before, Ghost(2))
    }

    open spec fn log_ok(&self, w: Served, h: Deliveries<()>) -> bool {
        stream_ok(argmax_shape(), w, h)
    }

    proof fn lemma_client_output_ok(&self, w: Served, h: Deliveries<()>, q: ReqId) -> (r: (
        Seq<StepId>,
        Seq<TensorDataV>,
    )) {
        lemma_stream_output_ok(argmax_shape(), w, h, q, 2)
    }

    proof fn lemma_kept_chain(&self, w: Served, h: Deliveries<()>, q: ReqId) {
        lemma_stream_kept(argmax_shape(), w, h, q);
    }

    proof fn lemma_init(&self, w: Served) {
        lemma_stream_init::<()>(argmax_shape(), w);
    }

    proof fn lemma_extend(&self, w: Served, w2: Served, h: Deliveries<()>) {
        lemma_stream_extend(argmax_shape(), w, w2, h);
    }

    proof fn lemma_append(&self, w: Served, h: Deliveries<()>, s: Delivered<()>) {
        reveal(delivered::<()>);
        if s.judged is Some {
            let y = s.judged->0;
            assert(y.c.wf() && selection_ok(y.c, y.advance));
            lemma_token_chain(y.c, y.advance, 2);
        }
        lemma_stream_append(argmax_shape(), w, h, s);
    }

    proof fn lemma_settled(&self, w: Served, w2: Served, h: Deliveries<()>, f: nat) {
        lemma_stream_settled(argmax_shape(), w, w2, h, f);
    }

    proof fn lemma_committed_fed(&self, w: Served, h: Deliveries<()>) {
        assert(keeps_values(argmax_links())) by {
            reveal(keeps_values);
        }
        lemma_stream_fed(argmax_shape(), w, h, optimized_graph(w.d));
    }
}

} // verus!
