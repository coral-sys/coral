//! The step rule [`BlockRefine`]: width 1, so each round is kept; a request goes on from the round
//! just delivered, on the round edge, with the same prompt; the engine feeds nothing back.
use coral_runtime_plugin::plugin::step_rule::Few;
use crate::block::deploy::{words_from, FitWords, FIXED_WORDS};
use crate::block::families::{BlockIds, Unmask};
#[cfg(verus_keep_ghost)]
use crate::block::deploy::{rule_fits_deployment, lemma_fits, params_of};
#[cfg(verus_keep_ghost)]
use crate::block::graph::{node, round_links};
#[cfg(verus_keep_ghost)]
use crate::block::history::*;
#[cfg(verus_keep_ghost)]
use crate::block::ops::unmask_wf;
#[cfg(verus_keep_ghost)]
use crate::block::rule::*;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::ClientOutput;
use coral_plan_ir::data::DeploymentData;
use coral_graph_ir::ids::NodeIx;
use coral_plan_ir::plugin::decode::DecodeSpec;
use coral_plan_ir::plugin::links::Links;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::links::feeds;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::links::LinksV;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::law::operator_semantics_of;
use coral_graph_ir::plugin::list::Named;
use coral_graph_ir::plugin::op::{At, Holds, OpList, PlaceIn};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{ChunkV, ReqId, ReqInput, Served, input_tokens};
use coral_runtime_plugin::plugin::step_rule::*;
use coral_runtime_plugin::plugin::{Chunk, StepOutput, Request, TensorData, TensorRef};
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::TensorDataV;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{Deployment, SemanticsEnv};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{GraphNodeId, StepId, ValueId};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::in_invocation;
use vstd::prelude::*;
use coral_spec::serving::request::Depth;

pub mod answer;

verus! {

/// The block-refinement rule of one deployment, whose op list holds `Unmask` and `BlockIds`; `H`
/// stands for the list and finds them there: the claim speaks of what these two ops mean, so the
/// rule serves no op list without them.
///
/// ```
/// # use coral_decode_rules::block::{families::{BlockIds, Unmask}, BlockRefine};
/// # use coral_plan_ir::plugin::decode::DecodeSpec;
/// coral_graph_ir::operators! {
///     type Ops = [Unmask, BlockIds];
///     struct Held;
/// }
/// fn rule<R: DecodeSpec<Ops>>() {}
/// rule::<BlockRefine<Held>>();
/// ```
///
/// Nor does it accept a hand-written `Holds` whose places are not those of the two ops:
///
/// ```compile_fail,E0277
/// # use coral_decode_rules::block::{families::{BlockIds, Unmask}, BlockRefine};
/// # use coral_graph_ir::plugin::op::{Holds, PlaceIn};
/// # use coral_plan_ir::plugin::decode::DecodeSpec;
/// coral_graph_ir::operators! {
///     type Ops = [Unmask, BlockIds];
///     struct Held;
/// }
/// struct ByHand;
/// impl Holds<Unmask> for ByHand { type Place = PlaceIn<Held, BlockIds>; }
/// impl Holds<BlockIds> for ByHand { type Place = PlaceIn<Held, Unmask>; }
/// fn rule<R: DecodeSpec<Ops>>() {}
/// rule::<BlockRefine<ByHand>>();
/// ```
pub struct BlockRefine<H> {
    /// The most prompt tokens.
    pub context: u32,
    /// The id of an unused prompt place.
    pub pad: u32,
    /// Places of the block.
    pub block: u32,
    /// Token ids, the mask id included.
    pub vocab: u32,
    /// The id of a place not yet filled.
    pub mask: u32,
    /// The least number of filled places after each round, one entry per round.
    pub schedule: Vec<u64>,
    /// The leaf that holds one prompt token.
    pub prompt_node: u64,
    /// The node that joins prompt and block.
    pub ids_node: u64,
    /// The emitted node, an `unmask`.
    pub emit: u64,
    /// Rounds before the last are sent too, unsettled. False unless the deployment asks for it.
    pub early: bool,
    /// Where the op list has the two ops.
    pub ops: core::marker::PhantomData<H>,
}

impl<H> BlockRefine<H> {
    /// The rule's parameters: what its words spell.
    #[verifier::opaque]
    pub open spec fn params(&self) -> BlockParams {
        params_of(rule_words(*self))
    }

    /// The parameters, field by field.
    proof fn lemma_params(&self)
        ensures
            self.params().context == self.context,
            self.params().unmask.block == self.block,
            self.params().unmask.vocab == self.vocab,
            self.params().unmask.mask == self.mask,
            self.params().unmask.schedule == attr_words(self.schedule@),
            self.params().early == self.early,
            self.params().prompt_node == node(self.prompt_node as nat),
            self.params().emit == node(self.emit as nat),
    {
        reveal(BlockRefine::<()>::params);
        reveal(rule_words::<()>);
        reveal(params_of);
        assert(self.params().unmask.schedule =~= attr_words(self.schedule@));
    }

    /// The rule's place in the graph is the one its history speaks of.
    proof fn lemma_shape<
        O: OpList + At<Unmask, PlaceIn<H, Unmask>> + At<BlockIds, PlaceIn<H, BlockIds>>,
    >(&self) where H: Holds<Unmask> + Holds<BlockIds>
        ensures
            (RuleShape {
                links: <Self as DecodeSpec<O>>::links(rule_words(*self)),
                valid: blocks(self.params()),
            }) == block_shape(self.params()),
    {
        self.lemma_params();
        reveal(rule_words::<()>);
    }

    /// The rule's parameters match the graph, by the check at sealing (`rule_checked`).
    proof fn lemma_fits_here<
        O: OpList + At<Unmask, PlaceIn<H, Unmask>> + At<BlockIds, PlaceIn<H, BlockIds>>,
    >(&self, pe: SemanticsEnv, d: Deployment) where H: Holds<Unmask> + Holds<BlockIds>
        requires
            rule_checked::<O, Self>(d, pe, *self),
        ensures
            block_params_ok(d, pe.policy, self.params()) && unmask_wf(self.params().unmask),
    {
        reveal(rule_checked);
        reveal(BlockRefine::<()>::params);
        let p = self.params();
        let dd = choose|dd: DeploymentData|
            #![trigger dd.den()]
            dd.den() == d && pe.policy == operator_semantics_of::<O>(dd.policy.ops@)
                && <Self as DecodeSpec<O>>::matches_deployment(rule_words(*self), dd);
        lemma_fits::<O, PlaceIn<H, Unmask>, PlaceIn<H, BlockIds>>(dd, p);
        reveal(shape_ok);
    }

    /// `out` is a whole block of this rule: as many words as it has places, each an id of the
    /// vocabulary.
    fn is_block(&self, out: &TensorRef<'_>) -> (b: bool)
        requires
            out@.wf(),
        ensures
            b == block_tensor(self.params(), out@),
    {
        proof {
            self.lemma_params();
            reveal(block_tensor);
        }
        let b = out.is_int() && out.shape.len() == 1 && out.shape[0] == self.block as u64;
        assert(b ==> out@.shape =~= seq![self.params().unmask.block]);
        assert(out@.shape == seq![self.params().unmask.block] ==> out@.shape.len() == 1
            && out@.shape[0] == self.block);
        if !b {
            return false;
        }
        let Some(words) = out.words() else { return false };
        let n = words.len();
        let mut i: usize = 0;
        while i < n
            invariant
                i <= n == out@.count(),
                n == words@.len() && words@ == out@.words(),
                self.params().unmask.vocab == self.vocab,
                forall|j: int| 0 <= j < i ==> 0 <= #[trigger] out@.words()[j] < self.vocab,
            decreases n - i,
        {
            let Some(w) = words.word(i) else { return false };
            if w < 0 || w >= self.vocab as i128 {
                proof {
                    reveal(block_tensor);
                }
                assert(!(0 <= out@.words()[i as int] < self.params().unmask.vocab));
                return false;
            }
            i += 1;
        }
        true
    }

    /// Some place of the block `out` is not filled.
    fn has_mask(&self, out: &TensorRef<'_>) -> (b: bool)
        requires
            block_tensor(self.params(), out@),
        ensures
            b == !no_mask(self.params(), out@),
    {
        proof {
            self.lemma_params();
            reveal(block_tensor);
            reveal(no_mask);
        }
        let Some(w) = out.words() else { return false };
        let n = w.len();
        let mut i: usize = 0;
        while i < n
            invariant
                i <= n == out@.count(),
                w@ == out@.words(),
                self.params().unmask.mask == self.mask,
                forall|j: int| 0 <= j < i ==> #[trigger] out@.words()[j] != self.mask,
            decreases n - i,
        {
            if w.word(i) == Some(self.mask as i128) {
                proof {
                    reveal(no_mask);
                }
                assert(out@.words()[i as int] == self.params().unmask.mask);
                return true;
            }
            i += 1;
        }
        false
    }

    /// The prompt fits the graph, and each of its integers is a token.
    fn prompt_fits(&self, t: &TensorRef<'_>) -> (b: bool)
        ensures
            b ==> prompt_ok(self.params(), t@),
    {
        let Some(words) = t.words() else { return false };
        if t.shape.len() != 1 {
            return false;
        }
        let n = words.len();
        if n < 1 || n as u64 > self.context as u64 {
            return false;
        }
        let mut i: usize = 0;
        while i < n
            invariant
                i <= n == t@.count(),
                words@ == t@.words(),
                forall|j: int| 0 <= j < i ==> 0 <= #[trigger] t@.words()[j] < self.vocab,
            decreases n - i,
        {
            let Some(w) = words.word(i) else { return false };
            if w < 0 || w >= self.vocab as i128 {
                return false;
            }
            i += 1;
        }
        proof {
            self.lemma_params();
            reveal(prompt_ok);
        }
        true
    }
}

/// The rule's words, in the order `params_of` reads them.
#[verifier::opaque]
pub open spec fn rule_words<H>(r: BlockRefine<H>) -> Seq<nat> {
    seq![
        if r.early {
            1nat
        } else {
            0nat
        },
        r.context as nat,
        r.pad as nat,
        r.block as nat,
        r.vocab as nat,
        r.mask as nat,
        r.prompt_node as nat,
        r.ids_node as nat,
        r.emit as nat,
    ] + attr_words(r.schedule@)
}

impl<H> Named for BlockRefine<H> {
    open spec fn id() -> Seq<char> {
        "coral/block-refine"@
    }

    fn id_exec() -> (s: &'static str) {
        "coral/block-refine"
    }
}

/// Word `i`, or 0 past the end: a row with too few words names some node, and the check refuses it.
// verus-lint: allow(no-new-open-spec): one word of a row, read as stated
pub open spec fn word_at(w: Seq<nat>, i: int) -> nat {
    if i < w.len() {
        w[i]
    } else {
        0
    }
}

/// `word_at`, executable.
fn word(w: &[u64], i: usize) -> (x: u64)
    ensures
        x == word_at(attr_words(w@), i as int),
{
    if i < w.len() {
        w[i]
    } else {
        0
    }
}

impl<
    O: OpList + At<Unmask, PlaceIn<H, Unmask>> + At<BlockIds, PlaceIn<H, BlockIds>>,
    H: Holds<Unmask> + Holds<BlockIds>,
> DecodeSpec<O> for BlockRefine<H> {
    open spec fn words(&self) -> Seq<nat> {
        rule_words(*self)
    }

    fn of_words(w: &[u64]) -> (r: Option<Self>) {
        if w.len() <= FIXED_WORDS || w[0] > 1 {
            return None;
        }
        let top = u32::MAX as u64;
        if w[1] > top || w[2] > top || w[3] > top || w[4] > top || w[5] > top {
            return None;
        }
        let schedule = words_from(w, FIXED_WORDS);
        let r = BlockRefine {
            context: w[1] as u32,
            pad: w[2] as u32,
            block: w[3] as u32,
            vocab: w[4] as u32,
            mask: w[5] as u32,
            schedule,
            prompt_node: w[6],
            ids_node: w[7],
            emit: w[8],
            early: w[0] == 1,
            ops: core::marker::PhantomData,
        };
        proof {
            reveal(rule_words::<()>);
            assert(rule_words(r) =~= attr_words(w@));
        }
        Some(r)
    }

    open spec fn links(w: Seq<nat>) -> LinksV {
        round_links(node(word_at(w, 6)), node(word_at(w, 8)))
    }

    fn links_exec(w: &[u64]) -> (l: Links) {
        let l = Links {
            across: 0,
            within: 0,
            kept: vec![2],
            input_edge: 2,
            input_node: NodeIx(word(w, 6)),
            input_first: false,
            input_stage: 0,
            first_stage: 1,
            stage: 1,
            fed: false,
            feed: None,
            output: NodeIx(word(w, 8)),
            leaves: Vec::new(),
            load_edge: 1,
            load_stage: 2,
            aux_input_kinds: Vec::new(),
        };
        let ghost v = round_links(
            node(word_at(attr_words(w@), 6)),
            node(word_at(attr_words(w@), 8)),
        );
        proof {
            reveal(round_links);
        }
        assert(l@.kept =~= v.kept);
        assert(l@.leaves =~= v.leaves);
        assert(l@.aux_input_kinds =~= v.aux_input_kinds);
        l
    }

    open spec fn matches_deployment(w: Seq<nat>, d: DeploymentData) -> bool {
        w.len() > FIXED_WORDS && rule_fits_deployment(d, params_of(w))
    }

    fn check_matches_deployment(w: &[u64], d: &DeploymentData) -> (r: Result<(), &'static str>) {
        if w.len() <= FIXED_WORDS {
            return Err("the rule has no schedule");
        }
        FitWords { w }.fits(d)
    }
}

impl<
    O: At<Unmask, PlaceIn<H, Unmask>> + At<BlockIds, PlaceIn<H, BlockIds>>,
    H: Holds<Unmask> + Holds<BlockIds> + Send + Sync,
> StepRule<O> for BlockRefine<H> {
    type ReqState = ();

    open spec fn width(&self) -> nat {
        1
    }

    fn width_exec(&self) -> (n: u32) {
        1
    }

    open spec fn valid_set(&self) -> ISet<TensorDataV> {
        blocks(self.params())
    }

    fn valid(&self, out: &TensorRef<'_>) -> (b: bool) {
        self.is_block(out)
    }

    open spec fn admits_ok(&self, q: ReqInput) -> bool {
        admitted(self.params(), q) && rounds(self.params()) >= 1
    }

    fn admits(&self, q: &Request) -> (b: bool) {
        if q.inputs.len() != 1 || !q.params.is_empty() || self.schedule.is_empty() {
            return false;
        }
        proof {
            self.lemma_params();
        }
        assert(q.den().inputs[0].data == q.inputs@[0].data@);
        self.prompt_fits(&q.inputs[0].data.as_ref())
    }

    /// The prompt's steps, then one step a round.
    open spec fn max_steps(&self, q: ReqInput) -> nat {
        input_tokens(q).len() + rounds(self.params())
    }

    fn max_steps_exec(&self, q: &Request) -> (n: Option<u64>) {
        proof {
            self.lemma_params();
            reveal(prompt_ok);
        }
        assert(q.den().inputs[0].data == q.inputs@[0].data@);
        let words = q.inputs[0].data.shape[0];
        assert(input_tokens(q.den()).len() == words);
        words.checked_add(self.schedule.len() as u64)
    }

    /// The rule draws nothing at random.
    open spec fn client_seed(&self, q: ReqInput) -> Option<u64> {
        None
    }

    fn client_seed_exec(&self, q: &Request) -> (s: Option<u64>) {
        None
    }

    /// The links name no leaf: the graph computes a place's position from the ids.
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
            reveal(round_links);
            reveal(LinksV::names);
        }
        Vec::new()
    }

    proof fn lemma_leaf_named(&self, q: ReqInput, resolved_seed: u64, at: Depth, n: GraphNodeId) {
        reveal(round_links);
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
        assert(false) by {
            reveal(round_links);
        }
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
        assert(false) by {
            reveal(round_links);
        }
        TensorData::of_u32s(&[])
    }

    open spec fn starts_with(&self, q: ReqInput, s: ()) -> bool {
        true
    }

    fn start(&self, q: &Request) {
    }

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
        reveal(round_links);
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
        a.next.len() == 1
    }

    fn commit<'a>(&self, c: &Candidates<'a>, state: &mut ()) -> (a: Advance<'a>) {
        proof {
            reveal(GhostCandidates::wf);
            reveal(selection_ok);
        }
        let kept: Few<u32> = Few::one(0);
        assert(c@.up[0] is None);
        let row = c.rows[0];
        let commit = c.keep(kept.as_slice());
        let next: Few<Branch> = Few::one(Branch { candidate: 0, row });
        assert(kept@[0] == 0u32);
        Advance { kept, next, commit }
    }

    open spec fn output_cut_ok(
        &self,
        q: ReqInput,
        x: ClientOutput,
        outs: Seq<TensorDataV>,
    ) -> bool {
        block_outputs_cut_ok(self.params(), x, outs)
    }

    /// The witness: an output that is called done though nothing was delivered. The cut refuses it.
    proof fn lemma_cut_refuses(&self, q: ReqInput) -> (r: (ClientOutput, Seq<TensorDataV>)) {
        reveal(block_outputs_cut_ok);
        (ClientOutput { chunks: Seq::empty(), done: true }, Seq::empty())
    }

    open spec fn cut_ok(&self, c: GhostCommit, q: ReqInput, before: nat, x: GhostCut) -> bool {
        cut_of_round(self.params(), c, before, x)
    }

    fn cut(&self, c: &Commit<'_>, q: &Request, before: u64) -> (x: CommitOutput) {
        proof {
            self.lemma_params();
            reveal(block_cut_ok);
            reveal(chunk_ok);
        }
        let outs = c.outputs();
        if outs.len() != 1 {
            return CommitOutput { chunk: None, ending: Ending::Failed };
        }
        let out = &outs[0];
        assert(c@.outs[0] == out@ && block_tensor(self.params(), out@));
        let last = before + 1 >= self.schedule.len() as u64;
        if !last && !self.early {
            return CommitOutput { chunk: None, ending: Ending::GoesOn };
        }
        if last && self.has_mask(out) {
            return CommitOutput { chunk: None, ending: Ending::Failed };
        }
        CommitOutput {
            chunk: Some(Chunk { at: 0, data: StepOutput::of(out.to_data()), settled: last }),
            ending: Ending::when_exec(last),
        }
    }

    open spec fn log_ok(&self, w: Served, h: Deliveries<()>) -> bool {
        history_ok(w, self.params(), h)
    }

    proof fn lemma_client_output_ok(&self, w: Served, h: Deliveries<()>, q: ReqId) -> (r: (
        Seq<StepId>,
        Seq<TensorDataV>,
    )) {
        self.lemma_shape::<O>();
        let e = lemma_output_has_entry(h, q);
        lemma_history_ran(self.params(), w, h, e);
        lemma_history_output_ok(w, self.params(), h, q)
    }

    proof fn lemma_kept_chain(&self, w: Served, h: Deliveries<()>, q: ReqId) {
        // No step of this rule is fed a token.
        reveal(round_links);
        assert(!<Self as DecodeSpec<O>>::links(<Self as DecodeSpec<O>>::words(self)).fed);
    }

    proof fn lemma_init(&self, w: Served) {
        reveal(history_ok);
        reveal(request_history_ok);
    }

    proof fn lemma_extend(&self, w: Served, w2: Served, h: Deliveries<()>) {
        reveal(run_extends);
        reveal(records_extend);
        reveal(requests_kept);
        let p = self.params();
        assert forall|i: int| 0 <= i < h.len() implies still_ran(p, w, w2, #[trigger] h[i]) by {
            reveal(still_ran);
            reveal(commit_ran::<()>);
            let s = h[i];
            lemma_history_ran(p, w, h, i);
            assert(same_request(w2.m[s.req], w.m[s.req]));
            assert forall|k: int|
                #![trigger s.commit.steps[k]]
                0 <= k < s.commit.steps.len() implies in_invocation(
                w2.r,
                s.record as int,
                s.commit.steps[k],
            ) && emitted_at(w2.sem, w2.r, s.record, s.commit.steps[k], p.emit, s.commit.outs[k])
                && (s.commit.steps[k].0 < w.r.step_graph.steps.len() ==> same_step(
                w.r,
                w2.r,
                s.commit.steps[k],
            )) by {
                assert(in_invocation(w.r, s.record as int, s.commit.steps[k]));
                assert(w2.r.invocations[s.record as int].steps
                    == w.r.invocations[s.record as int].steps);
                lemma_emitted_extends(
                    w.sem,
                    w.r,
                    w2.r,
                    s.record,
                    s.commit.steps[k],
                    p.emit,
                    s.commit.outs[k],
                );
            }
        }
        lemma_history_moves(p, w, w2, h);
    }

    proof fn lemma_append(&self, w: Served, h: Deliveries<()>, s: Delivered<()>) {
        self.lemma_shape::<O>();
        lemma_history_push(self.params(), w, h, s);
    }

    proof fn lemma_settled(&self, w: Served, w2: Served, h: Deliveries<()>, f: nat) {
        reveal(run_below);
        reveal(requests_cut);
        reveal(entries_in::<()>);
        let p = self.params();
        assert forall|i: int| 0 <= i < h.len() implies still_ran(p, w, w2, #[trigger] h[i]) by {
            reveal(still_ran);
            reveal(commit_ran::<()>);
            let s = h[i];
            lemma_history_ran(p, w, h, i);
            assert(w2.m.contains_key(s.req));
            assert(same_request(w2.m[s.req], w.m[s.req]));
            assert forall|k: int|
                #![trigger s.commit.steps[k]]
                0 <= k < s.commit.steps.len() implies in_invocation(
                w2.r,
                s.record as int,
                s.commit.steps[k],
            ) && emitted_at(w2.sem, w2.r, s.record, s.commit.steps[k], p.emit, s.commit.outs[k])
                && (s.commit.steps[k].0 < w.r.step_graph.steps.len() ==> same_step(
                w.r,
                w2.r,
                s.commit.steps[k],
            )) by {
                assert(in_invocation(w.r, s.record as int, s.commit.steps[k]));
                assert(s.commit.steps[k].0 < w2.r.step_graph.steps.len());
                lemma_record_below(w.r, w2.r, f, s.record as int, s.commit.steps[k]);
                assert(w2.r.invocations[s.record as int] == w.r.invocations[s.record as int]);
                assert(in_invocation(w2.r, s.record as int, s.commit.steps[k]));
                lemma_emitted_below(
                    w.sem,
                    w.r,
                    w2.r,
                    f,
                    s.record,
                    ValueId { step: s.commit.steps[k], node: p.emit },
                    s.commit.outs[k],
                );
            }
        }
        lemma_history_moves(p, w, w2, h);
    }

    /// A round reads the block before it through a window of the graph: no step of this rule is fed
    /// a token (`round_links`). What is left to prove is that the round it reads was kept.
    proof fn lemma_committed_fed(&self, w: Served, h: Deliveries<()>) {
        self.lemma_shape::<O>();
        lemma_rounds_closed(self.params(), w, h);
        assert(!round_links(self.params().prompt_node, self.params().emit).fed) by {
            reveal(round_links);
        }
    }
}

} // verus!
#[cfg(test)]
mod tests {
    use coral_spec::model::value::TensorCodec;
    use super::*;
    use coral_spec::model::value::{RuleIx, WordKindData};
    use coral_runtime_plugin::plugin::NamedTensor;
    use coral_spec::serving::request::ReqId;

    coral_graph_ir::operators! {
        /// An op list with the rule's two ops.
        type Ops = [BlockIds, Unmask];
        /// Where it holds them.
        struct Held;
    }
    type Rule = BlockRefine<Held>;

    fn rule(early: bool) -> Rule {
        BlockRefine {
            context: 2,
            pad: 3,
            block: 3,
            vocab: 3,
            mask: 2,
            schedule: vec![1, 2, 3],
            prompt_node: 0,
            ids_node: 1,
            emit: 14,
            early,
            ops: core::marker::PhantomData,
        }
    }

    fn named(name: &str, words: &[u32]) -> NamedTensor {
        NamedTensor {
            name: name.into(),
            data: TensorData::of_u32s(words),
        }
    }

    fn request(prompt: &[u32], params: Vec<NamedTensor>) -> Request {
        Request {
            inputs: vec![named("prompt", prompt)],
            params,
            rule: RuleIx(0),
        }
    }

    fn valid(out: &TensorData) -> bool {
        <Rule as StepRule<Ops>>::valid(&rule(false), &out.as_ref())
    }

    /// What the client gets of block `out` after `before` rounds: the token ids, whether they are
    /// settled, and the end.
    fn cut(early: bool, out: &[u32], before: u64) -> (Option<(Vec<i128>, bool)>, Ending) {
        let (last, out) = (TensorData::of_u32s(&[2, 2, 2]), TensorData::of_u32s(out));
        assert!(valid(&out));
        let c = Candidates {
            req: ReqId(7),
            last: &[Some(last.as_ref())],
            up: &[None],
            fed: None,
            outs: &[out.as_ref()],
            rows: &[5],
            steps: Ghost::assume_new(),
        };
        let a = <Rule as StepRule<Ops>>::commit(&rule(early), &c, &mut ());
        let next = a.next.as_slice()[0];
        assert_eq!(
            (a.kept.as_slice(), next.candidate, next.row),
            (&[0][..], 0, 5)
        );
        let x =
            <Rule as StepRule<Ops>>::cut(&rule(early), &a.commit, &request(&[0], vec![]), before);
        let words = |t: StepOutput| (0..3).filter_map(|i| t.as_ref().words()?.word(i)).collect();
        (x.chunk.map(|c| (words(c.data), c.settled)), x.ending)
    }

    #[test]
    fn earlier_rounds_are_sent_unsettled_only_if_the_deployment_says_so() {
        assert_eq!(
            cut(true, &[2, 2, 1], 0),
            (Some((vec![2, 2, 1], false)), Ending::GoesOn)
        );
        assert_eq!(cut(false, &[2, 2, 1], 0), (None, Ending::GoesOn));
    }

    #[test]
    fn the_last_round_is_settled_and_ends_the_request() {
        assert_eq!(
            cut(false, &[0, 1, 1], 2),
            (Some((vec![0, 1, 1], true)), Ending::Done)
        );
    }

    #[test]
    fn a_last_block_that_still_has_a_mask_is_not_sent_and_the_request_fails() {
        assert_eq!(cut(true, &[0, 2, 1], 2), (None, Ending::Failed));
    }

    #[test]
    fn an_output_of_another_size_is_not_valid() {
        assert!(!valid(&TensorData::of_u32s(&[0, 1])));
    }

    #[test]
    fn a_number_that_is_no_id_of_the_vocabulary_makes_a_block_not_valid() {
        let of = |words: [i64; 3]| {
            let bytes = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            valid(&TensorData {
                codec: TensorCodec::Int(WordKindData::I64),
                shape: vec![3],
                bytes,
            })
        };
        assert!(of([0, 1, 2]), "the mask is an id too");
        assert!(
            !of([-2, -2, -2]),
            "what a kernel writes that has no finite logits"
        );
        assert!(!of([0, 1, -1]) && !of([3, 0, 1]), "one place is enough");
        assert!(
            !valid(&TensorData::of_u32s(&[0, 1, u32::MAX])),
            "a negative number in an unsigned format"
        );
    }

    #[test]
    fn a_request_gives_a_prompt_that_fits_and_no_parameter() {
        let admits = |q: Request| <Rule as StepRule<Ops>>::admits(&rule(false), &q);
        assert!(admits(request(&[0, 1], vec![])));
        assert!(!admits(request(&[], vec![])));
        assert!(!admits(request(&[0, 1, 0], vec![])));
        assert!(!admits(request(&[3], vec![])));
        assert!(!admits(request(&[0], vec![named("stop", &[1])])));
        assert!(!admits(Request {
            inputs: vec![],
            params: vec![],
            rule: RuleIx(0)
        }));
    }

    #[test]
    fn the_links_are_those_of_the_words() {
        let l = <Rule as DecodeSpec<Ops>>::links_exec(&[0, 2, 3, 3, 3, 2, 4, 5, 6, 1, 2, 3]);
        assert_eq!(
            (l.input_node, l.output, l.input_first, l.fed),
            (NodeIx(4), NodeIx(6), false, false)
        );
        assert!(l.leaves.is_empty());
    }
}
