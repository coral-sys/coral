//! **`SampleOne`**: the token rule. Each step samples one token. A record adds one step to a
//! request. That step is fed the token committed before it, or reads that token through a window or
//! on the device. The step is kept, and the request continues from it.
//!
//! **A server with draft tokens uses the same rule with one more word: the most steps of a record**
//! (`steps_in`), which are for the last token and the draft tokens after it. The steps before the
//! first draft token that does not match are kept (`counted`), and the host feeds every step.
//! Without that word a record adds one step. So one serving root serves both, and what this module
//! says of one step holds for a server whose words do not name more.
//!
//! Its words: the sixteen link words (`rule`), the vocabulary, the kinds of auxiliary input, and
//! the most steps of a record where that is two or more. Its history is the token stream's
//! (`stream`), with one step an entry for a rule of one step. A client can tell from its tokens
//! that there were draft tokens by one thing alone: a chunk may have several tokens. A rule of one
//! step sends one token a chunk (`cut::one_by_one`).
use crate::token::rule::*;
use crate::token::counted::*;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::ClientOutput;
#[cfg(verus_keep_ghost)]
use crate::token::cut;
use coral_op_dense::feed_token::FeedToken;
use coral_op_dense::sample::{Sample, MAX_VOCAB};
#[cfg(verus_keep_ghost)]
use crate::token::stream::*;
use crate::token::shared::*;
use coral_plan_ir::data::DeploymentData;
use coral_graph_ir::ids::NodeIx;
use coral_plan_ir::plugin::decode::DecodeSpec;
use coral_plan_ir::plugin::links::Links;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::links::LinksV;
use coral_graph_ir::plugin::list::Named;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
use coral_graph_ir::plugin::op::{At, Holds, OpList, PlaceIn};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::serving::seal::rule_served;
use coral_runtime_plugin::plugin::step_rule::*;
use coral_runtime_plugin::plugin::{Request, TensorData, TensorRef};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::checkpoint::nats;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::data::reference_node_id;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{ReqId, ReqInput, Served};
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::TensorDataV;
#[cfg(verus_keep_ghost)]
use crate::token::values::*;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::derived_links::{lemma_feeding_op, output_kept};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::law::operator_semantics_of;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::{clean, ok_values, Tensor};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::input_ids;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{optimized_graph, Deployment, SemanticsEnv};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{GraphNodeId, StepId};
use vstd::prelude::*;
use coral_spec::serving::request::Depth;

pub mod answer;

verus! {

/// How many words `SampleOne` takes for a model without auxiliary inputs and with one step a
/// record: the link words, then the vocabulary. The kinds of auxiliary input that a request may
/// have follow them (`rule::kind_count`), and then the most steps of a record, where there may be
/// more than one (`rule::steps_in`).
pub const SAMPLE_ONE_WORDS: usize = 17;

/// The index of the vocabulary among the words: it follows the link words.
pub const VOCAB_WORD: usize = 16;

/// **The vocabulary that sample-one words `w` name**, if `w` are words that the rule takes, else
/// `None`. The rule takes seventeen words, or more if what follows is whole, well-formed kinds of
/// auxiliary input and a well-formed number of steps, with a vocabulary of 1 to `MAX_VOCAB` tokens.
/// A frontend that serves this rule uses this function to read its vocabulary from the deployment's
/// decode table, so the number has one source. `of_words` takes the same words.
pub fn vocab_of_words(w: &[u64]) -> (r: Option<u32>)
    ensures
        r is Some == (whole_kinds(w@.len()) && kinds_written(attr_words(w@)) && steps_written(
            attr_words(w@),
        ) && 1 <= w@[VOCAB_WORD as int] <= MAX_VOCAB),
        r is Some ==> r->0 as u64 == w@[VOCAB_WORD as int],
{
    if !check_whole_kinds(w.len()) || !check_kinds_well_formed(w) || parse_max_steps(w).is_none()
        || w[VOCAB_WORD] < 1 || w[VOCAB_WORD] > MAX_VOCAB {
        return None;
    }
    Some(w[VOCAB_WORD] as u32)
}

/// The token rule over the op list `O`, which holds the ops `Sample` and `FeedToken` (a plan need
/// not have the second). `H` stands for the list and finds them there ([`Holds`]).
///
/// ```
/// # use coral_decode_rules::token::sample_one::SampleOne;
/// # use coral_op_dense::{feed_token::FeedToken, leaf::Weight, sample::Sample};
/// # use coral_plan_ir::plugin::decode::DecodeSpec;
/// coral_graph_ir::operators! {
///     type Ops = [Weight, Sample, FeedToken];
///     struct Held;
/// }
/// fn rule<R: DecodeSpec<Ops>>() {}
/// rule::<SampleOne<Ops, Held>>();
/// ```
///
/// The positions of another list do not compile:
///
/// ```compile_fail,E0277
/// # use coral_decode_rules::token::sample_one::SampleOne;
/// # use coral_op_dense::{feed_token::FeedToken, leaf::Weight, sample::Sample};
/// # use coral_plan_ir::plugin::decode::DecodeSpec;
/// coral_graph_ir::operators! {
///     type Ops = [Weight, Sample, FeedToken];
///     struct Held;
/// }
/// coral_graph_ir::operators! {
///     type Turned = [Sample, Weight, FeedToken];
///     struct TurnedHeld;
/// }
/// fn rule<R: DecodeSpec<Ops>>() {}
/// rule::<SampleOne<Ops, TurnedHeld>>();
/// ```
///
/// Nor does a list without `FeedToken`:
///
/// ```compile_fail,E0277
/// # use coral_decode_rules::token::sample_one::SampleOne;
/// # use coral_op_dense::{leaf::Weight, sample::Sample};
/// # use coral_plan_ir::plugin::decode::DecodeSpec;
/// coral_graph_ir::operators! {
///     type Ops = [Weight, Sample];
///     struct Held;
/// }
/// fn rule<R: DecodeSpec<Ops>>() {}
/// rule::<SampleOne<Ops, Held>>();
/// ```
pub struct SampleOne<O: OpList, H> {
    w: Vec<u64>,
    _ops: core::marker::PhantomData<(O, H)>,
    /// The most steps of a record, as the words say.
    steps: u32,
}

impl<O: OpList, H> SampleOne<O, H> {
    /// At least seventeen words with whole kinds, a well-formed number of steps, which `steps`
    /// holds, and a vocabulary of 1 to `MAX_VOCAB` tokens.
    #[verifier::type_invariant]
    spec fn inv(self) -> bool {
        whole_kinds(self.w@.len()) && steps_written(attr_words(self.w@)) && self.steps == steps_in(
            attr_words(self.w@),
        ) && 1 <= self.w@[VOCAB_WORD as int] <= MAX_VOCAB
    }

    /// The vocabulary.
    pub closed spec fn vocab(&self) -> nat {
        self.w@[VOCAB_WORD as int] as nat
    }

    /// The outputs it keeps: tokens of its vocabulary.
    pub closed spec fn tokens(&self) -> ISet<TensorDataV> {
        ISet::new(|t: TensorDataV| token(t, self.vocab()))
    }
}

impl<O: OpList, H> Named for SampleOne<O, H> {
    closed spec fn id() -> Seq<char> {
        "coral/sample-one"@
    }

    fn id_exec() -> (s: &'static str) {
        "coral/sample-one"
    }
}

impl<
    O: OpList + At<Sample, PlaceIn<H, Sample>> + At<FeedToken, PlaceIn<H, FeedToken>>,
    H: Holds<Sample> + Holds<FeedToken>,
> DecodeSpec<O> for SampleOne<O, H> {
    closed spec fn words(&self) -> Seq<nat> {
        attr_words(self.w@)
    }

    fn of_words(w: &[u64]) -> (r: Option<Self>) {
        vocab_of_words(w)?;
        let steps = parse_max_steps(w)?;
        let r = SampleOne { w: copy_words(w), _ops: core::marker::PhantomData, steps };
        Some(r)
    }

    closed spec fn links(w: Seq<nat>) -> LinksV {
        token_links(w)
    }

    fn links_exec(w: &[u64]) -> (l: Links) {
        token_links_exec(w)
    }

    /// There are at least seventeen words. The kinds of auxiliary input and the number of steps are
    /// well formed, and no placeholder token is a token of the vocabulary. The output node is a
    /// `coral/sample` op over the rule's vocabulary, and reads the rule's settings leaf and
    /// position leaf.
    ///
    /// With a feed edge, the node that joins a step's two tokens is a `coral/feed-word` op over the
    /// same vocabulary, and no kind has placeholder tokens: that op turns every integer outside the
    /// vocabulary into token 0. With more than one step a record, the engine puts the tokens in
    /// (word 7) and no step reads its token on the device (word 13), since a draft token can only
    /// be judged by the token that was put in.
    ///
    /// The library checks the rest of the links (`links_ok`) for every rule.
    closed spec fn matches_deployment(w: Seq<nat>, d: DeploymentData) -> bool {
        &&& whole_kinds(w.len()) && kinds_written(w) && places_apart(w, w[VOCAB_WORD as int])
        &&& emits_sample(d, w[8], w[VOCAB_WORD as int]) && samples_own(d, w[8], w[10], w[9])
        &&& w[13] != 0 ==> joins_fed_token(d, w[15], w[VOCAB_WORD as int]) && no_placeholder_tokens(
            w,
        )
        &&& steps_written(w) && (steps_in(w) > 1 ==> w[7] != 0 && w[13] == 0)
    }

    fn check_matches_deployment(w: &[u64], d: &DeploymentData) -> (r: Result<(), &'static str>) {
        if !check_whole_kinds(w.len()) {
            return Err(
                "sample-one takes seventeen words: sixteen link words, then the vocabulary; fourteen more for each kind of value, four kinds at most; and the most steps of a record",
            );
        }
        let Some(steps) = parse_max_steps(w) else {
            return Err(
                "the most steps of a record stand behind the other words where they are two or more, up to 65535",
            );
        };
        if steps > 1 && (w[7] == 0 || w[13] != 0) {
            return Err(
                "with draft tokens the host puts every token in, and no step takes one from the device",
            );
        }
        if !check_kinds_well_formed(w) {
            return Err(
                "the words of a kind of value: a number format, a number of dimensions or a flag that there is none of, or a word where the kind has nothing to say",
            );
        }
        if !check_placeholders_outside_vocab(w, w[VOCAB_WORD]) {
            return Err("a placeholder token for a row of a value is a token of the vocabulary");
        }
        if w[13] != 0 && !check_no_placeholder_tokens(w) {
            return Err(
                "a step may take its token from the device, where a placeholder token for a row of a value would become token 0",
            );
        }
        emits_sample_check(d, w[8], w[VOCAB_WORD])?;
        samples_own_check(d, w[8], w[10], w[9])?;
        feed_op_check(d, w, w[VOCAB_WORD])
    }
}

impl<
    O: OpList + At<Sample, PlaceIn<H, Sample>> + At<FeedToken, PlaceIn<H, FeedToken>> + Send + Sync,
    H: Holds<Sample> + Holds<FeedToken> + Send + Sync,
> StepRule<O> for SampleOne<O, H> {
    type ReqState = ();

    closed spec fn width(&self) -> nat {
        steps_in(self.words())
    }

    fn width_exec(&self) -> (n: u32) {
        proof {
            use_type_invariant(self);
            lemma_steps_written(self.words());
        }
        self.steps
    }

    closed spec fn valid_set(&self) -> ISet<TensorDataV> {
        self.tokens()
    }

    fn valid(&self, out: &TensorRef<'_>) -> (b: bool) {
        proof {
            use_type_invariant(self);
        }
        match one_word(out) {
            Some(w) => 0 <= w && w < self.w[VOCAB_WORD] as i128,
            None => false,
        }
    }

    /// A request with good parameters whose prompt is tokens of the vocabulary or, for a model with
    /// kinds of auxiliary input, placeholder tokens that stand for a row of one.
    closed spec fn admits_ok(&self, q: ReqInput) -> bool {
        params_ok(q) && if kind_count(self.words()) == 0 {
            prompt_tokens(q, self.vocab())
        } else {
            prompt_tokens_or_placeholders(q, self.vocab(), token_links(self.words()))
        }
    }

    fn admits(&self, q: &Request) -> (b: bool) {
        proof {
            use_type_invariant(self);
        }
        if !params_check(q) {
            return false;
        }
        if count_kinds(self.w.as_slice()) == 0 {
            prompt_check(q, self.w[VOCAB_WORD])
        } else {
            prompt_tokens_or_placeholders_check(
                q,
                self.w[VOCAB_WORD],
                &token_links_exec(self.w.as_slice()),
            )
        }
    }

    closed spec fn max_steps(&self, q: ReqInput) -> nat {
        token_max_steps(q)
    }

    fn max_steps_exec(&self, q: &Request) -> (n: Option<u64>) {
        token_max_steps_exec(q)
    }

    closed spec fn client_seed(&self, q: ReqInput) -> Option<u64> {
        token_client_seed(q)
    }

    fn client_seed_exec(&self, q: &Request) -> (s: Option<u64>) {
        token_client_seed_exec(q)
    }

    closed spec fn place_leaf(&self, at: Depth, n: GraphNodeId) -> TensorDataV {
        token_place_leaf(token_links(self.words()), at)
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

    /// A leaf by place holds one integer, the position. A leaf by request holds seven, the
    /// settings.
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
        assert(nats(s@) =~= self.leaf_shape(reference_node_id(n.0), by_place));
        s
    }

    proof fn lemma_leaf_named(&self, q: ReqInput, resolved_seed: u64, at: Depth, n: GraphNodeId) {
        lemma_token_place_leaf(token_links(self.words()), at);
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
        lemma_token_place_leaf(token_links(self.words()), a);
        lemma_token_place_leaf(token_links(self.words()), b);
        // Said here, so that a position that reads another edge is refused here, and not only at
        // the trait.
        assert(<Self as StepRule<O>>::place_leaf(self, a, n) == <Self as StepRule<O>>::place_leaf(
            self,
            b,
            n,
        ));
    }

    fn place_leaf_exec(&self, on: &Depths, at: Ghost<Depth>, n: NodeIx) -> (t: TensorData) {
        proof {
            lemma_token_place_leaf(token_links(self.words()), at@);
        }
        position_exec(on.input)
    }

    fn place_rises_exec(
        &self,
        on: &Depths,
        at: Ghost<spec_fn(int) -> Depth>,
        n: NodeIx,
        steps: usize,
    ) -> (x: Option<u32>) {
        if on.input > i32::MAX as u64 || steps > i32::MAX as usize - on.input as usize {
            return None;
        }
        proof {
            assert forall|k: int| 0 <= k < steps implies {
                let t = <Self as StepRule<O>>::place_leaf(
                    self,
                    #[trigger] at@(k),
                    reference_node_id(n.0),
                );
                t.wf() && t.codec is Int && t.words() == seq![on.input + k]
            } by {
                lemma_token_place_leaf(token_links(self.words()), at@(k));
                lemma_position((on.input + k) as nat);
            }
        }
        Some(on.input as u32)
    }

    fn is_place(&self, n: NodeIx) -> (r: bool) {
        proof {
            assert forall|at: Depth|
                at(token_links(self.words()).input_edge) <= u32::MAX implies is_word(
                #[trigger] <Self as StepRule<O>>::place_leaf(self, at, reference_node_id(n.0)),
                at(token_links(self.words()).input_edge) as int,
            ) by {
                lemma_token_place_leaf(token_links(self.words()), at);
                lemma_position(at(token_links(self.words()).input_edge));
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

    closed spec fn starts_with(&self, q: ReqInput, s: ()) -> bool {
        true
    }

    fn start(&self, q: &Request) {
    }

    /// The first step takes in the last token that the client got. A draft token may be any token
    /// of the vocabulary: the commit keeps its step only if it and all draft tokens before it
    /// match.
    closed spec fn feed_ok(
        &self,
        last: Seq<Option<TensorDataV>>,
        up: Seq<Option<u32>>,
        fed: Seq<TensorDataV>,
    ) -> bool {
        token_feed_ok(last, up, fed, self.vocab())
    }

    proof fn lemma_feed_meaning(
        &self,
        last: Seq<Option<TensorDataV>>,
        up: Seq<Option<u32>>,
        fed: Seq<TensorDataV>,
        cx: coral_spec::model::eval::CodecEnv,
        j: int,
    ) {
        lemma_token_feed(last, up, fed, self.vocab(), j);
        lemma_same_words_meaning(last[j]->0, fed[j], cx);
    }

    /// The joining node of the graph that runs has the op that the links name, which is
    /// `coral/feed-word` (`matches_deployment`).
    proof fn lemma_join_either(
        &self,
        pe: SemanticsEnv,
        d: Deployment,
        join: GraphNodeId,
        x: Tensor,
        y: Tensor,
        v: Tensor,
    ) {
        let (w, l) = (self.words(), token_links(self.words()));
        reveal(rule_checked);
        lemma_feeding_op(d.reference_graph, d.cert, l, join);
        let dd = choose|dd: DeploymentData|
            #![trigger dd.den()]
            dd.den() == d && pe.policy == operator_semantics_of::<O>(dd.policy.ops@)
                && Self::matches_deployment(w, dd);
        lemma_token_links(w);
        lemma_join_either_at::<O, PlaceIn<H, FeedToken>>(dd, w[15], w[VOCAB_WORD as int], x, y, v);
    }

    fn feed_check(
        &self,
        last: &[Option<TensorRef<'_>>],
        up: &[Option<u32>],
        fed: &[TensorRef<'_>],
    ) -> (ok: bool) {
        proof {
            use_type_invariant(self);
        }
        token_feed_check(last, up, fed, self.w[VOCAB_WORD])
    }

    closed spec fn commit_ok(
        &self,
        c: GhostCandidates,
        a: GhostAdvance,
        before: (),
        after: (),
    ) -> bool {
        counted_commit_ok(c, a)
    }

    fn commit<'a>(&self, c: &Candidates<'a>, state: &mut ()) -> (a: Advance<'a>) {
        proof {
            use_type_invariant(self);
            lemma_steps_written(self.words());
        }
        let (_, many) = outputs(c);
        keep_first(c, many)
    }

    /// Each output is a token. The client gets the tokens in order, no more than it asked for and
    /// none after a stop token, and is told that its answer is complete exactly when it is. Under a
    /// rule of one step it gets them one at a time.
    open spec fn output_cut_ok(
        &self,
        q: ReqInput,
        x: ClientOutput,
        outs: Seq<TensorDataV>,
    ) -> bool {
        cut::cut_ok(q, x, outs) && cut::done_when_whole(q, x) && (steps_in(self.words()) == 1
            ==> cut::one_by_one(x))
    }

    proof fn lemma_cut_refuses(&self, q: ReqInput) -> (r: (ClientOutput, Seq<TensorDataV>)) {
        let r = cut::lemma_cut_refuses(q);
        assert(!<Self as StepRule<O>>::output_cut_ok(self, q, r.0, r.1));
        r
    }

    closed spec fn cut_ok(&self, c: GhostCommit, q: ReqInput, before: nat, x: GhostCut) -> bool {
        token_cut_ok(c, q, before, x)
    }

    fn cut(&self, c: &Commit<'_>, q: &Request, before: u64) -> (x: CommitOutput) {
        proof {
            use_type_invariant(self);
            assert forall|i: int| 0 <= i < c@.outs.len() implies token(
                #[trigger] c@.outs[i],
                self.vocab(),
            ) by {
                assert(self.tokens().contains(c@.outs[i]));
            }
        }
        token_cut(c, q, before, Ghost(self.vocab()))
    }

    closed spec fn read_ok(&self, q: ReqInput, x: AdmissionValues) -> bool {
        request_limits_match(q, x)
    }

    fn read_at_admission(&self, q: &Request) -> (x: Option<AdmissionValues>) {
        read_params(q)
    }

    fn cut_read(
        &self,
        c: &Commit<'_>,
        q: &Request,
        read: &Option<AdmissionValues>,
        before: u64,
    ) -> (x: CommitOutput) {
        proof {
            use_type_invariant(self);
            assert forall|i: int| 0 <= i < c@.outs.len() implies token(
                #[trigger] c@.outs[i],
                self.vocab(),
            ) by {
                assert(self.tokens().contains(c@.outs[i]));
            }
        }
        match read {
            Some(x) => token_cut_read(c, q, x, before, Ghost(self.vocab())),
            None => token_cut(c, q, before, Ghost(self.vocab())),
        }
    }

    closed spec fn log_ok(&self, w: Served, h: Deliveries<()>) -> bool {
        stream_ok(RuleShape { links: token_links(self.words()), valid: self.tokens() }, w, h) && (
        steps_in(self.words()) == 1 ==> steps_alone(h))
    }

    proof fn lemma_client_output_ok(&self, w: Served, h: Deliveries<()>, q: ReqId) -> (r: (
        Seq<StepId>,
        Seq<TensorDataV>,
    )) {
        let i = lemma_output_has_entry(h, q);
        lemma_stream_requests(
            RuleShape { links: token_links(self.words()), valid: self.tokens() },
            w,
            h,
            i,
        );
        if steps_in(self.words()) == 1 {
            lemma_stream_one_by_one(
                RuleShape { links: token_links(self.words()), valid: self.tokens() },
                w,
                h,
                q,
            );
        }
        lemma_stream_output_ok(
            RuleShape { links: token_links(self.words()), valid: self.tokens() },
            w,
            h,
            q,
            self.vocab(),
        )
    }

    proof fn lemma_kept_chain(&self, w: Served, h: Deliveries<()>, q: ReqId) {
        lemma_stream_kept(
            RuleShape { links: token_links(self.words()), valid: self.tokens() },
            w,
            h,
            q,
        );
    }

    proof fn lemma_init(&self, w: Served) {
        lemma_stream_init::<()>(
            RuleShape { links: token_links(self.words()), valid: self.tokens() },
            w,
        );
        reveal(steps_alone::<()>);
    }

    proof fn lemma_extend(&self, w: Served, w2: Served, h: Deliveries<()>) {
        lemma_stream_extend(
            RuleShape { links: token_links(self.words()), valid: self.tokens() },
            w,
            w2,
            h,
        );
    }

    proof fn lemma_append(&self, w: Served, h: Deliveries<()>, s: Delivered<()>) {
        reveal(delivered::<()>);
        if s.judged is Some {
            let y = s.judged->0;
            assert(y.c.wf() && selection_ok(y.c, y.advance));
            lemma_counted_commit(y.c, y.advance);
            lemma_token_chain(y.c, y.advance, self.vocab());
            lemma_commit_ends(y.c, y.advance);
        }
        lemma_stream_append(
            RuleShape { links: token_links(self.words()), valid: self.tokens() },
            w,
            h,
            s,
        );
        if steps_in(self.words()) == 1 {
            lemma_alone_append(
                RuleShape { links: token_links(self.words()), valid: self.tokens() },
                w,
                h,
                s,
            );
        }
    }

    proof fn lemma_settled(&self, w: Served, w2: Served, h: Deliveries<()>, f: nat) {
        lemma_stream_settled(
            RuleShape { links: token_links(self.words()), valid: self.tokens() },
            w,
            w2,
            h,
            f,
        );
    }

    proof fn lemma_committed_fed(&self, w: Served, h: Deliveries<()>) {
        lemma_token_links_kept(self.words());
        lemma_token_links_input_first();
        lemma_stream_fed(
            RuleShape { links: token_links(self.words()), valid: self.tokens() },
            w,
            h,
            optimized_graph(w.d),
        );
    }
}

impl<
    O: OpList + At<Sample, PlaceIn<H, Sample>> + At<FeedToken, PlaceIn<H, FeedToken>> + Send + Sync,
    H: Holds<Sample> + Holds<FeedToken> + Send + Sync,
> SampleOne<O, H> {
    /// A record adds at most as many steps to a request as the rule's words say. This is for a
    /// reader outside this module.
    pub proof fn lemma_width(&self)
        ensures
            <Self as StepRule<O>>::width(self) == steps_in(self.words()),
    {
    }

    /// What the rule reads of a deployment and a request, for a reader outside this module. Its
    /// links are those of its words (`lemma_token_links`). It admits only requests with good
    /// parameters, and where its words name no kind of auxiliary input, exactly those whose prompt
    /// is tokens of the vocabulary. Its two leaves are the position on the input edge and the
    /// request's settings.
    pub proof fn lemma_reads(&self)
        ensures
            forall|w: Seq<nat>| #[trigger] <Self as DecodeSpec<O>>::links(w) == token_links(w),
            kind_count(self.words()) == 0 ==> forall|q: ReqInput| #[trigger]
                <Self as StepRule<O>>::admits_ok(self, q) == (params_ok(q) && prompt_tokens(
                    q,
                    self.vocab(),
                )),
            forall|q: ReqInput| #[trigger]
                <Self as StepRule<O>>::admits_ok(self, q) ==> params_ok(q),
            self.words().len() >= SAMPLE_ONE_WORDS ==> self.vocab()
                == self.words()[VOCAB_WORD as int],
            forall|q: ReqInput| #[trigger]
                <Self as StepRule<O>>::client_seed(self, q) == token_client_seed(q),
            forall|at: Depth, n: GraphNodeId| #[trigger]
                <Self as StepRule<O>>::place_leaf(self, at, n) == position(
                    at(token_links(self.words()).input_edge),
                ),
            forall|q: ReqInput, sd: u64, at: Depth, n: GraphNodeId| #[trigger]
                <Self as StepRule<O>>::request_leaf(self, q, sd, at, n) == settings(q, sd),
    {
        assert forall|at: Depth, n: GraphNodeId| #[trigger]
            <Self as StepRule<O>>::place_leaf(self, at, n) == position(
                at(token_links(self.words()).input_edge),
            ) by {
            lemma_token_place_leaf(token_links(self.words()), at);
        }
    }

    /// The outputs it keeps are the tokens of its vocabulary, for a reader outside this module.
    pub proof fn lemma_keeps_tokens(&self)
        ensures
            forall|t: TensorDataV| #[trigger]
                <Self as StepRule<O>>::valid_set(self).contains(t) == token(t, self.vocab()),
    {
    }

    /// **What the rule keeps, how it is fed and cut, and its history are those of the token rules**
    /// (`shared`, `stream`), which hold for any number of steps a record.
    pub proof fn lemma_is_token_stream(&self)
        ensures
            <Self as StepRule<O>>::valid_set(self) == self.tokens(),
            forall|t: TensorDataV| #[trigger] self.tokens().contains(t) ==> token(t, self.vocab()),
            forall|last: Seq<Option<TensorDataV>>, up: Seq<Option<u32>>, fed: Seq<TensorDataV>|
             #[trigger]
                <Self as StepRule<O>>::feed_ok(self, last, up, fed) ==> token_feed_ok(
                    last,
                    up,
                    fed,
                    self.vocab(),
                ),
            forall|q: ReqInput| #[trigger]
                <Self as StepRule<O>>::max_steps(self, q) == token_max_steps(q),
            forall|c: GhostCommit, q: ReqInput, before: nat, x: GhostCut| #[trigger]
                <Self as StepRule<O>>::cut_ok(self, c, q, before, x) == token_cut_ok(
                    c,
                    q,
                    before,
                    x,
                ),
            forall|w: Served, h: Deliveries<()>| #[trigger]
                <Self as StepRule<O>>::log_ok(self, w, h) == (stream_ok(
                    RuleShape { links: token_links(self.words()), valid: self.tokens() },
                    w,
                    h,
                ) && (steps_in(self.words()) == 1 ==> steps_alone(h))),
    {
    }

    /// **Two rules with the same words are one rule for the claim**: the links, the vocabulary, the
    /// leaves, what the rule admits, its seed and its cut are functions of the words. So whoever
    /// knows the words, from the plan's file, knows the rule. This would be false of a rule with a
    /// field that its words do not show.
    pub proof fn lemma_words_decide(a: Self, b: Self, links: LinksV)
        requires
            a.words() == b.words(),
        ensures
            rule_served::<O, Self>(a, links) == rule_served::<O, Self>(b, links),
    {
        let (v, w) = (a.w@, b.w@);
        assert(<Self as DecodeSpec<O>>::words(&a) == attr_words(v) && <Self as DecodeSpec<
            O,
        >>::words(&b) == attr_words(w));
        assert(attr_words(v).len() == v.len() && attr_words(w).len() == w.len());
        assert forall|i: int| 0 <= i < v.len() implies v[i] == w[i] by {
            assert(attr_words(v)[i] == v[i] as nat && attr_words(w)[i] == w[i] as nat);
        }
        assert(v =~= w);
        reveal(rule_served);
        let (x, y) = (rule_served::<O, Self>(a, links), rule_served::<O, Self>(b, links));
        assert(x.valid =~= y.valid);
        assert(x.place =~= y.place);
        assert(x.request =~= y.request);
        assert(x.admits =~= y.admits);
        assert(x.seed =~= y.seed);
        assert(x.cut =~= y.cut);
    }

    /// **A history of first outputs is one of this rule's** (`lemma_first_outputs`): one entry a
    /// request, each a token of the vocabulary at the request's first output step, which ran and
    /// was emitted, cut as the token cut says.
    pub proof fn lemma_first_outputs_log(&self, w: Served, h: Deliveries<()>)
        requires
            self.words().len() == SAMPLE_ONE_WORDS,
            forall|i: int, j: int|
                0 <= i < j < h.len() ==> (#[trigger] h[i]).req != (#[trigger] h[j]).req,
            forall|i: int|
                #![trigger h[i]]
                0 <= i < h.len() ==> {
                    &&& w.m.contains_key(h[i].req) && h[i].judged is None
                    &&& h[i].commit.steps == seq![StepId(w.m[h[i].req].first_out)]
                    &&& h[i].commit.outs.len() == 1 && token(
                        h[i].commit.outs[0],
                        self.words()[VOCAB_WORD as int],
                    )
                    &&& commit_ran(w.sem, w.r, token_links(self.words()).output, h[i])
                    &&& token_cut_ok(h[i].commit, w.m[h[i].req].input, 0, h[i].cut)
                },
        ensures
            <Self as StepRule<O>>::log_ok(self, w, h),
    {
        assert(self.words()[VOCAB_WORD as int] == self.vocab());
        reveal(steps_alone::<()>);
        lemma_first_outputs(
            RuleShape { links: token_links(self.words()), valid: self.tokens() },
            w,
            h,
        );
    }
}

/// **The rule's seventeen words fit a deployment** if they name no feed edge and the output node is
/// a `coral/sample` op over their vocabulary that reads their two leaves. This is for a reader
/// outside this module.
pub proof fn lemma_matches_deployment<
    O: OpList + At<Sample, PlaceIn<H, Sample>> + At<FeedToken, PlaceIn<H, FeedToken>>,
    H: Holds<Sample> + Holds<FeedToken>,
>(w: Seq<nat>, d: DeploymentData)
    requires
        w.len() == SAMPLE_ONE_WORDS && w[13] == 0,
        emits_sample(d, w[8], w[VOCAB_WORD as int]) && samples_own(d, w[8], w[10], w[9]),
    ensures
        <SampleOne<O, H> as DecodeSpec<O>>::matches_deployment(w, d),
{
    lemma_no_places(w, w[VOCAB_WORD as int]);
    lemma_one_step(w);
}

} // verus!
