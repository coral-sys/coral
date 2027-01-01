//! **The deployment's policy, codecs and step rule as plan data gives them**: rows of ids and
//! words, read over a list of linked plugins. So the checks that the plan verifier makes of a step
//! rule can be asked of this deployment.
//!
//! The op list has three families. `RunOp` is every op of the run but the sampler, one for each
//! value of its word; its meaning is the one that `serve_run` writes out. The sampler is the served
//! op `coral/sample`, over two tokens. The step rule is the served rule `coral/sample-one`, with
//! the words of `claim`. It asks for the third, `coral/feed-word`, of which the run has no op.
//!
//! What is shown, for every plan data that denotes the deployment and has these rows (`says_run`):
//!
//! | Fact | Lemma |
//! |---|---|
//! | the run's policy and codecs are the ones that the rows give; so is the whole environment | `lemma_run_env` |
//! | every decode row fits the graph and the deployment (`decode_ok`), and no two ops share an id | `lemma_run_decode` |
//! | the deployment passes the startup check, with its lengths, and pads nothing (`verified`) | `lemma_run_verified` |
//! | **the step rule was checked against the deployment** (`rule_checked`) | `lemma_run_rule_checked` |
//!
//! **What is not shown.**
//! - That some plan data says all this. It holds vectors, which no proof can build, so it is a
//!   parameter here. Its numbers are as plan data can say (`path_premises`, `ids_numbered` and
//!   `numbered`).
//! - The rest of what the session calls `accepted` (`session/serves.rs`).
use crate::claim::*;
#[cfg(verus_keep_ghost)]
use crate::e2e::lemma_run_e2e_sets;
use crate::full::*;
use crate::head_model::*;
use crate::instance::*;
use crate::model::*;
#[cfg(verus_keep_ghost)]
use crate::reference::lemma_run_exact_lens_at;
use crate::sampler::*;
use crate::serve_run::*;
use crate::token::*;
#[cfg(verus_keep_ghost)]
use coral_decode_rules::token::rule::{
    kind_count, lemma_emits_sample_intro, lemma_samples_own, lemma_node, lemma_token_links,
    token_links,
};
use coral_decode_rules::token::sample_one::SampleOne;
#[cfg(verus_keep_ghost)]
use coral_decode_rules::token::sample_one::lemma_matches_deployment;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::premises::*;
use coral_format_tensor::numeric::{Bf16, I64, U32};
use coral_op_dense::feed_token::FeedToken;
use coral_op_dense::sample::Sample;
#[cfg(verus_keep_ghost)]
use coral_op_dense::sample::{lemma_sample_id, lemma_sample_wf};
use coral_graph_ir::data::RegisteredSpec;
use coral_plan_ir::data::DeploymentData;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::data::{cert_den, GraphData};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::derived_links::{links_at_bases, output_unsliced, words_kept};
use coral_plan_ir::plugin::codec::*;
use coral_plan_ir::plugin::decode::*;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::law::operator_semantics_of;
use coral_graph_ir::plugin::specs::*;
use coral_plan_ir::plugin::library::*;
use coral_plan_ir::plugin::links::*;
use coral_graph_ir::plugin::list::*;
use coral_graph_ir::plugin::op::*;
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::verify::{lens_ok, verified};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{ReqId, requests_before_step};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::step_rule::*;
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::*;
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::*;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::output_chain_reads_own_only;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::request_map::{
    lemma_no_kind_fits, lemma_starts_placed,
    reach::kept::{all_alone, kept_by, lemma_kept_alone},
};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::aux_inputs::aux_input_kinds_ok;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::unfinished_run::{run_wf_through, unfinished_physical};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::unfinished_run::cut;
use vstd::prelude::*;
// The `@` of a string and a slice: vstd's View trait, which the core's `View` type hides in the
// globs above.
#[cfg(verus_keep_ghost)]
use vstd::view::View as _;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::links::{
    LeafDependence, LinksV, no_lookback_reads, closed_over_request_local, reads_parent,
    input_token_edge, output_computed, input_token_look_back_confined,
};

coral_graph_ir::operators! {
    /// The op families of the deployment.
    pub type RunOps = [RunOp, Sample, FeedToken];
    /// Where the list holds each of them.
    pub struct RunHeld;
}

verus! {

// ---------------------------------------------------------------- The op list
/// How many ops the deployment has.
pub const RUN_OPS: u64 = 22;

/// The sampler's number among them.
pub const RUN_SAMPLER: u64 = 15;

/// Every op of the run but the sampler. Its one word is the op's number.
pub struct RunOp;

impl Named for RunOp {
    open spec fn id() -> Seq<char> {
        "coral-witness/run-op"@
    }

    fn id_exec() -> (s: &'static str) {
        "coral-witness/run-op"
    }
}

impl OpSpec for RunOp {
    open spec fn ports() -> (Seq<PortBound>, Option<PortBound>) {
        (unlimited(0), Some(PortBound::Unlimited))
    }

    fn ports_exec() -> (r: (Vec<PortBound>, Option<PortBound>)) {
        (unlimited_exec(0), Some(PortBound::Unlimited))
    }

    /// These are many small operators in one. The one that chooses, the sampler, is not of this
    /// family.
    open spec fn class(w: Seq<nat>) -> OpClass {
        OpClass::Rounded
    }

    fn class_exec(_w: &[u64]) -> (r: Option<OpClass>) {
        Some(OpClass::Rounded)
    }

    /// No list names a contract of these ops, so nothing reads it.
    fn meaning_exec() -> [u8; 32] {
        [0;32]
    }

    open spec fn wf(w: Seq<nat>) -> bool {
        w.len() == 1 && w[0] < RUN_OPS && w[0] != RUN_SAMPLER
    }

    open spec fn kind(w: Seq<nat>) -> OpKind {
        full_kinds()[OpId(w[0])]
    }

    open spec fn exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
        if Self::wf(w) {
            wit_exact(OpId(w[0]), ins)
        } else {
            None
        }
    }

    proof fn lemma_class(w: Seq<nat>, ins: Seq<Seq<Tensor>>, out: Tensor) {
    }

    /// It has no rule for the lengths, so the exec check would refuse the graph. `reference` proves
    /// the lengths instead.
    fn out_len(w: &[u64], lens: &[u64]) -> (n: Option<u64>) {
        let _ = (w, lens);
        None
    }

    fn check(w: &[u64]) -> (r: Option<OpKind>) {
        if w.len() != 1 || w[0] >= RUN_OPS || w[0] == RUN_SAMPLER {
            return None;
        }
        assert(attr_words(w@)[0] == w@[0]);
        if w[0] == 0 || w[0] == 19 || w[0] == 20 {
            Some(OpKind::ClientInput)
        } else if w[0] == 1 || w[0] == 8 {
            Some(OpKind::Weight)
        } else {
            Some(OpKind::Continuous)
        }
    }
}

/// The step rule over the deployment's op families.
pub type RunRule = SampleOne<RunOps, RunHeld>;

// ---------------------------------------------------------------- The number formats
/// The number formats of the run, each the served one, by their number: BF16, `u32` and `i64`.
pub type RunNumbers = Cons<Bf16, Cons<U32, Cons<I64, ()>>>;

/// The three number formats have three ids, and are numbered in the list's order.
pub proof fn lemma_run_numbers()
    ensures
        RunNumbers::index_of(Bf16::id()) == 0,
        RunNumbers::index_of(U32::id()) == 1,
        RunNumbers::index_of(I64::id()) == 2,
        RunNumbers::len() == 3,
{
    reveal_strlit("coral/bf16");
    reveal_strlit("coral/u32");
    reveal_strlit("coral/i64");
    assert("coral/bf16"@.len() == 10 && "coral/u32"@.len() == 9 && "coral/i64"@.len() == 9);
    assert("coral/u32"@[6] == 'u' && "coral/i64"@[6] == 'i');
}

/// Everything that the deployment's rows are read over. No law is linked: the plan data's own
/// tables give the laws.
pub type RunLibrary = Plugins<RunOps, (), RunNumbers, Cons<RunRule, ()>>;

// ---------------------------------------------------------------- The rows
/// Op row `i`: the sampler's names the served op with a vocabulary of two, every other names
/// `RunOp` at its number.
pub open spec fn op_row(spec: RegisteredSpec, i: nat) -> bool {
    if i == RUN_SAMPLER {
        spec.id@ == Sample::id() && attr_words(spec.attributes@) == sample_words()
    } else {
        spec.id@ == RunOp::id() && attr_words(spec.attributes@) == seq![i]
    }
}

/// The op rows of the deployment.
pub open spec fn op_specs(ops: Seq<RegisteredSpec>) -> bool {
    ops.len() == RUN_OPS && forall|i: int|
        0 <= i < ops.len() ==> op_row(#[trigger] ops[i], i as nat)
}

/// The codec rows: one for each number format, with no words.
pub open spec fn codec_specs(specs: Seq<RegisteredSpec>) -> bool {
    &&& specs.len() == 3
    &&& specs[0].id@ == Bf16::id() && specs[1].id@ == U32::id() && specs[2].id@ == I64::id()
    &&& forall|i: int|
        0 <= i < 3 ==> attr_words((#[trigger] specs[i]).attributes@) == Seq::<nat>::empty()
}

/// The decode rows: the one step rule, with the words of `claim`.
pub open spec fn decode_specs(specs: Seq<RegisteredSpec>) -> bool {
    specs.len() == 1 && specs[0].id@ == RunRule::id() && attr_words(specs[0].attributes@)
        == claim_words()
}

/// The run's deployment.
pub open spec fn run_deployment() -> Deployment {
    wit_d(run_reference_graph(), run_split())
}

/// **`dd` is plan data of the run's deployment, with these rows.**
pub open spec fn says_run(dd: DeploymentData) -> bool {
    &&& dd.den() == run_deployment()
    &&& op_specs(dd.policy.ops@) && codec_specs(dd.policy.codecs@) && decode_specs(
        dd.policy.decode@,
    )
}

// ---------------------------------------------------------------- The environment
/// The three families have different ids.
proof fn lemma_run_ids()
    ensures
        RunOp::id() != Sample::id(),
        ids_distinct::<RunOps>(),
        RunOps::index_of(RunOp::id()) == 0,
        RunOps::index_of(Sample::id()) == 1,
{
    reveal(ids_distinct);
    lemma_sample_id();
    reveal_strlit("coral-witness/run-op");
    reveal_strlit("coral/sample");
    reveal_strlit("coral/feed-word");
    assert("coral-witness/run-op"@.len() == 20 && "coral/sample"@.len() == 12
        && "coral/feed-word"@.len() == 15);
}

/// An op outside the 22 has no result.
proof fn lemma_no_op(op: OpId, ins: Seq<Seq<Tensor>>, out: Tensor)
    requires
        op.0 >= RUN_OPS,
    ensures
        !wit_rel(op, ins, out),
        wit_exact(op, ins) is None,
{
}

/// **The run's policy is the one that the op rows give.**
pub proof fn lemma_run_policy(ops: Seq<RegisteredSpec>)
    requires
        op_specs(ops),
    ensures
        operator_semantics_of::<RunOps>(ops) == wit_policy(),
{
    reveal(operator_semantics_of);
    reveal(wit_policy);
    lemma_run_ids();
    let (a, b) = (operator_semantics_of::<RunOps>(ops), wit_policy());
    assert forall|op: OpId, ins: Seq<Seq<Tensor>>, out: Tensor| #[trigger]
        (a.rel)(op, ins, out) == (b.rel)(op, ins, out) by {
        assert(op == OpId(op.0));
        if op.0 < ops.len() {
            assert(op_row(ops[op.0 as int], op.0));
        } else {
            lemma_no_op(op, ins, out);
        }
    }
    assert forall|op: OpId, ins: Seq<Seq<Tensor>>| #[trigger]
        (a.exact)(op, ins) == (b.exact)(op, ins) by {
        assert(op == OpId(op.0));
        if op.0 < ops.len() {
            assert(op_row(ops[op.0 as int], op.0));
        } else {
            lemma_no_op(op, ins, arbitrary());
        }
    }
    assert(a.rel =~= b.rel);
    assert(a.exact =~= b.exact);
}

/// **The run's codecs are the ones that the codec rows give.**
pub proof fn lemma_run_codecs(specs: Seq<RegisteredSpec>)
    requires
        codec_specs(specs),
    ensures
        codecs_of::<RunNumbers>(specs) == wit_codecs(),
{
    reveal(codecs_of);
    reveal(wit_codecs);
    lemma_run_numbers();
    let (a, b) = (codecs_of::<RunNumbers>(specs), wit_codecs());
    assert forall|c: CodecId, lane: int, cells: Seq<Seq<u8>>| #[trigger]
        (a.decode)(c, lane, cells) == (b.decode)(c, lane, cells) by {
        assert(c == CodecId(c.0));
        if c.0 < specs.len() {
            assert(attr_words(specs[c.0 as int].attributes@) == Seq::<nat>::empty());
        }
    }
    assert forall|c: CodecId| #[trigger] a.float.contains(c) <==> b.float.contains(c) by {
        assert(c == CodecId(c.0));
        if c.0 < specs.len() {
            assert(attr_words(specs[c.0 as int].attributes@) == Seq::<nat>::empty());
        }
    }
    assert(a.decode =~= b.decode);
    assert(a.float =~= b.float);
}

/// **The environment that the run is sealed against is the one that the library gives the plan
/// data.**
pub proof fn lemma_run_env(dd: DeploymentData)
    requires
        says_run(dd),
    ensures
        RunLibrary::env(dd) == run_env(),
        env_of::<RunOps, RunNumbers>(dd) == run_env(),
{
    reveal(GraphData::den);
    lemma_run_policy(dd.policy.ops@);
    lemma_run_codecs(dd.policy.codecs@);
    assert(dd.reference_graph.den() == run_reference_graph());
    assert(dd.reference_graph.den().laws == run_laws());
}

// ---------------------------------------------------------------- The rule's place in the graph
/// The links that the rule's words name.
proof fn lemma_run_links() -> (l: LinksV)
    ensures
        l == token_links(claim_words()),
        l.across == EdgeId(0) && l.within == EdgeId(0) && l.input_edge == EdgeId(0) && l.load_edge
            == load_edge(),
        l.kept == Seq::<EdgeId>::empty(),
        l.input_node == n_x() && l.output == n_token(),
        l.input_first && l.fed && l.feed is None && l.aux_input_kinds.len() == 0,
        l.input_stage == split_stage() && l.first_stage == split_stage() && l.stage == split_stage()
            && l.load_stage == load_stage(),
        l.leaves == seq![
            (n_pos(), LeafDependence::ByPlace),
            (n_words(), LeafDependence::ByRequestLocal),
        ],
{
    lemma_token_links(claim_words());
    assert(kind_count(claim_words()) == 0);
    lemma_node(0);
    lemma_node(6);
    lemma_node(7);
    lemma_node(8);
    token_links(claim_words())
}

/// An input of a node of the model: at the same step from a node outside the load stage that is not
/// the token, or over the load edge from a weight.
proof fn lemma_model_input(n: GraphNodeId, i: int)
    requires
        is_reference_graph_full(n),
        0 <= i < reference_graph_full(n).inputs.len(),
    ensures
        ({
            let inp = reference_graph_full(n).inputs[i];
            &&& !is_full_load(n) && is_reference_graph_full(inp.source) && inp.source != n_token()
            &&& inp == cur(inp.source) && !is_full_load(inp.source) || inp == loaded(inp.source)
                && (inp.source == n_w() || inp.source == n_hw())
            &&& inp.source == n_words() ==> n == n_token() && inp == cur(n_words())
        }),
{
}

/// The rule's stages, its windows and the source of the word it feeds fit the model graph.
proof fn lemma_run_stages(l: LinksV)
    requires
        l == token_links(claim_words()),
    ensures
        stages_ok(run_reference_graph(), l),
        windows_ok(run_reference_graph(), l),
        device_feed_ok(run_reference_graph(), l),
{
    let (g, k) = (run_reference_graph(), lemma_run_links());
    assert(!reads_back(g, l, split_stage())) by {
        reveal(reads_back);
        assert forall|n: GraphNodeId, i: int|
            #![trigger g.nodes[n].inputs[i]]
            g.nodes.contains_key(n) && 0 <= i < g.nodes[n].inputs.len() implies !reads_parent(
            g.nodes[n].inputs[i],
            l,
        ) by {
            lemma_model_input(n, i);
        }
    }
    reveal(stages_ok);
    assert(windows_ok(g, l)) by {
        reveal(windows_ok);
        assert forall|n: GraphNodeId, i: int|
            #![trigger g.nodes[n].inputs[i]]
            in_rule_stage(g, l, n) && g.nodes.contains_key(n) && 0 <= i
                < g.nodes[n].inputs.len() implies window_ok(g.nodes[n].inputs[i], l) by {
            lemma_model_input(n, i);
        }
    }
    reveal(device_feed_ok);
}

/// The client leaves are the row, the words and the position, each with one giver; what the words
/// reach stays in its step.
proof fn lemma_run_leaves(l: LinksV)
    requires
        l == token_links(claim_words()),
    ensures
        leaves_covered(run_reference_graph(), l),
        local_leaves_stay(run_reference_graph(), l),
{
    let (g, k) = (run_reference_graph(), lemma_run_links());
    assert(leaves_covered(g, l)) by {
        reveal(leaves_covered);
        reveal(LinksV::names);
        assert(l.leaves[0].0 == n_pos() && l.leaves[1].0 == n_words());
        assert forall|n: GraphNodeId| #[trigger] is_client_leaf(g, n) implies n == l.input_node
            || l.names(n) by {
            assert(is_reference_graph_full(n) && g.nodes[n] == reference_graph_full(n));
        }
    }
    let t = ISet::<GraphNodeId>::empty().insert(n_words()).insert(n_token());
    assert(closed_over_request_local(g, l, t)) by {
        reveal(closed_over_request_local);
        assert forall|n: GraphNodeId, i: int|
            #![trigger g.nodes[n].inputs[i]]
            g.nodes.contains_key(n) && 0 <= i < g.nodes[n].inputs.len()
                && g.nodes[n].inputs[i].window.lo == 0 && t.contains(
                g.nodes[n].inputs[i].source,
            ) implies t.contains(n) by {
            lemma_model_input(n, i);
        }
    }
    assert(no_lookback_reads(g, l, t)) by {
        reveal(no_lookback_reads);
        assert forall|n: GraphNodeId, i: int|
            #![trigger g.nodes[n].inputs[i]]
            g.nodes.contains_key(n) && 0 <= i < g.nodes[n].inputs.len() && looks_back(
                g.nodes[n].inputs[i],
            ) implies !t.contains(g.nodes[n].inputs[i].source) by {
            lemma_model_input(n, i);
        }
    }
    assert(t.contains(l.output));
    reveal(local_leaves_stay);
}

/// Both weights are nodes of the load stage, which nothing else instantiates, and are read over the
/// load edge alone.
proof fn lemma_run_weights(l: LinksV)
    requires
        l == token_links(claim_words()),
    ensures
        weights_loaded(run_reference_graph(), l),
{
    let (g, k) = (run_reference_graph(), lemma_run_links());
    assert(load_stage_ok(g, l)) by {
        reveal(load_stage_ok);
        assert forall|n: GraphNodeId| #[trigger]
            g.nodes.contains_key(n) && kind_of(g, g.nodes[n].op) == Some(
                OpKind::Weight,
            ) implies g.stages[l.load_stage].contains(n) by {
            assert(g.nodes[n] == reference_graph_full(n));
        }
        assert forall|n: GraphNodeId| #[trigger]
            g.stages[l.load_stage].contains(n) implies !is_client_leaf(g, n) && !in_rule_stage(
            g,
            l,
            n,
        ) by {
            assert(g.nodes[n] == reference_graph_full(n));
        }
    }
    reveal(weights_loaded);
    assert forall|n: GraphNodeId, i: int|
        #![trigger g.nodes[n].inputs[i]]
        g.nodes.contains_key(n) && 0 <= i < g.nodes[n].inputs.len() implies load_input_ok(
        g.nodes[n].inputs[i],
        l,
        g.stages[l.load_stage].contains(n),
        g.stages[l.load_stage].contains(g.nodes[n].inputs[i].source),
    ) by {
        lemma_model_input(n, i);
    }
}

/// **The rule's place fits the model graph**, and the certificate leaves its output node as it is.
pub proof fn lemma_run_place()
    ensures
        links_ok(run_reference_graph(), token_links(claim_words())),
        links_at_bases(token_links(claim_words())),
        rewrite_of(full_cert(run_split()), token_links(claim_words()).output) is Identity,
        output_unsliced(run_reference_graph(), full_cert(run_split()), token_links(claim_words())),
        words_kept(run_reference_graph(), full_cert(run_split()), token_links(claim_words())),
{
    let l = lemma_run_links();
    lemma_run_stages(l);
    lemma_run_leaves(l);
    lemma_run_weights(l);
    assert(output_computed(run_reference_graph(), l)) by {
        assert(is_reference_graph_full(n_token()) && run_reference_graph().nodes[n_token()]
            == reference_graph_full(n_token()));
    }
    assert(input_token_look_back_confined(run_reference_graph(), l)) by {
        reveal(input_token_look_back_confined);
        let (g, l) = (run_reference_graph(), l);
        assert forall|st: StageId, e: EdgeId|
            (st == l.input_stage || l.input_first && st == l.first_stage || l.fed && st == l.stage)
                && #[trigger] stage_looks_back(g, st, e) implies input_token_edge(g, l, e) by {
            let (n, i) = choose|n: GraphNodeId, i: int|
                #![trigger g.nodes[n].inputs[i]]
                g.stages[st].contains(n) && g.nodes.contains_key(n) && 0 <= i
                    < g.nodes[n].inputs.len() && looks_back(g.nodes[n].inputs[i])
                    && g.nodes[n].inputs[i].window.edge == e;
            lemma_model_input(n, i);
        }
    }
    assert(aux_input_kinds_ok(run_reference_graph(), l)) by {
        let g = run_reference_graph();
        assert forall|n: GraphNodeId, i: int|
            #![trigger g.nodes[n].inputs[i]]
            g.nodes.contains_key(n) && 0 <= i
                < g.nodes[n].inputs.len() implies g.nodes[n].inputs[i].window.pick is Each by {
            lemma_model_input(n, i);
        }
        lemma_no_kind_fits(g, l);
    }
    // The rule keeps no edge.
    reveal(keeps_values);
    reveal(links_ok);
    reveal(links_at_bases);
    reveal(words_kept);
    lemma_full_cert(run_split());
    assert(is_reference_graph_full(n_token()));
    assert(output_unsliced(run_reference_graph(), full_cert(run_split()), l)) by {
        reveal(output_unsliced);
        let g = run_reference_graph();
        assert forall|c: GraphNodeId, i: int|
            #![trigger partition_ops_of(g, full_cert(run_split()), c), g.nodes[c].inputs[i]]
            g.nodes.contains_key(c) && 0 <= i
                < g.nodes[c].inputs.len() implies g.nodes[c].inputs[i].source != l.output by {
            lemma_model_input(c, i);
        }
    }
}

// ---------------------------------------------------------------- The rule and the plan data
/// The plan data's output node is the served sampler over two tokens.
proof fn lemma_run_output(dd: DeploymentData)
    requires
        says_run(dd),
    ensures
        coral_decode_rules::token::rule::emits_sample(dd, 6, 2),
        coral_decode_rules::token::rule::samples_own(dd, 6, 7, 8),
{
    reveal(GraphData::den);
    let g = dd.reference_graph;
    assert(g.den() == run_reference_graph());
    let n = nid(6, 0);
    assert(is_reference_graph_full(n) && run_reference_graph().nodes.contains_key(n)
        && run_reference_graph().nodes[n] == reference_graph_full(n));
    assert(g.den().nodes.contains_key(n) && g.den().nodes[n] == g.nodes@[6].den());
    assert(g.nodes@[6].op == 15);
    assert(run_reference_graph().kinds.contains_key(op_sample())
        && run_reference_graph().kinds[op_sample()] is Discrete);
    assert(g.den().kinds.contains_key(op_sample()) && g.den().kinds[op_sample()]
        == g.kinds@[15].den());
    assert(op_row(dd.policy.ops@[15], 15));
    lemma_sample_wf(sample_words());
    assert(attr_words(dd.policy.ops@[15].attributes@)[0] == dd.policy.ops@[15].attributes@[0]);
    lemma_emits_sample_intro(dd, 6, 2);
    lemma_node(6);
    lemma_node(7);
    lemma_node(8);
    assert(g.nodes@[6].den().inputs == seq![cur(n_logits()), cur(n_words()), cur(n_pos())]);
    assert(g.den().nodes.contains_key(n_words()) && g.den().nodes.contains_key(n_pos()));
    assert(is_client_leaf(run_reference_graph(), n_words()) && is_client_leaf(
        run_reference_graph(),
        n_pos(),
    ));
    lemma_samples_own(dd, 6, 7, 8);
}

/// **Every decode row of the plan data fits, and no two ops share an id.** `rule` is any rule of
/// the type: its lemma reads the links of any words.
pub proof fn lemma_run_decode(dd: DeploymentData, rule: RunRule)
    requires
        says_run(dd),
    ensures
        decode_ok::<RunOps, Cons<RunRule, ()>>(dd),
        ids_distinct::<RunOps>(),
{
    lemma_run_ids();
    lemma_run_place();
    lemma_run_output(dd);
    rule.lemma_reads();
    let l = lemma_run_links();
    lemma_matches_deployment::<RunOps, RunHeld>(claim_words(), dd);
    assert(dd.reference_graph.den() == run_reference_graph() && cert_den(dd.cert@) == full_cert(
        run_split(),
    ));
    assert(decode_spec_ok::<RunOps, Cons<RunRule, ()>>(dd, 0));
    reveal(decode_ok);
}

/// **The deployment passes the startup check, with the lengths that serving asks for**: `verified`,
/// the first line of what an accepted deployment gives.
pub proof fn lemma_run_verified()
    ensures
        verified(run_deployment(), run_env()),
{
    lemma_run_sealed();
    lemma_run_model();
    assert(lens_ok(run_deployment(), run_env())) by {
        reveal(lens_ok);
        assert forall|step_graph: StepGraph| #[trigger]
            exact_lens_ok(wit_policy(), run_reference_graph(), step_graph) by {
            lemma_run_exact_lens_at(step_graph);
        }
        assert forall|step_graph: StepGraph| #[trigger]
            pad_slices_ok(
                wit_policy(),
                run_reference_graph(),
                full_cert(run_split()),
                step_graph,
            ) by {
            assert(forall|t: StepId| !#[trigger] is_pad(run_reference_graph(), step_graph, t));
        }
    }
}

/// **The step rule was checked against the deployment**, for any plan data with these rows.
pub proof fn lemma_run_rule_checked(dd: DeploymentData, rule: RunRule)
    requires
        says_run(dd),
        rule.words() == claim_words(),
    ensures
        rule_checked::<RunOps, RunRule>(run_deployment(), run_env(), rule),
{
    let _ = lemma_run_links();
    rule.lemma_reads();
    lemma_run_decode(dd, rule);
    lemma_run_env(dd);
    lemma_run_verified();
    lemma_rule_checked::<RunOps, RunRule, _, Cons<RunRule, ()>>(
        run_deployment(),
        run_env(),
        dd,
        0,
        rule,
    );
}

// ---------------------------------------------------------------- The claim's premises
/// The run's request table, cut after the last step, is the table.
proof fn lemma_run_table()
    ensures
        cut_served(claim_served(), 2) == claim_served(),
{
    lemma_run_e2e_sets();
    lemma_wit_run();
    let (w, n) = (claim_served(), cut(wit_run(), 2).step_graph.steps.len());
    lemma_run_step_graph();
    assert(n == 3);
    let m = requests_before_step(w.m, n);
    assert forall|q: ReqId| #[trigger] w.m.contains_key(q) implies m.contains_key(q) && m[q]
        == w.m[q] by {
        assert(q == ReqId(1) || q == ReqId(2));
        assert(w.m[q].first_out < n);
        assert(m[q].own =~= w.m[q].own);
    }
    assert(m =~= w.m);
}

/// **Each client's token was computed from nothing but its own step and its prompt**
/// (`output_chain_reads_own_only`), as the release claim asks, on both GPUs.
pub proof fn lemma_run_alone(dd: DeploymentData, rule: RunRule, s: nat)
    requires
        says_run(dd),
        rule.words() == claim_words(),
        s == 1 || s == 2,
    ensures
        output_chain_reads_own_only(
            claim_served(),
            token_links(claim_words()),
            claim_entry(s).req,
            seq![StepId(s)],
        ),
{
    let (w, l, h, q, c) = (
        claim_served(),
        token_links(claim_words()),
        claim_history(),
        claim_entry(s).req,
        seq![StepId(s)],
    );
    lemma_run_requests::<RunOps, RunHeld>(rule);
    lemma_run_rule_checked(dd, rule);
    rule.lemma_reads();
    reveal(rule_checked);
    assert(step_graph_pads_ok(optimized_graph(run_deployment()), wit_run().step_graph)) by {
        lemma_run_e2e_sets();
        reveal(unfinished_physical);
        reveal(run_wf_through);
    }
    lemma_token_links(claim_words());
    lemma_starts_placed(w, l);
    <RunRule as StepRule<RunOps>>::lemma_committed_fed(&rule, w, h);
    assert(h[0] == claim_entry(1) && h[1] == claim_entry(2));
    assert(c[0] == StepId(s));
    assert forall|t: StepId| #[trigger] c.contains(t) <==> kept_by(h, q, t) by {
        reveal(kept_by);
        assert(h[s - 1].commit.steps[0] == StepId(s));
    }
    assert(all_alone(w.r.step_graph, c)) by {
        reveal(all_alone);
        lemma_wit_run();
        lemma_run_step_graph();
    }
    lemma_kept_alone(w, l, h, q, c);
}

} // verus!
