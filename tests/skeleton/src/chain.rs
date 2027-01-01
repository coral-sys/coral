//! [`OneByOne`]: width 1, one word per step. Its claim: each request's words are the outputs of a
//! chain of its own steps that starts at its first output step, each later one fed with the word
//! before it, and a request that ended as done got at least as many words as it asked for
//! (`lemma_words_counted`).
use coral_runtime_plugin::plugin::step_rule::Few;
use coral_plan_ir::data::DeploymentData;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::ClientOutput;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::ChunkV;
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::{TensorDataV, WordKindData};
use coral_graph_ir::ids::NodeIx;
use coral_plan_ir::plugin::decode::DecodeSpec;
use coral_plan_ir::plugin::links::{LinkedLeaf, Links};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::links::feeds;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{Deployment, SemanticsEnv};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use coral_spec::serving::links::LeafDependence;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::links::LinksV;
use coral_graph_ir::plugin::list::Named;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
use coral_graph_ir::plugin::op::OpList;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::checkpoint::nats;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::request_map::reach::{
    committed_fed_ok, fed_from_emitted, lemma_emitted_for, lemma_last_input_in_chain,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::request_map::reach::kept::{
    committed_closed, goes_on_among, goes_on_kept, lemma_chain_in_order, lemma_first_empty,
    lemma_first_grows, lemma_first_same, lemma_kept_by, all_kept_steps, first_kept_steps,
};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::chain_of;
use coral_runtime_plugin::plugin::step_rule::*;
use coral_runtime_plugin::plugin::{Chunk, StepOutput, Request, TensorData, TensorRef};
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::TensorCodec;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::{lemma_u32s_words, u32s_bytes, OutputLog};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{ReqId, ReqInput, Served, follows, keeps_parents};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{EdgeId, GraphNodeId, StageId, StepId, ValueId};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{in_invocation, Run};
use vstd::prelude::*;
use coral_spec::serving::request::Depth;

verus! {

/// One step per record, one word per step, for a graph that takes the word before in at a leaf
/// (node 0), has the position at another (node 1), and puts the word out at node 2, all in stage 0;
/// stage 1, on edge 1, holds the weights; an input step before the last row is of stage 2. A
/// request has one parameter, `budget`: how many words it asks for.
pub struct OneByOne;

/// The edge from a step to the one before it.
// verus-lint: allow(no-new-open-spec): a constant
pub open spec fn chain() -> EdgeId {
    EdgeId(0)
}

/// The leaf that takes in a word.
// verus-lint: allow(no-new-open-spec): a constant
pub open spec fn word_leaf() -> GraphNodeId {
    GraphNodeId { base: 0, sub: 0 }
}

/// The leaf that takes in a step's position.
// verus-lint: allow(no-new-open-spec): a constant
pub open spec fn position_leaf() -> GraphNodeId {
    GraphNodeId { base: 1, sub: 0 }
}

/// The node whose value is the output.
// verus-lint: allow(no-new-open-spec): a constant
pub open spec fn out_node() -> GraphNodeId {
    GraphNodeId { base: 2, sub: 0 }
}

/// The rule's place in the graph.
// verus-lint: allow(no-new-open-spec): opaque: a proof reveals it where it needs it
#[verifier::opaque]
pub open spec fn chain_links() -> LinksV {
    LinksV {
        across: chain(),
        within: chain(),
        kept: Seq::empty(),
        input_edge: chain(),
        input_node: word_leaf(),
        input_first: true,
        input_stage: StageId(2),
        first_stage: StageId(0),
        stage: StageId(0),
        fed: true,
        feed: None,
        output: out_node(),
        leaves: seq![(position_leaf(), LeafDependence::ByPlace)],
        load_edge: EdgeId(1),
        load_stage: StageId(1),
        aux_input_kinds: Seq::empty(),
    }
}

/// `t` is one integer word that fits a `u32`.
// verus-lint: allow(no-new-open-spec): two short conditions
pub open spec fn one_word(t: TensorDataV) -> bool {
    &&& t.wf() && t.codec is Int && t.count() == 1
    &&& 0 <= t.words()[0] <= u32::MAX
}

/// The rule's place and its valid outputs.
// verus-lint: allow(no-new-open-spec): a constant
pub open spec fn chain_shape() -> RuleShape {
    RuleShape { links: chain_links(), valid: ISet::new(|t: TensorDataV| one_word(t)) }
}

/// The position `k` as a tensor: one `u32` word, the low 32 bits of `k`.
// verus-lint: allow(no-new-open-spec): one word
pub open spec fn position(k: nat) -> TensorDataV {
    TensorDataV {
        codec: TensorCodec::Int(WordKindData::U32),
        shape: seq![1nat],
        bytes: u32s_bytes(seq![(k % 4294967296) as u32]),
    }
}

/// It is one well-formed word.
proof fn lemma_position(k: nat)
    ensures
        position(k).wf(),
{
    let w = seq![(k % 4294967296) as u32];
    lemma_u32s_words(position(k), w);
}

/// `position`, executable.
fn position_exec(k: u64) -> (t: TensorData)
    ensures
        t@ == position(k as nat),
{
    let w: [u32; 1] = [(k % 4294967296) as u32];
    let t = TensorData::of_u32s(&w);
    assert(w@ =~= seq![(k as nat % 4294967296) as u32]);
    assert(t@.shape =~= seq![1nat]);
    t
}

/// The word of an integer tensor that has one; `None` for any other tensor.
fn single_integer(t: &TensorRef<'_>) -> (w: Option<i128>)
    ensures
        w is Some <==> t@.wf() && t@.codec is Int && t@.count() == 1,
        w matches Some(x) ==> x == t@.words()[0],
{
    let w = t.words()?;
    if w.len() == 1 {
        w.word(0)
    } else {
        None
    }
}

/// How many rows a tensor has.
fn first_axis(t: &TensorData) -> (n: u64)
    ensures
        n == t@.rows(),
{
    if t.shape.is_empty() {
        0
    } else {
        t.shape[0]
    }
}

/// How many words the request asks for.
// verus-lint: allow(no-new-open-spec): one lookup
pub open spec fn budget(q: ReqInput) -> int {
    q.param("budget"@)->0.words()[0]
}

/// The request has one input: at least one word, one row each.
// verus-lint: allow(no-new-open-spec): two short conditions
pub open spec fn has_input(q: ReqInput) -> bool {
    q.inputs.len() == 1 && q.inputs[0].data.rows() >= 1
}

/// Entry `i0` is the last one of `h[i]`'s request before `i`.
// verus-lint: allow(no-new-open-spec): opaque: a proof reveals it where it needs it
#[verifier::opaque]
pub open spec fn just_before(h: Deliveries<()>, i0: int, i: int) -> bool {
    &&& 0 <= i0 < i < h.len()
    &&& h[i0].req == h[i].req
    &&& forall|k: int| i0 < k < i ==> (#[trigger] h[k]).req != h[i].req
}

/// Step `s` is one of the rule's, and the engine put the tensor `t` into its word leaf.
// verus-lint: allow(no-new-open-spec): two conditions
pub open spec fn fed_with(w: Served, s: StepId, t: TensorDataV) -> bool {
    let id = ValueId { step: s, node: word_leaf() };
    &&& s.0 < w.r.step_graph.steps.len() && w.r.step_graph.steps[s.0 as int].stage == StageId(0)
    &&& w.r.engine_fed.contains(id) && w.r.ingress.contains_key(id) && t.meaning(w.sem.codecs)
        == Some(w.r.ingress[id])
}

/// Entry `i` goes on from entry `i0`, and what the engine fed it is what that entry put out.
// verus-lint: allow(no-new-open-spec): three short conditions
pub open spec fn goes_on(w: Served, h: Deliveries<()>, i0: int, i: int) -> bool {
    &&& h[i0].commit.steps.len() == 1
    &&& h[i].goes_on_from(w.r.step_graph, h[i0].commit.steps[0], chain())
    &&& fed_with(w, h[i].commit.steps[0], h[i0].commit.outs[0])
}

/// Entry `i` delivered one step of its request, that ran and was emitted: the request's first
/// output step, or one that goes on from the step delivered just before it.
// verus-lint: allow(no-new-open-spec): opaque: a proof reveals it where it needs it
#[verifier::opaque]
pub open spec fn link_ok(w: Served, h: Deliveries<()>, i: int) -> bool {
    let s = h[i];
    &&& s.commit.steps.len() == 1 && s.commit.outs.len() == 1 && one_word(s.commit.outs[0])
    &&& commit_ran(w.sem, w.r, out_node(), s)
    &&& s.branches().len() == 1 && s.branches()[0] == (s.commit.steps[0], s.commit.outs[0])
    &&& s.judged matches Some(x) ==> x.c.len() == 1 && x.c.steps == s.commit.steps
    &&& {
        ||| s.commit.steps[0] == StepId(w.m[s.req].first_out) && forall|k: int|
            0 <= k < i ==> (#[trigger] h[k]).req != s.req
        ||| exists|i0: int| #[trigger] just_before(h, i0, i) && goes_on(w, h, i0, i)
    }
}

/// What entry `i` sent is its one word, at the place after the request's earlier words.
// verus-lint: allow(no-new-open-spec): one call
pub open spec fn cut_links(w: Served, h: Deliveries<()>, i: int) -> bool {
    one_word_cut(h[i].commit, w.m[h[i].req].input, delivered_steps(h.take(i), h[i].req), h[i].cut)
}

/// Entry `i` is linked and sent its word, or the gate stopped it and nothing was sent.
// verus-lint: allow(no-new-open-spec): one case for each outcome
pub open spec fn entry_ok(w: Served, h: Deliveries<()>, i: int) -> bool {
    &&& w.m.contains_key(h[i].req)
    &&& if h[i].commit.steps.len() == 0 {
        h[i].stopped() && h[i].cut.chunk is None && !h[i].cut.ending.ends()
            && h[i].commit.outs.len() == 0
    } else {
        link_ok(w, h, i) && cut_links(w, h, i)
    }
}

/// Every entry is.
// verus-lint: allow(no-new-open-spec): opaque: a proof reveals it where it needs it
#[verifier::opaque]
pub open spec fn chain_ok(w: Served, h: Deliveries<()>) -> bool {
    forall|i: int| 0 <= i < h.len() ==> #[trigger] entry_ok(w, h, i)
}

/// The one word is sent, as a `u32`, at place `before`; the request ends when its budget is spent.
// verus-lint: allow(no-new-open-spec): two short conditions
pub open spec fn one_word_cut(c: GhostCommit, q: ReqInput, before: nat, x: GhostCut) -> bool {
    &&& x.chunk matches Some(k) && k.at == before && k.settled && k.data.words() == seq![
        c.outs[0].words()[0],
    ]
    &&& x.ending == Ending::when(before + c.outs.len() >= budget(q))
}

/// The one step is fed the word committed just before it.
// verus-lint: allow(no-new-open-spec): one condition
pub open spec fn last_is_fed(last: Seq<Option<TensorDataV>>, fed: Seq<TensorDataV>) -> bool {
    last.len() == 1 && fed.len() == 1 && last[0] == Some(fed[0])
}

/// Step `s` is of one stage in both runs, and what the engine put into its word leaf is there in
/// both.
spec fn same_word(r: Run, r2: Run, s: StepId) -> bool {
    let id = ValueId { step: s, node: word_leaf() };
    &&& r.engine_fed.contains(id) && r.ingress.contains_key(id) ==> r2.engine_fed.contains(id)
        && r2.ingress.contains_key(id) && r2.ingress[id] == r.ingress[id]
    &&& s.0 < r.step_graph.steps.len() ==> s.0 < r2.step_graph.steps.len()
        && r2.step_graph.steps[s.0 as int].stage == r.step_graph.steps[s.0 as int].stage
}

/// An entry that goes on from another still does when the step keeps its parent and its word.
proof fn lemma_goes_on_kept(w: Served, w2: Served, h: Deliveries<()>, i0: int, i: int)
    requires
        0 <= i0 < i < h.len(),
        goes_on(w, h, i0, i),
        w2.sem == w.sem,
        h[i].commit.steps.len() == 1,
        h[i].judged matches Some(x) && x.c.len() == 1 && x.c.steps == h[i].commit.steps,
        follows(w.r.step_graph, h[i].commit.steps[0], h[i0].commit.steps[0], chain()) ==> follows(
            w2.r.step_graph,
            h[i].commit.steps[0],
            h[i0].commit.steps[0],
            chain(),
        ) && same_word(w.r, w2.r, h[i].commit.steps[0]),
    ensures
        goes_on(w2, h, i0, i),
{
    reveal(Delivered::<()>::goes_on_from);
    let c = h[i].judged->0.c;
    let p = h[i0].commit.steps[0];
    let j = choose|j: int|
        0 <= j < c.len() && c.up[j] is None && follows(
            w.r.step_graph,
            #[trigger] c.steps[j],
            p,
            chain(),
        );
    assert(c.steps[j] == h[i].commit.steps[0]);
    assert(follows(w2.r.step_graph, c.steps[j], p, chain()));
}

/// What entry `i` needs of the run survives when the run grows or is cut below which every entry
/// was read.
proof fn lemma_link_kept(w: Served, w2: Served, h: Deliveries<()>, i: int)
    requires
        0 <= i < h.len(),
        link_ok(w, h, i),
        w2.sem == w.sem,
        same_request(w2.m[h[i].req], w.m[h[i].req]),
        commit_ran(w2.sem, w2.r, out_node(), h[i]),
        forall|s: StepId, p: StepId| #[trigger]
            follows(w.r.step_graph, s, p, chain()) && h[i].commit.steps.contains(s) ==> follows(
                w2.r.step_graph,
                s,
                p,
                chain(),
            ) && same_word(w.r, w2.r, s),
    ensures
        link_ok(w2, h, i),
{
    reveal(Delivered::<()>::goes_on_from);
    reveal(just_before);
    reveal(link_ok);
    if exists|i0: int| #[trigger] just_before(h, i0, i) && goes_on(w, h, i0, i) {
        let i0 = choose|i0: int| #[trigger] just_before(h, i0, i) && goes_on(w, h, i0, i);
        assert(h[i].commit.steps.contains(h[i].commit.steps[0]));
        lemma_goes_on_kept(w, w2, h, i0, i);
        assert(just_before(h, i0, i) && goes_on(w2, h, i0, i));
    }
}

/// An entry survives when the run grows.
proof fn lemma_entry_extended(w: Served, w2: Served, h: Deliveries<()>, i: int)
    requires
        0 <= i < h.len(),
        entry_ok(w, h, i),
        w2.sem == w.sem,
        run_extends(w.r, w2.r),
        w2.m.contains_key(h[i].req) && same_request(w2.m[h[i].req], w.m[h[i].req]),
    ensures
        entry_ok(w2, h, i),
{
    reveal(link_ok);
    reveal(commit_ran::<()>);
    reveal(run_extends);
    reveal(records_extend);
    reveal(same_inputs);
    let s = h[i];
    if s.commit.steps.len() > 0 {
        assert forall|k: int|
            #![trigger s.commit.steps[k]]
            0 <= k < s.commit.steps.len() implies in_invocation(
            w2.r,
            s.record as int,
            s.commit.steps[k],
        ) && emitted_at(
            w2.sem,
            w2.r,
            s.record,
            s.commit.steps[k],
            out_node(),
            s.commit.outs[k],
        ) by {
            assert(w2.r.invocations[s.record as int].steps
                == w.r.invocations[s.record as int].steps);
            lemma_emitted_extends(
                w.sem,
                w.r,
                w2.r,
                s.record,
                s.commit.steps[k],
                out_node(),
                s.commit.outs[k],
            );
        }
        assert forall|x: StepId, p: StepId| #[trigger]
            follows(w.r.step_graph, x, p, chain()) implies follows(w2.r.step_graph, x, p, chain())
            && same_word(w.r, w2.r, x) by {
            lemma_follows_extends(w.r.step_graph, w2.r.step_graph, x, p, chain());
        }
        lemma_link_kept(w, w2, h, i);
    }
}

/// An entry read below record `f` survives when the run is cut there.
proof fn lemma_entry_settled(w: Served, w2: Served, h: Deliveries<()>, i: int, f: nat)
    requires
        0 <= i < h.len(),
        entry_ok(w, h, i),
        w2.sem == w.sem,
        run_below(w.r, w2.r, f),
        forall|j: int|
            0 <= j < h[i].commit.steps.len() ==> (#[trigger] h[i].commit.steps[j]).0
                < w2.r.step_graph.steps.len(),
        w2.m.contains_key(h[i].req) && same_request(w2.m[h[i].req], w.m[h[i].req]),
    ensures
        entry_ok(w2, h, i),
{
    reveal(link_ok);
    reveal(commit_ran::<()>);
    let s = h[i];
    if s.commit.steps.len() > 0 {
        assert(in_invocation(w.r, s.record as int, s.commit.steps[0]));
        assert(s.commit.steps[0].0 < w2.r.step_graph.steps.len());
        lemma_record_below(w.r, w2.r, f, s.record as int, s.commit.steps[0]);
    }
    reveal(run_below);
    reveal(same_inputs);
    if s.commit.steps.len() > 0 {
        assert forall|k: int|
            #![trigger s.commit.steps[k]]
            0 <= k < s.commit.steps.len() implies in_invocation(
            w2.r,
            s.record as int,
            s.commit.steps[k],
        ) && emitted_at(
            w2.sem,
            w2.r,
            s.record,
            s.commit.steps[k],
            out_node(),
            s.commit.outs[k],
        ) by {
            assert(w2.r.invocations[s.record as int].steps
                == w.r.invocations[s.record as int].steps);
            lemma_emitted_below(
                w.sem,
                w.r,
                w2.r,
                f,
                s.record,
                ValueId { step: s.commit.steps[k], node: out_node() },
                s.commit.outs[k],
            );
        }
        assert forall|x: StepId, p: StepId| #[trigger]
            follows(w.r.step_graph, x, p, chain()) && s.commit.steps.contains(x) implies follows(
            w2.r.step_graph,
            x,
            p,
            chain(),
        ) && same_word(w.r, w2.r, x) by {
            let k = choose|k: int| 0 <= k < s.commit.steps.len() && s.commit.steps[k] == x;
            assert(in_invocation(w2.r, s.record as int, s.commit.steps[k]));
            lemma_follows_extends(w2.r.step_graph, w.r.step_graph, x, p, chain());
        }
        lemma_link_kept(w, w2, h, i);
    }
}

/// Where a later entry of the request brought a step, some entry after `i` went on from entry `i`'s
/// step.
proof fn lemma_open_branch_is_last(w: Served, h: Deliveries<()>, i: int, i2: int)
    requires
        chain_ok(w, h),
        0 <= i < i2 < h.len(),
        h[i].req == h[i2].req,
        h[i2].commit.steps.len() > 0,
    ensures
        exists|k: int|
            i < k < h.len() && (#[trigger] h[k]).req == h[i].req && h[k].goes_on_from(
                w.r.step_graph,
                h[i].commit.steps[0],
                chain(),
            ),
    decreases i2 - i,
{
    reveal(chain_ok);
    reveal(link_ok);
    reveal(just_before);
    assert(entry_ok(w, h, i2));
    let i0 = choose|i0: int| #[trigger] just_before(h, i0, i2) && goes_on(w, h, i0, i2);
    assert(just_before(h, i0, i2) && goes_on(w, h, i0, i2));
    if i < i0 {
        lemma_open_branch_is_last(w, h, i, i0);
    } else {
        assert(i0 == i);
    }
}

/// Appending an entry changes nothing about the earlier ones.
proof fn lemma_earlier_kept(w: Served, h: Deliveries<()>, s: Delivered<()>, i: int)
    requires
        0 <= i < h.len(),
        entry_ok(w, h, i),
    ensures
        entry_ok(w, h.push(s), i),
{
    reveal(link_ok);
    reveal(just_before);
    let h2 = h.push(s);
    assert(h2.take(i) =~= h.take(i));
    assert forall|k: int| 0 <= k <= i implies h2[k] == h[k] by {}
    if h[i].commit.steps.len() > 0 && exists|i0: int| #[trigger]
        just_before(h, i0, i) && goes_on(w, h, i0, i) {
        let i0 = choose|i0: int| #[trigger] just_before(h, i0, i) && goes_on(w, h, i0, i);
        assert(just_before(h2, i0, i) && goes_on(w, h2, i0, i));
    }
}

/// The one candidate of an entry is what came through, or nothing did.
proof fn lemma_one_candidate(w: Served, h: Deliveries<()>, s: Delivered<()>)
    requires
        delivered(chain_shape(), w, h, s),
        s.judged matches Some(x) && x.c.len() == 1 && x.advance.kept == seq![0u32]
            && x.advance.next.len() == 1,
    ensures
        s.commit.steps.len() == 0 ==> s.stopped(),
        s.commit.steps.len() > 0 ==> {
            &&& s.commit.steps == s.judged->0.c.steps
            &&& s.commit.outs == s.judged->0.c.outs
            &&& s.branches() == seq![(s.commit.steps[0], s.commit.outs[0])]
        },
{
    reveal(GhostCandidates::wf);
    reveal(delivered::<()>);
    reveal(selection_ok);
    reveal(gated);
    let c = s.judged->0.c;
    let advance = s.judged->0.advance;
    let g = s.judged->0.through;
    if g.len() == 0 {
        assert(g != advance.kept);
    } else {
        assert(g.contains(g[0]));
        assert(advance.kept.contains(g[0]));
        if g.len() > 1 {
            assert(g.contains(g[1]));
            assert(advance.kept.contains(g[1]));
        }
        assert(g =~= seq![0u32]);
        assert(advance.kept.contains(advance.next[0].candidate));
        assert(s.commit.steps =~= c.steps);
        assert(s.commit.outs =~= c.outs);
        assert(s.branches() =~= seq![(s.commit.steps[0], s.commit.outs[0])]);
    }
}

/// An entry whose branch is still open is the request's last one, unless the request has ended.
proof fn lemma_open_is_last(w: Served, h: Deliveries<()>, i: int)
    requires
        chain_ok(w, h),
        0 <= i < h.len(),
        !ended(h, h[i].req),
        forall|k: int|
            i < k < h.len() && (#[trigger] h[k]).req == h[i].req ==> !h[k].goes_on_from(
                w.r.step_graph,
                h[i].commit.steps[0],
                chain(),
            ),
    ensures
        forall|k: int| i < k < h.len() ==> (#[trigger] h[k]).req != h[i].req,
{
    reveal(chain_ok);
    reveal(ended::<()>);
    assert forall|k: int| i < k < h.len() implies (#[trigger] h[k]).req != h[i].req by {
        if h[k].req == h[i].req {
            assert(entry_ok(w, h, k));
            lemma_open_branch_is_last(w, h, i, k);
        }
    }
}

/// The candidate goes on from the request's last entry.
proof fn lemma_goes_on_from_last(w: Served, h: Deliveries<()>, s: Delivered<()>) -> (i0: int)
    requires
        chain_ok(w, h),
        !ended(h, s.req),
        s.judged matches Some(x) && x.c.wf() && x.c.len() == 1 && x.c.req == s.req
            && x.advance.kept.len() > 0 && linked(w.r.step_graph, chain_links(), h, x.c),
    ensures
        just_before(h.push(s), i0, h.len() as int),
        h[i0].commit.steps.len() == 1,
        s.goes_on_from(w.r.step_graph, h[i0].commit.steps[0], chain()),
        s.judged->0.c.last[0] == Some(h[i0].commit.outs[0]),
{
    reveal(ended::<()>);
    reveal(chain_ok);
    reveal(chain_links);
    reveal(link_ok);
    reveal(just_before);
    reveal(Delivered::<()>::goes_on_from);
    reveal(GhostCandidates::wf);
    reveal(linked::<()>);
    reveal(linked_at::<()>);
    reveal(from_branch::<()>);
    let c = s.judged->0.c;
    assert(c.up[0] is None);
    assert(linked_at(w.r.step_graph, chain_links(), h, c, 0));
    let i0 = choose|i0: int| from_branch(w.r.step_graph, chain_links(), h, c, 0, i0);
    assert(entry_ok(w, h, i0));
    assert(h[i0].commit.steps.len() == 1);
    assert(h[i0].branches()[0] == (h[i0].commit.steps[0], h[i0].commit.outs[0]));
    lemma_open_is_last(w, h, i0);
    assert(follows(w.r.step_graph, c.steps[0], h[i0].commit.steps[0], chain()));
    i0
}

/// An entry of one candidate links to the history.
proof fn lemma_next_link(w: Served, h: Deliveries<()>, s: Delivered<()>)
    requires
        chain_ok(w, h),
        delivered(chain_shape(), w, h, s),
        s.judged matches Some(x) && x.c.len() == 1 && x.advance.kept == seq![0u32]
            && x.advance.next.len() == 1 && (x.c.fed matches Some(f) ==> last_is_fed(x.c.last, f)),
        s.commit.steps.len() > 0,
    ensures
        link_ok(w, h.push(s), h.len() as int),
{
    reveal(just_before);
    reveal(delivered::<()>);
    reveal(fed_ok);
    reveal(chain_links);
    reveal(link_ok);
    lemma_one_candidate(w, h, s);
    let i0 = lemma_goes_on_from_last(w, h, s);
    let c = s.judged->0.c;
    let h2 = h.push(s);
    let n = h.len() as int;
    assert(h2[i0] == h[i0]);
    assert(fed_at(w.sem, w.r, chain_links(), c, 0));
    assert(fed_with(w, s.commit.steps[0], h[i0].commit.outs[0]));
    assert(goes_on(w, h2, i0, n));
}

/// Control: for a graph that takes the word in at a leaf, a step whose word the engine does not
/// report, or reports and never put there, is no delivery.
pub proof fn lemma_unreported_refused(x: RuleShape, w: Served, h: Deliveries<()>, s: Delivered<()>)
    requires
        x.links.fed,
        s.judged matches Some(y) && y.c.len() >= 1 && (y.c.fed is None || !w.r.engine_fed.contains(
            ValueId { step: y.c.steps[0], node: x.links.input_node },
        )),
    ensures
        !delivered(x, w, h, s),
{
    reveal(delivered::<()>);
    reveal(fed_ok);
    if delivered(x, w, h, s) {
        assert(fed_at(w.sem, w.r, x.links, s.judged->0.c, 0));
    }
}

/// Control: words that the run emitted at the step, but only as another node's value, are no
/// delivery.
pub proof fn lemma_other_output_refused(
    x: RuleShape,
    w: Served,
    h: Deliveries<()>,
    s: Delivered<()>,
)
    requires
        s.commit.steps.len() >= 1,
        forall|i: int|
            0 <= i < w.r.emitted.len() && (#[trigger] w.r.emitted[i]).value.step
                == s.commit.steps[0] ==> w.r.emitted[i].value.node != x.links.output,
    ensures
        !delivered(x, w, h, s),
{
    reveal(delivered::<()>);
    reveal(commit_ran::<()>);
    reveal(emitted_at);
    if delivered(x, w, h, s) {
        let n = x.links.output;
        assert(emitted_at(w.sem, w.r, s.record, s.commit.steps[0], n, s.commit.outs[0]));
    }
}

/// Control: a step whose kept parent is not its predecessor's (another request's input, say) is no
/// delivery.
pub proof fn lemma_other_input_refused(x: RuleShape, w: Served, h: Deliveries<()>, s: Delivered<()>)
    requires
        s.judged matches Some(y) && y.c.len() == 1 && forall|i: int, b: int|
            0 <= i < h.len() && 0 <= b < h[i].branches().len() ==> !keeps_parents(
                w.r.step_graph,
                y.c.steps[0],
                (#[trigger] h[i].branches()[b]).0,
                x.links.kept,
            ),
    ensures
        !delivered(x, w, h, s),
{
    reveal(delivered::<()>);
    reveal(GhostCandidates::wf);
    reveal(linked::<()>);
    reveal(linked_at::<()>);
    reveal(from_branch::<()>);
    if delivered(x, w, h, s) {
        let c = s.judged->0.c;
        assert(c.up[0] is None);
        assert(linked_at(w.r.step_graph, x.links, h, c, 0));
        let i = choose|i: int| from_branch(w.r.step_graph, x.links, h, c, 0, i);
        assert(from_branch(w.r.step_graph, x.links, h, c, 0, i));
    }
}

/// Control: a step linked to every delivered step only on other edges than the rule's is no
/// delivery.
pub proof fn lemma_other_edge_refused(x: RuleShape, w: Served, h: Deliveries<()>, s: Delivered<()>)
    requires
        s.judged matches Some(y) && y.c.len() == 1 && forall|p: StepId|
            !#[trigger] follows(w.r.step_graph, y.c.steps[0], p, x.links.across),
    ensures
        !delivered(x, w, h, s),
{
    reveal(delivered::<()>);
    reveal(GhostCandidates::wf);
    reveal(linked::<()>);
    reveal(linked_at::<()>);
    reveal(from_branch::<()>);
    if delivered(x, w, h, s) {
        let c = s.judged->0.c;
        assert(c.up[0] is None);
        assert(linked_at(w.r.step_graph, x.links, h, c, 0));
        let i = choose|i: int| from_branch(w.r.step_graph, x.links, h, c, 0, i);
        assert(from_branch(w.r.step_graph, x.links, h, c, 0, i));
    }
}

/// Control: a step the request does not own, whether nobody does or another request, is no
/// delivery.
pub proof fn lemma_unowned_refused(
    x: RuleShape,
    w: Served,
    h: Deliveries<()>,
    s: Delivered<()>,
    k: int,
)
    requires
        0 <= k < s.commit.steps.len(),
        !w.m[s.req].own.contains(s.commit.steps[k]),
    ensures
        !delivered(x, w, h, s),
{
    reveal(delivered::<()>);
    reveal(entry_owned::<()>);
    if delivered(x, w, h, s) {
        assert(entry_owned(w.m, s));
    }
}

/// Control: a first output at a step of another stage, one that only fills state, is no delivery.
pub proof fn lemma_fill_step_refused(x: RuleShape, w: Served, h: Deliveries<()>, s: Delivered<()>)
    requires
        s.judged is None,
        w.r.step_graph.steps[w.m[s.req].first_out as int].stage != x.links.first_stage,
    ensures
        !delivered(x, w, h, s),
{
    reveal(delivered::<()>);
}

/// Control: after the gate stopped a kept step, the request gets no further entry.
pub proof fn lemma_nothing_after_a_stop(
    x: RuleShape,
    w: Served,
    h: Deliveries<()>,
    s: Delivered<()>,
    i: int,
)
    requires
        0 <= i < h.len(),
        h[i].req == s.req,
        h[i].stopped(),
    ensures
        !delivered(x, w, h, s),
{
    reveal(delivered::<()>);
    reveal(ended::<()>);
    assert(ended(h, s.req));
}

// ---------------------------------------------------------------- What a finished request got
/// How many chunks of `log` are request `q`'s.
pub closed spec fn count_chunks_of(log: OutputLog, q: ReqId) -> nat
    decreases log.len(),
{
    if log.len() == 0 {
        0
    } else {
        count_chunks_of(log.drop_last(), q) + if log.last().0 == q {
            1nat
        } else {
            0
        }
    }
}

/// Each step delivered to `q` sent one chunk, and one that ended `q` came when the budget was
/// spent.
proof fn lemma_words_counted(w: Served, h: Deliveries<()>, q: ReqId)
    requires
        chain_ok(w, h),
    ensures
        count_chunks_of(sent(h), q) == delivered_steps(h, q),
        done_in(h, q) ==> delivered_steps(h, q) >= budget(w.m[q].input),
    decreases h.len(),
{
    reveal(chain_ok);
    reveal(delivered_steps::<()>);
    if h.len() == 0 {
        reveal(done_in::<()>);
    } else {
        let p = h.drop_last();
        let s = h.last();
        let n = h.len() - 1;
        assert(p.push(s) =~= h);
        assert(h.take(n) =~= p);
        assert forall|i: int| 0 <= i < p.len() implies #[trigger] entry_ok(w, p, i) by {
            assert(entry_ok(w, h, i));
            lemma_earlier_entry(w, p, s, i);
        }
        lemma_words_counted(w, p, q);
        lemma_done_push(p, s, q);
        lemma_one_more_word(w, p, s, q);
        assert(entry_ok(w, h, n));
    }
}

/// An entry of `q` sends one chunk for each step it delivers.
proof fn lemma_one_more_word(w: Served, h: Deliveries<()>, s: Delivered<()>, q: ReqId)
    requires
        entry_ok(w, h.push(s), h.len() as int),
    ensures
        s.commit.steps.len() > 0 ==> s.commit.outs.len() == 1,
        count_chunks_of(sent(h.push(s)), q) == count_chunks_of(sent(h), q) + if s.req == q {
            s.commit.outs.len()
        } else {
            0
        },
{
    reveal(link_ok);
    let h2 = h.push(s);
    assert(h2[h.len() as int] == s);
    lemma_sent_push(h, s);
    if s.cut.chunk is Some {
        assert(sent(h2).drop_last() =~= sent(h));
        assert(sent(h2).last() == (s.req, s.cut.chunk->0));
    } else {
        assert(sent(h2) =~= sent(h));
    }
}

/// An entry is fine in the history before a later one.
proof fn lemma_earlier_entry(w: Served, h: Deliveries<()>, s: Delivered<()>, i: int)
    requires
        0 <= i < h.len(),
        entry_ok(w, h.push(s), i),
    ensures
        entry_ok(w, h, i),
{
    reveal(link_ok);
    reveal(just_before);
    let h2 = h.push(s);
    assert(h2.take(i) =~= h.take(i));
    assert forall|k: int| 0 <= k <= i implies h2[k] == h[k] by {}
    if h[i].commit.steps.len() > 0 && exists|i0: int| #[trigger]
        just_before(h2, i0, i) && goes_on(w, h2, i0, i) {
        let i0 = choose|i0: int| #[trigger] just_before(h2, i0, i) && goes_on(w, h2, i0, i);
        assert(just_before(h, i0, i) && goes_on(w, h, i0, i));
    }
}

/// Each chunk is the word of the output at its place.
#[verifier::opaque]
spec fn chunk_words(cs: Seq<ChunkV>, outs: Seq<TensorDataV>) -> bool {
    cs.len() == outs.len() && forall|j: int|
        0 <= j < outs.len() ==> (#[trigger] cs[j]).data.words() == seq![outs[j].words()[0]]
}

/// Entry `i` is the last one of request `q`.
#[verifier::opaque]
spec fn last_entry(h: Deliveries<()>, q: ReqId, i: int) -> bool {
    0 <= i < h.len() && h[i].req == q && forall|k: int|
        i < k < h.len() ==> (#[trigger] h[k]).req != q
}

/// The steps `c` and the outputs `outs` end with those of `q`'s last entry, and there are none
/// where `q` has no entry.
#[verifier::opaque]
spec fn ends_at(h: Deliveries<()>, q: ReqId, c: Seq<StepId>, outs: Seq<TensorDataV>) -> bool {
    &&& (forall|i: int| 0 <= i < h.len() ==> (#[trigger] h[i]).req != q) ==> outs.len() == 0
    &&& forall|i: int| #[trigger]
        last_entry(h, q, i) && h[i].commit.steps.len() == 1 ==> outs.len() > 0 && c.last()
            == h[i].commit.steps[0] && outs.last() == h[i].commit.outs[0]
}

/// `c` and `outs` are the steps and outputs of what request `q` was told by `h`, one word a chunk,
/// and the last of them is its last entry's.
spec fn output_from_steps(
    w: Served,
    h: Deliveries<()>,
    q: ReqId,
    c: Seq<StepId>,
    outs: Seq<TensorDataV>,
) -> bool {
    &&& coral_spec::serving::session::chain_ok(w, chain_links(), chain_shape().valid, q, c, outs)
    &&& chunk_words(client_output_of(h, q).chunks, outs) && ends_at(h, q, c, outs)
}

/// One chunk more is one output more.
proof fn lemma_words_grow(cs: Seq<ChunkV>, outs: Seq<TensorDataV>, k: ChunkV, t: TensorDataV)
    requires
        chunk_words(cs, outs) && k.data.words() == seq![t.words()[0]],
    ensures
        chunk_words(cs.push(k), outs.push(t)),
{
    reveal(chunk_words);
}

/// A chain goes on with a step that follows its last one.
proof fn lemma_chain_grows(
    w: Served,
    q: ReqId,
    c: Seq<StepId>,
    outs: Seq<TensorDataV>,
    s: StepId,
    t: TensorDataV,
)
    requires
        coral_spec::serving::session::chain_ok(w, chain_links(), chain_shape().valid, q, c, outs),
        w.m[q].own.contains(s) && chain_shape().valid.contains(t)
            && coral_spec::serving::session::gave(w, chain_links(), s, t),
        if outs.len() == 0 {
            s == StepId(w.m[q].first_out)
        } else {
            coral_spec::serving::session::goes_on(w, chain_links(), s, c.last(), outs.last())
        },
    ensures
        coral_spec::serving::session::chain_ok(
            w,
            chain_links(),
            chain_shape().valid,
            q,
            c.push(s),
            outs.push(t),
        ),
{
    reveal(coral_spec::serving::session::chain_ok);
    let (l, valid, c2, o2) = (chain_links(), chain_shape().valid, c.push(s), outs.push(t));
    assert forall|i: int| 0 <= i < c2.len() implies w.m[q].own.contains(#[trigger] c2[i])
        && valid.contains(o2[i]) && coral_spec::serving::session::gave(w, l, c2[i], o2[i]) by {
        if i < c.len() {
            assert(c2[i] == c[i] && o2[i] == outs[i]);
        }
    }
    assert forall|i: int| 0 < i < c2.len() implies coral_spec::serving::session::goes_on(
        w,
        l,
        #[trigger] c2[i],
        c2[i - 1],
        o2[i - 1],
    ) by {
        if i < c.len() {
            assert(c2[i] == c[i] && c2[i - 1] == c[i - 1] && o2[i - 1] == outs[i - 1]);
        }
    }
}

/// The last entry of `h` is `q`'s and brought a step, so the lists end with it.
proof fn lemma_ends_here(h: Deliveries<()>, q: ReqId, c: Seq<StepId>, outs: Seq<TensorDataV>)
    requires
        h.len() > 0 && h.last().req == q,
    ensures
        ends_at(h, q, c.push(h.last().commit.steps[0]), outs.push(h.last().commit.outs[0])),
{
    reveal(ends_at);
    reveal(last_entry);
    let e = h.len() - 1;
    assert(h[e] == h.last());
    assert forall|i: int| #[trigger] last_entry(h, q, i) implies i == e by {
        if i < e {
            assert(h[e].req != q);
        }
    }
}

/// The last entry of `h` brought `q` no step, so the lists end where they did.
proof fn lemma_ends_before(h: Deliveries<()>, q: ReqId, c: Seq<StepId>, outs: Seq<TensorDataV>)
    requires
        h.len() > 0 && !(h.last().req == q && h.last().commit.steps.len() > 0),
        ends_at(h.drop_last(), q, c, outs),
    ensures
        ends_at(h, q, c, outs),
{
    reveal(ends_at);
    reveal(last_entry);
    let (p, e) = (h.drop_last(), h.len() - 1);
    assert forall|i: int| 0 <= i < p.len() implies #[trigger] p[i] == h[i] by {}
    assert(h[e] == h.last());
    assert forall|i: int| #[trigger]
        last_entry(h, q, i) && h[i].commit.steps.len() == 1 implies last_entry(p, q, i) && p[i]
        == h[i] by {
        assert(i != e);
    }
}

/// **The step of the last entry follows the lists' last**, or is the request's first output step.
proof fn lemma_follows_lists(
    w: Served,
    h: Deliveries<()>,
    q: ReqId,
    c: Seq<StepId>,
    outs: Seq<TensorDataV>,
)
    requires
        h.len() > 0 && h.last().req == q,
        link_ok(w, h, h.len() - 1),
        ends_at(h.drop_last(), q, c, outs),
    ensures
        if outs.len() == 0 {
            h.last().commit.steps[0] == StepId(w.m[q].first_out)
        } else {
            coral_spec::serving::session::goes_on(
                w,
                chain_links(),
                h.last().commit.steps[0],
                c.last(),
                outs.last(),
            )
        },
{
    let (p, s, e) = (h.drop_last(), h.last(), h.len() - 1);
    assert(h[e] == s);
    reveal(link_ok);
    assert forall|i: int| 0 <= i < p.len() implies #[trigger] p[i] == h[i] by {}
    if exists|i0: int| #[trigger] just_before(h, i0, e) && goes_on(w, h, i0, e) {
        let i0 = choose|i0: int| #[trigger] just_before(h, i0, e) && goes_on(w, h, i0, e);
        assert(last_entry(p, q, i0) && p[i0] == h[i0]) by {
            reveal(just_before);
            reveal(last_entry);
        }
        reveal(ends_at);
        assert(coral_spec::serving::session::goes_on(
            w,
            chain_links(),
            s.commit.steps[0],
            c.last(),
            outs.last(),
        )) by {
            reveal(chain_links);
            reveal(Delivered::<()>::goes_on_from);
            reveal(keeps_parents);
        }
    } else {
        assert(outs.len() == 0) by {
            reveal(ends_at);
        }
    }
}

/// The last entry's step ran for its request and gave its output.
proof fn lemma_last_gave(w: Served, h: Deliveries<()>)
    requires
        h.len() > 0 && link_ok(w, h, h.len() - 1) && steps_owned(w.m, h),
    ensures
        w.m[h.last().req].own.contains(h.last().commit.steps[0]),
        chain_shape().valid.contains(h.last().commit.outs[0]),
        coral_spec::serving::session::gave(
            w,
            chain_links(),
            h.last().commit.steps[0],
            h.last().commit.outs[0],
        ),
{
    let (s, e) = (h.last(), h.len() - 1);
    assert(h[e] == s);
    reveal(link_ok);
    assert(coral_spec::serving::session::gave(
        w,
        chain_links(),
        s.commit.steps[0],
        s.commit.outs[0],
    )) by {
        reveal(coral_spec::serving::session::gave);
        reveal(chain_links);
        reveal(commit_ran::<()>);
        reveal(emitted_at);
        assert(in_invocation(w.r, s.record as int, s.commit.steps[0]));
    }
    reveal(steps_owned::<()>);
    reveal(entry_owned::<()>);
    assert(entry_owned(w.m, h[e]));
}

/// One entry more of the request itself, which brought a word.
proof fn lemma_one_word_more(
    w: Served,
    h: Deliveries<()>,
    q: ReqId,
    c: Seq<StepId>,
    outs: Seq<TensorDataV>,
)
    requires
        h.len() > 0 && h.last().req == q && h.last().commit.steps.len() > 0,
        entry_ok(w, h, h.len() - 1) && steps_owned(w.m, h),
        output_from_steps(w, h.drop_last(), q, c, outs),
    ensures
        output_from_steps(
            w,
            h,
            q,
            c.push(h.last().commit.steps[0]),
            outs.push(h.last().commit.outs[0]),
        ),
{
    let (p, s) = (h.drop_last(), h.last());
    assert(h[h.len() - 1] == s);
    lemma_last_gave(w, h);
    lemma_follows_lists(w, h, q, c, outs);
    lemma_chain_grows(w, q, c, outs, s.commit.steps[0], s.commit.outs[0]);
    lemma_ends_here(h, q, c, outs);
    assert(p.push(s) =~= h);
    lemma_log_push(p, s, q);
    lemma_words_grow(client_output_of(p, q).chunks, outs, s.cut.chunk->0, s.commit.outs[0]);
}

/// A shorter history is one of this rule too, and its steps are their requests' own.
proof fn lemma_shorter(w: Served, h: Deliveries<()>)
    requires
        h.len() > 0 && chain_ok(w, h) && steps_owned(w.m, h),
    ensures
        chain_ok(w, h.drop_last()) && steps_owned(w.m, h.drop_last()),
{
    let (p, s) = (h.drop_last(), h.last());
    assert(p.push(s) =~= h);
    assert(chain_ok(w, p)) by {
        reveal(chain_ok);
        assert forall|i: int| 0 <= i < p.len() implies #[trigger] entry_ok(w, p, i) by {
            assert(entry_ok(w, h, i));
            lemma_earlier_entry(w, p, s, i);
        }
    }
    reveal(steps_owned::<()>);
    assert forall|i: int| 0 <= i < p.len() implies #[trigger] entry_owned(w.m, p[i]) by {
        assert(entry_owned(w.m, h[i]));
    }
}

/// What a history delivered to request `q`: one word a chunk, of one chain of its own steps, which
/// are all that it kept.
proof fn lemma_output_from_steps(w: Served, h: Deliveries<()>, q: ReqId) -> (r: (
    Seq<StepId>,
    Seq<TensorDataV>,
))
    requires
        chain_ok(w, h) && steps_owned(w.m, h),
    ensures
        output_from_steps(w, h, q, r.0, r.1),
        first_kept_steps(h, q, r.0) && all_kept_steps(h, q, r.0),
        r.0 == steps_kept(h, q) && r.1 == outputs_kept(h, q),
    decreases h.len(),
{
    if h.len() == 0 {
        lemma_first_empty::<()>(q);
        assert(h =~= Seq::empty());
        reveal(coral_spec::serving::session::chain_ok);
        reveal(chunk_words);
        reveal(ends_at);
        reveal(last_entry);
        return (Seq::empty(), Seq::empty());
    }
    let (p, s) = (h.drop_last(), h.last());
    lemma_shorter(w, h);
    let (c, outs) = lemma_output_from_steps(w, p, q);
    assert(entry_ok(w, h, h.len() - 1)) by {
        reveal(chain_ok);
    }
    if s.req == q && s.commit.steps.len() > 0 {
        assert(s.commit.steps.len() == 1 && s.commit.outs.len() == 1) by {
            assert(link_ok(w, h, h.len() - 1));
            reveal(link_ok);
        }
        lemma_one_word_more(w, h, q, c, outs);
        let (c2, o2) = (c.push(s.commit.steps[0]), outs.push(s.commit.outs[0]));
        assert(p.push(s) =~= h);
        assert(c + s.commit.steps =~= c2 && c + s.commit.steps.take(1) =~= c2);
        lemma_chain_in_order(w, chain_links(), chain_shape().valid, q, c2, o2);
        lemma_first_grows(p, s, q, c, 1);
        assert(outs + s.commit.outs =~= o2);
        (c2, o2)
    } else {
        assert(p.push(s) =~= h);
        lemma_log_push(p, s, q);
        lemma_ends_before(h, q, c, outs);
        lemma_first_same(p, s, q, c);
        assert(client_output_of(h, q).chunks == client_output_of(p, q).chunks);
        if s.req == q {
            // The gate stopped it, so it has no step.
            assert(c + s.commit.steps =~= c && outs + s.commit.outs =~= outs);
        }
        (c, outs)
    }
}

/// One word a chunk, each the only word of its output: they are the outputs' words, in order.
proof fn lemma_output_words(x: ClientOutput, outs: Seq<TensorDataV>)
    requires
        chunk_words(x.chunks, outs),
        forall|j: int| 0 <= j < outs.len() ==> one_word(#[trigger] outs[j]),
    ensures
        coral_spec::serving::session::output_tokens_in_order(x, outs),
{
    reveal(chunk_words);
    reveal(coral_spec::serving::session::output_tokens_in_order);
    let from = |a: (int, int)| (a.0, 0int);
    assert(coral_spec::serving::session::tokens_placed(x, outs, from)) by {
        reveal(coral_spec::serving::session::tokens_placed);
        assert forall|a: (int, int)| #[trigger]
            coral_spec::serving::session::output_has_token(x, a) implies 0 <= from(a).0 < outs.len()
            && 0 <= from(a).1 < outs[from(a).0].words().len() && x.chunks[a.0].data.words()[a.1]
            == outs[from(a).0].words()[from(a).1] by {
            assert(x.chunks[a.0].data.words() == seq![outs[a.0].words()[0]]);
            assert(one_word(outs[a.0]));
        }
        assert forall|a: (int, int), b: (int, int)| #[trigger]
            coral_spec::serving::session::output_has_token(x, a)
                && #[trigger] coral_spec::serving::session::output_has_token(x, b)
                && coral_spec::serving::session::comes_before(
                a,
                b,
            ) implies coral_spec::serving::session::comes_before(from(a), from(b)) by {
            assert(x.chunks[a.0].data.words().len() == 1);
        }
    }
}

/// A request that is done got a word.
proof fn lemma_done_got_one(
    w: Served,
    h: Deliveries<()>,
    q: ReqId,
    c: Seq<StepId>,
    outs: Seq<TensorDataV>,
)
    requires
        chain_ok(w, h),
        done_in(h, q),
        output_from_steps(w, h, q, c, outs),
    ensures
        outs.len() >= 1,
{
    reveal(done_in::<()>);
    reveal(chain_ok);
    let i = choose|i: int| 0 <= i < h.len() && (#[trigger] h[i]).req == q && h[i].cut.ending.done();
    assert(entry_ok(w, h, i));
    lemma_has_chunk(h, q, i);
    reveal(chunk_words);
}

/// An entry that sent a chunk leaves its client with one.
proof fn lemma_has_chunk(h: Deliveries<()>, q: ReqId, i: int)
    requires
        0 <= i < h.len() && h[i].req == q && h[i].cut.chunk is Some,
    ensures
        client_output_of(h, q).chunks.len() >= 1,
    decreases h.len(),
{
    let (p, s) = (h.drop_last(), h.last());
    assert(p.push(s) =~= h);
    lemma_log_push(p, s, q);
    if i < p.len() {
        assert(p[i] == h[i]);
        lemma_has_chunk(p, q, i);
    }
}

impl Named for OneByOne {
    open spec fn id() -> Seq<char> {
        "test.rules/one-by-one"@
    }

    fn id_exec() -> (s: &'static str) {
        "test.rules/one-by-one"
    }
}

impl<O: OpList> DecodeSpec<O> for OneByOne {
    open spec fn words(&self) -> Seq<nat> {
        Seq::empty()
    }

    fn of_words(w: &[u64]) -> (r: Option<Self>) {
        if w.is_empty() {
            assert(attr_words(w@) =~= Seq::empty());
            Some(OneByOne)
        } else {
            None
        }
    }

    open spec fn links(w: Seq<nat>) -> LinksV {
        chain_links()
    }

    fn links_exec(w: &[u64]) -> (l: Links) {
        proof {
            reveal(chain_links);
        }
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
            output: NodeIx(2),
            leaves: vec![LinkedLeaf { node: NodeIx(1), mark: LeafDependence::ByPlace }],
            load_edge: 1,
            load_stage: 1,
            aux_input_kinds: Vec::new(),
        };
        assert(l@.kept =~= Seq::empty());
        assert(l@.leaves =~= seq![(position_leaf(), LeafDependence::ByPlace)]);
        assert(l@.aux_input_kinds =~= Seq::empty());
        l
    }

    open spec fn matches_deployment(w: Seq<nat>, d: DeploymentData) -> bool {
        w.len() == 0
    }

    fn check_matches_deployment(w: &[u64], d: &DeploymentData) -> (r: Result<(), &'static str>) {
        if w.is_empty() {
            Ok(())
        } else {
            Err("the rule takes no words")
        }
    }
}

impl<O: OpList> StepRule<O> for OneByOne {
    type ReqState = ();

    open spec fn width(&self) -> nat {
        1
    }

    fn width_exec(&self) -> (n: u32) {
        1
    }

    open spec fn valid_set(&self) -> ISet<TensorDataV> {
        chain_shape().valid
    }

    fn valid(&self, out: &TensorRef<'_>) -> (b: bool) {
        match single_integer(out) {
            Some(w) => 0 <= w && w <= u32::MAX as i128,
            None => false,
        }
    }

    open spec fn admits_ok(&self, q: ReqInput) -> bool {
        q.param("budget"@) matches Some(t) && one_word(t) && t.words()[0] >= 1 && has_input(q)
    }

    fn admits(&self, q: &Request) -> (b: bool) {
        match q.param("budget") {
            Some(t) => match single_integer(&t) {
                Some(w) => 1 <= w && w <= u32::MAX as i128 && q.inputs.len() == 1 && first_axis(
                    &q.inputs[0].data,
                ) >= 1,
                None => false,
            },
            None => false,
        }
    }

    open spec fn max_steps(&self, q: ReqInput) -> nat {
        (q.inputs[0].data.rows() + budget(q) - 1) as nat
    }

    fn max_steps_exec(&self, q: &Request) -> (n: Option<u64>) {
        let rows = first_axis(&q.inputs[0].data);
        let more = match q.param("budget") {
            Some(t) => (single_integer(&t)? - 1) as u64,
            None => 0,
        };
        rows.checked_add(more)
    }

    open spec fn client_seed(&self, q: ReqInput) -> Option<u64> {
        None
    }

    fn client_seed_exec(&self, q: &Request) -> (s: Option<u64>) {
        None
    }

    open spec fn place_leaf(&self, at: Depth, n: GraphNodeId) -> TensorDataV {
        position(at(chain()))
    }

    open spec fn request_leaf(
        &self,
        q: ReqInput,
        resolved_seed: u64,
        at: Depth,
        n: GraphNodeId,
    ) -> TensorDataV {
        position(0)
    }

    open spec fn leaf_shape(&self, n: GraphNodeId, by_place: bool) -> Seq<nat> {
        seq![1nat]
    }

    fn leaf_shape_exec(&self, n: NodeIx, by_place: bool) -> (s: Vec<u64>) {
        let s: Vec<u64> = vec![1];
        assert(nats(s@) =~= seq![1nat]);
        s
    }

    proof fn lemma_leaf_named(&self, q: ReqInput, resolved_seed: u64, at: Depth, n: GraphNodeId) {
        lemma_position(at(chain()));
        lemma_position(0);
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
        reveal(chain_links);
    }

    fn place_leaf_exec(&self, on: &Depths, at: Ghost<Depth>, n: NodeIx) -> (t: TensorData) {
        proof {
            reveal(chain_links);
        }
        position_exec(on.across)
    }

    fn request_leaf_exec(
        &self,
        q: &Request,
        resolved_seed: u64,
        on: &Depths,
        at: Ghost<Depth>,
        n: NodeIx,
    ) -> (t: TensorData) {
        position_exec(0)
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
        last_is_fed(last, fed)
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
        reveal(chain_links);
    }

    fn feed_check(
        &self,
        last: &[Option<TensorRef<'_>>],
        up: &[Option<u32>],
        fed: &[TensorRef<'_>],
    ) -> (ok: bool) {
        if last.len() != 1 || fed.len() != 1 {
            return false;
        }
        match &last[0] {
            Some(x) => x.same(&fed[0]),
            None => false,
        }
    }

    open spec fn commit_ok(
        &self,
        c: GhostCandidates,
        a: GhostAdvance,
        before: (),
        after: (),
    ) -> bool {
        a.kept == seq![0u32] && a.next.len() == 1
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
        let a = Advance { kept, next, commit };
        proof {
            assert(a@.kept =~= seq![0u32]);
            assert(a@.kept[0] == 0);
        }
        a
    }

    /// One chunk an output at most, and nobody is done before an output.
    open spec fn output_cut_ok(
        &self,
        q: ReqInput,
        x: ClientOutput,
        outs: Seq<TensorDataV>,
    ) -> bool {
        x.chunks.len() <= outs.len() && (x.done ==> outs.len() >= 1)
    }

    proof fn lemma_cut_refuses(&self, q: ReqInput) -> (r: (ClientOutput, Seq<TensorDataV>)) {
        (ClientOutput { chunks: Seq::empty(), done: true }, Seq::empty())
    }

    open spec fn cut_ok(&self, c: GhostCommit, q: ReqInput, before: nat, x: GhostCut) -> bool {
        one_word_cut(c, q, before, x)
    }

    fn cut(&self, c: &Commit<'_>, q: &Request, before: u64) -> (x: CommitOutput) {
        let outs = c.outputs();
        assert(c@.outs[0] == outs@[0]@);
        assert(one_word(c@.outs[0]));
        let w = match single_integer(&outs[0]) {
            Some(w) => w as u32,
            None => 0,
        };
        let words: [u32; 1] = [w];
        let data = StepOutput::of_u32s(&words);
        assert(data@.words() =~= seq![c@.outs[0].words()[0]]);
        let ends = match q.param("budget") {
            Some(t) => match single_integer(&t) {
                Some(w) => before as i128 + outs.len() as i128 >= w,
                None => true,
            },
            None => true,
        };
        CommitOutput {
            chunk: Some(Chunk { at: before, data, settled: true }),
            ending: Ending::when_exec(ends),
        }
    }

    open spec fn log_ok(&self, w: Served, h: Deliveries<()>) -> bool {
        chain_ok(w, h)
    }

    proof fn lemma_client_output_ok(&self, w: Served, h: Deliveries<()>, q: ReqId) -> (r: (
        Seq<StepId>,
        Seq<TensorDataV>,
    )) {
        let e = lemma_output_has_entry(h, q);
        assert(entry_ok(w, h, e)) by {
            reveal(chain_ok);
        }
        let (c, outs) = lemma_output_from_steps(w, h, q);
        let x = client_output_of(h, q);
        if x.done {
            lemma_done_got_one(w, h, q, c, outs);
        }
        assert forall|j: int| 0 <= j < outs.len() implies one_word(#[trigger] outs[j]) by {
            reveal(coral_spec::serving::session::chain_ok);
            assert(w.m[q].own.contains(c[j]));
        }
        lemma_output_words(x, outs);
        assert(x.chunks.len() == outs.len()) by {
            reveal(chunk_words);
        }
        (c, outs)
    }

    proof fn lemma_kept_chain(&self, w: Served, h: Deliveries<()>, q: ReqId) {
        let (c, outs) = lemma_output_from_steps(w, h, q);
        assert forall|i: int|
            0 <= i < h.len() && (#[trigger] h[i]).req == q implies w.m.contains_key(q)
            && steps_kept(h, q).len() > 0 by {
            reveal(chain_ok);
            assert(entry_ok(w, h, i));
            reveal(ended::<()>);
            reveal(link_ok);
            lemma_some_kept(h, i);
        }
    }

    proof fn lemma_init(&self, w: Served) {
        reveal(chain_ok);
    }

    proof fn lemma_extend(&self, w: Served, w2: Served, h: Deliveries<()>) {
        reveal(chain_ok);
        reveal(requests_kept);
        assert forall|i: int| 0 <= i < h.len() implies #[trigger] entry_ok(w2, h, i) by {
            assert(entry_ok(w, h, i));
            assert(w.m.contains_key(h[i].req));
            assert(w2.m.contains_key(h[i].req));
            lemma_entry_extended(w, w2, h, i);
        }
    }

    proof fn lemma_append(&self, w: Served, h: Deliveries<()>, s: Delivered<()>) {
        reveal(chain_links);
        reveal(chain_ok);
        reveal(delivered::<()>);
        reveal(entry_owned::<()>);
        reveal(link_ok);
        let h2 = h.push(s);
        let n = h.len() as int;
        assert(h2.take(n) =~= h);
        assert forall|i: int| 0 <= i < h2.len() implies #[trigger] entry_ok(w, h2, i) by {
            if i < n {
                assert(entry_ok(w, h, i));
                lemma_earlier_kept(w, h, s, i);
            } else if s.judged is Some {
                lemma_one_candidate(w, h, s);
                if s.commit.steps.len() > 0 {
                    lemma_next_link(w, h, s);
                }
            } else {
                assert(link_ok(w, h2, n));
            }
        }
    }

    proof fn lemma_settled(&self, w: Served, w2: Served, h: Deliveries<()>, f: nat) {
        reveal(chain_ok);
        reveal(entries_in::<()>);
        reveal(requests_cut);
        assert forall|i: int| 0 <= i < h.len() implies #[trigger] entry_ok(w2, h, i) by {
            assert(entry_ok(w, h, i));
            assert(w2.m.contains_key(h[i].req));
            lemma_entry_settled(w, w2, h, i, f);
        }
    }

    /// An entry holds one step: its request's first output step, which was fed nothing, or one that
    /// was fed the output of the entry before it.
    proof fn lemma_committed_fed(&self, w: Served, h: Deliveries<()>) {
        reveal(chain_links);
        reveal(chain_ok);
        reveal(link_ok);
        reveal(committed_fed_ok);
        reveal(committed_closed);
        let l = chain_links();
        assert forall|i: int, j: int|
            #![trigger h[i].commit.steps[j]]
            0 <= i < h.len() && 0 <= j < h[i].commit.steps.len() implies {
            let (q, s) = (h[i].req, h[i].commit.steps[j]);
            chain_of(w.r, l, w.m[q]).contains(s) || fed_from_emitted(w, l, q, s) && goes_on_kept(
                w,
                l,
                h,
                q,
                s,
            )
        } by {
            let (q, s) = (h[i].req, h[i].commit.steps[j]);
            assert(entry_ok(w, h, i));
            if s == StepId(w.m[q].first_out) {
                lemma_last_input_in_chain(w, l, q);
            } else {
                let i0 = choose|i0: int| #[trigger] just_before(h, i0, i) && goes_on(w, h, i0, i);
                assert(just_before(h, i0, i) && goes_on(w, h, i0, i));
                assert(0 <= i0 < i && h[i0].req == q) by {
                    reveal(just_before);
                }
                let p = h[i0].commit.steps[0];
                reveal(Delivered::<()>::goes_on_from);
                assert(follows(w.r.step_graph, s, p, chain()));
                assert(entry_ok(w, h, i0));
                assert(w.m[q].own.contains(p)) by {
                    reveal(steps_owned::<()>);
                    reveal(entry_owned::<()>);
                    assert(entry_owned(w.m, h[i0]));
                }
                assert(emitted_at(w.sem, w.r, h[i0].record, p, out_node(), h[i0].commit.outs[0]))
                    by {
                    reveal(commit_ran::<()>);
                }
                lemma_emitted_for(w, l, q, p, h[i0].record, h[i0].commit.outs[0]);
                lemma_kept_by(h, i0, 0);
                reveal(goes_on_among);
            }
        }
    }
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use coral_spec::model::value::WordKindData;
    use coral_spec::model::value::RuleIx;
    use coral_runtime_plugin::plugin::NamedTensor;
    use coral_spec::serving::request::ReqId;
    use coral_spec::model::value::TensorCodec;

    type Rule = dyn Fn(&TensorRef<'_>) -> bool;

    fn word(w: i32) -> TensorData {
        TensorData {
            codec: TensorCodec::Int(WordKindData::I32),
            shape: vec![1],
            bytes: w.to_le_bytes().to_vec(),
        }
    }

    fn prompt() -> NamedTensor {
        NamedTensor {
            name: "prompt".into(),
            data: TensorData::of_u32s(&[1, 2, 3]),
        }
    }

    fn request(budget: u32) -> Request {
        let data = TensorData::of_u32s(&[budget]);
        Request {
            inputs: vec![prompt()],
            params: vec![NamedTensor {
                name: "budget".into(),
                data,
            }],
            rule: RuleIx(0),
        }
    }

    /// Runs `commit` and `cut` on one candidate that put out `out`, with `before` words delivered.
    fn step(out: i32, budget: u32, before: u64) -> (Vec<u32>, (u32, u32), CommitOutput) {
        let (last, out) = (word(5), word(out));
        let c = Candidates {
            req: ReqId(7),
            last: &[Some(last.as_ref())],
            up: &[None],
            fed: None,
            outs: &[out.as_ref()],
            rows: &[3],
            steps: Ghost::assume_new(),
        };
        let a = <OneByOne as StepRule<()>>::commit(&OneByOne, &c, &mut ());
        assert_eq!(a.commit.request().0, 7);
        let cut = <OneByOne as StepRule<()>>::cut(&OneByOne, &a.commit, &request(budget), before);
        let next = a.next.as_slice()[0];
        (a.kept.as_slice().to_vec(), (next.candidate, next.row), cut)
    }

    /// The one step is kept, the request goes on from its row, and its word is sent at the next
    /// place.
    #[test]
    fn one_step_is_kept_and_sent() {
        let (kept, next, cut) = step(9, 4, 2);
        assert_eq!((kept, next), (vec![0], (0, 3)));
        let chunk = cut.chunk.expect("one word is sent");
        assert_eq!(
            (
                chunk.at,
                single_integer(&chunk.data.as_ref()),
                chunk.settled,
                cut.ending
            ),
            (2, Some(9), true, Ending::GoesOn)
        );
    }

    /// The request ends with the word that spends its budget.
    #[test]
    fn the_budget_ends_the_request() {
        assert_eq!(step(9, 3, 2).2.ending, Ending::Done);
    }

    /// The step may be fed only the word committed before it.
    #[test]
    fn only_the_last_word_may_be_fed() {
        let (last, same, other) = (word(5), word(5), word(6));
        let ok = |fed: &TensorData| {
            <OneByOne as StepRule<()>>::feed_check(
                &OneByOne,
                &[Some(last.as_ref())],
                &[None],
                &[fed.as_ref()],
            )
        };
        assert!(ok(&same) && !ok(&other));
    }

    /// A negative word is not valid. A request without a budget, with a budget of 0 or without an
    /// input is not admitted.
    #[test]
    fn a_negative_word_and_a_missing_budget_are_refused() {
        let valid: &Rule = &|t| <OneByOne as StepRule<()>>::valid(&OneByOne, t);
        assert!(valid(&word(0).as_ref()) && !valid(&word(-1).as_ref()));
        let admits = |q: &Request| <OneByOne as StepRule<()>>::admits(&OneByOne, q);
        assert!(
            admits(&request(1))
                && !admits(&Request {
                    params: vec![],
                    ..request(1)
                })
        );
        assert!(
            !admits(&request(0))
                && !admits(&Request {
                    inputs: vec![],
                    ..request(1)
                })
        );
    }

    /// Three input rows and a budget of four are six steps: the step of the last row also puts the
    /// first word out. A count that does not fit in a `u64` is `None`.
    #[test]
    fn the_steps_a_request_may_take_are_counted_and_may_overflow() {
        let steps = |q: &Request| <OneByOne as StepRule<()>>::max_steps_exec(&OneByOne, q);
        assert_eq!(steps(&request(4)), Some(6));
        let mut huge = request(4);
        huge.inputs[0].data.shape = vec![u64::MAX - 1];
        assert_eq!(steps(&huge), None);
    }
}

#[cfg(test)]
mod cost {
    use super::*;
    use coral_spec::model::value::WordKindData;
    use coral_spec::model::value::RuleIx;
    use coral_runtime_plugin::plugin::NamedTensor;
    use coral_spec::serving::request::ReqId;
    use coral_spec::model::value::TensorCodec;
    use std::time::Instant;

    fn prompt() -> NamedTensor {
        NamedTensor {
            name: "prompt".into(),
            data: TensorData::of_u32s(&[1]),
        }
    }

    /// The host time of one record of 256 rows: a view of the readback, `valid`, `commit` and `cut`
    /// for each. Run in a release build: `cargo test --release -p coral-skeleton -- --ignored
    /// --nocapture cost`.
    #[test]
    #[ignore = "a measurement, not a check"]
    fn a_record_of_256_rows() {
        const ROWS: usize = 256;
        let bytes: Vec<u8> = (0..ROWS as i32).flat_map(|w| w.to_le_bytes()).collect();
        let data = TensorData::of_u32s(&[1000]);
        let q = Request {
            inputs: vec![prompt()],
            params: vec![NamedTensor {
                name: "budget".into(),
                data,
            }],
            rule: RuleIx(0),
        };
        let rule = &OneByOne;
        let mut best = u128::MAX;
        for _ in 0..2000 {
            let start = Instant::now();
            // One list per record; each request borrows its part.
            let word = |i: usize| TensorRef {
                codec: TensorCodec::Int(WordKindData::I32),
                shape: &[1],
                bytes: &bytes[4 * i..4 * i + 4],
            };
            let outs: Vec<TensorRef<'_>> = (0..ROWS).map(word).collect();
            let last: Vec<Option<TensorRef<'_>>> = outs.iter().map(|t| Some(*t)).collect();
            let up = vec![None; ROWS];
            let rows: Vec<u32> = (0..ROWS as u32).collect();
            let mut sent = Vec::with_capacity(ROWS);
            for i in 0..ROWS {
                let c = Candidates {
                    req: ReqId(i as u64),
                    last: &last[i..i + 1],
                    up: &up[i..i + 1],
                    fed: None,
                    outs: &outs[i..i + 1],
                    rows: &rows[i..i + 1],
                    steps: Ghost::assume_new(),
                };
                assert!(<OneByOne as StepRule<()>>::valid(rule, &c.outs[0]));
                let a = <OneByOne as StepRule<()>>::commit(rule, &c, &mut ());
                sent.push(<OneByOne as StepRule<()>>::cut(rule, &a.commit, &q, 5));
            }
            best = best.min(start.elapsed().as_nanos());
            assert_eq!(sent.len(), ROWS);
        }
        println!("256 rows: {best} ns a record, best of 2000");
    }
}
