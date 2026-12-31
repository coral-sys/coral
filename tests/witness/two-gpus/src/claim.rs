//! **The run serves two requests by the served token rule** `SampleOne` (`coral-decode-rules`), the
//! rule that a deployment of a left-to-right token model uses.
//!
//! Request 1 has the prompt `[1]` and request 2 the prompt `[1, 2]`. Step 1 takes in request 1's
//! token and yields its token. Request 2 shares its first token with request 1: step 2 follows step
//! 1, takes in the second token and yields request 2's token. Each asks for one token, so each is
//! done after it.
//!
//! These are what the rule asks of a run: the request table, the values of the leaves (both are
//! `rule_requests_ok`, a premise of `theorem_e2e`), and the history of what was delivered
//! (`log_ok`). What the plan verifier checks of the rule, `rule_checked`, is in `rule_from_list`.
use crate::deploy::*;
use crate::full::*;
use crate::instance::*;
use crate::model::*;
use crate::sampler::*;
use crate::serve_entry::*;
use crate::serve_run::*;
use crate::serve_witness::*;
use crate::token::*;
use coral_decode_rules::token::rule::*;
use coral_decode_rules::token::sample_one::SampleOne;
use coral_decode_rules::token::shared::*;
use coral_op_dense::feed_token::FeedToken;
use coral_op_dense::sample::Sample;
use coral_spec::model::value::{RuleIx, WordKindData};
use coral_plan_ir::plugin::decode::DecodeSpec;
use coral_plan_ir::plugin::links::*;
use coral_graph_ir::plugin::op::{At, Holds, OpList, PlaceIn};
use coral_runtime_plugin::plugin::request_map::*;
use coral_runtime_plugin::plugin::step_rule::*;
use coral_runtime_plugin::plugin::*;
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
use coral_spec::execution::run::*;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::div_mod::lemma_div_multiples_vanish;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::links::{LeafDependence, LinksV};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::group_of_one;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{
    ChunkV, ReqId, ReqInput, ReqSpec, RequestMap, Served, chain_of, steps_before_on_edges,
    edge_chain, feed_parent, input_tokens, input_value, leaf_value, load_step, steps_before,
    input_token_step, takes_input_token, took_input_tokens,
};
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::{GhostNamedTensor, TensorCodec, TensorDataV, tensor_named};

verus! {

// ---------------------------------------------------------------- The rule's words
/// The rule's seventeen words for this graph: edges 0 and 0; the input edge 0, the row's node 0 and
/// stage 0 three times; a going-on step's word is put into the row's node; the token's node 6, the
/// position's 8, the settings' 7; the load edge 1 and stage 1; no feed edge; and a vocabulary of 2.
pub open spec fn claim_words() -> Seq<nat> {
    seq![0, 0, 0, 0, 0, 0, 0, 1, 6, 8, 7, 1, 1, 0, 0, 0, 2]
}

/// The links these words name.
proof fn lemma_claim_links(l: LinksV)
    requires
        l == token_links(claim_words()),
    ensures
        l.input_edge == EdgeId(0) && l.across == EdgeId(0) && l.within == EdgeId(0) && l.load_edge
            == load_edge(),
        l.feed is None && l.input_node == n_x() && l.output == n_token() && l.input_first,
        l.input_stage == split_stage() && l.first_stage == split_stage() && l.stage == split_stage()
            && l.load_stage == load_stage(),
        l.leaves == seq![
            (n_pos(), LeafDependence::ByPlace),
            (n_words(), LeafDependence::ByRequestLocal),
        ],
        l.aux_input_kinds.len() == 0,
{
    lemma_token_links(claim_words());
    lemma_node(0);
    lemma_node(6);
    lemma_node(7);
    lemma_node(8);
}

// ---------------------------------------------------------------- Tensors of words
/// A tensor of `u32` words with one axis.
pub open spec fn claim_tensor(ws: Seq<u32>) -> TensorDataV {
    TensorDataV {
        codec: TensorCodec::Int(WordKindData::U32),
        shape: seq![ws.len()],
        bytes: u32s_bytes(ws),
    }
}

/// An integer tensor means its words.
proof fn lemma_int_meaning(t: TensorDataV, ws: Seq<int>, cx: CodecEnv)
    requires
        t.codec is Int,
        t.words() == ws,
    ensures
        t.meaning(cx) == Some(Seq::new(ws.len(), |i: int| ws[i] as real)),
{
    assert(t.words().len() == t.count());
    assert(t.meaning(cx)->0 =~= Seq::new(ws.len(), |i: int| ws[i] as real));
}

/// Such a tensor's words, and its rows: row `i` is the word `ws[i]`.
proof fn lemma_claim_tensor(ws: Seq<u32>)
    requires
        ws.len() > 0,
    ensures
        claim_tensor(ws).wf() && claim_tensor(ws).words() == ints(ws) && claim_tensor(ws).count()
            == ws.len() && claim_tensor(ws).rows() == ws.len(),
        forall|i: int|
            0 <= i < ws.len() ==> (#[trigger] claim_tensor(ws).row(i)).codec is Int && claim_tensor(
                ws,
            ).row(i).words() == seq![ws[i] as int],
{
    let t = claim_tensor(ws);
    lemma_u32s_words(t, ws);
    assert(t.words().len() == t.count());
    assert forall|i: int| 0 <= i < ws.len() implies (#[trigger] t.row(i)).codec is Int && t.row(
        i,
    ).words() == seq![ws[i] as int] by {
        let r = t.row(i);
        let n = ws.len() as int;
        lemma_div_multiples_vanish(4, n);
        assert(t.bytes.len() == n * 4);
        assert(i * 4 + 4 <= 4 * n);
        assert(r.shape =~= Seq::<nat>::empty());
        assert(r.count() == 1);
        assert(r.cell(0) =~= t.cell(i));
        assert(t.words()[i] == ints(ws)[i]);
        assert(r.words() =~= seq![ws[i] as int]);
    }
}

// ---------------------------------------------------------------- The requests
/// The request of step `s`: its prompt is the words `1 .. s`, it asks for one token, and its
/// sampling settings are zero (greedy).
pub open spec fn claim_input(s: nat) -> ReqInput {
    ReqInput {
        inputs: seq![
            GhostNamedTensor {
                name: "prompt"@,
                data: claim_tensor(Seq::new(s, |i: int| (i + 1) as u32)),
            },
        ],
        params: seq![
            GhostNamedTensor { name: "max_new"@, data: claim_tensor(seq![1u32]) },
            GhostNamedTensor { name: "sampling"@, data: claim_tensor(seq![0u32, 0, 0, 0]) },
        ],
        rule: RuleIx(0),
    }
}

/// Where the request sits in the run: its own step is step `s`, which takes in its last token and
/// yields its token; the steps before are shared. So step 2, request 2's own, follows the shared
/// step 1 on the edge between records, which `reads_own` allows at a stage that takes in a row.
pub open spec fn claim_spec(s: nat) -> ReqSpec {
    ReqSpec {
        input: claim_input(s),
        resolved_seed: 0,
        base: (s - 1) as nat,
        first_out: s,
        own: ISet::empty().insert(StepId(s)),
    }
}

/// The request table: requests 1 and 2.
pub open spec fn claim_table() -> RequestMap {
    Map::empty().insert(ReqId(1), claim_spec(1)).insert(ReqId(2), claim_spec(2))
}

/// The run with its requests.
pub open spec fn claim_served() -> Served {
    Served {
        sem: wit_sem(),
        d: wit_d(run_reference_graph(), run_split()),
        r: wit_run(),
        m: claim_table(),
    }
}

/// The parameters of a request, by name.
proof fn lemma_claim_params(s: nat)
    ensures
        claim_input(s).param("max_new"@) == Some(claim_tensor(seq![1u32])),
        claim_input(s).param("sampling"@) == Some(claim_tensor(seq![0u32, 0, 0, 0])),
        claim_input(s).param("stop"@) is None,
        claim_input(s).param("seed"@) is None,
{
    let q = claim_input(s);
    reveal_strlit("max_new");
    reveal_strlit("sampling");
    reveal_strlit("stop");
    reveal_strlit("seed");
    reveal_with_fuel(tensor_named, 3);
    assert("max_new"@.len() == 7 && "sampling"@.len() == 8 && "stop"@.len() == 4 && "seed"@.len()
        == 4);
    assert(q.params.subrange(1, 2)[0] == q.params[1]);
}

/// The requests' parameters are good, and the settings are seven zeros.
proof fn lemma_claim_input(s: nat)
    requires
        1 <= s <= 2,
    ensures
        params_ok(claim_input(s)) && max_new(claim_input(s)) == 1 && token_client_seed(
            claim_input(s),
        ) is None,
        settings(claim_input(s), 0).meaning(wit_codecs()) == Some(Seq::new(7, |e: int| 0real)),
{
    let q = claim_input(s);
    let zeros = seq![0u32, 0, 0, 0];
    lemma_claim_params(s);
    lemma_claim_tensor(seq![1u32]);
    lemma_claim_tensor(zeros);
    lemma_claim_tensor(Seq::new(s, |i: int| (i + 1) as u32));
    assert(claim_tensor(seq![1u32]).words()[0] == 1);
    assert forall|i: int| 0 <= i < 4 implies #[trigger] claim_tensor(zeros).words()[i] == 0 by {}
    lemma_plain_params(q);
    lemma_settings_unseeded(q, 0);
    lemma_int_meaning(settings(q, 0), settings(q, 0).words(), wit_codecs());
    assert(settings(q, 0).meaning(wit_codecs())->0 =~= Seq::new(7, |e: int| 0real));
}

/// A position means its number.
proof fn lemma_claim_position(k: nat)
    requires
        k <= 1,
    ensures
        position(k).meaning(wit_codecs()) == Some(seq![k as real]),
{
    lemma_position_word(k);
    lemma_int_meaning(position(k), seq![k as int], wit_codecs());
    assert(position(k).meaning(wit_codecs())->0 =~= seq![k as real]);
}

// ---------------------------------------------------------------- The steps
/// Both serving steps, and the edges between the steps.
proof fn lemma_claim_steps()
    ensures
        wit_run().step_graph.steps.len() == 3,
        forall|s: nat|
            1 <= s <= 2 ==> (#[trigger] wit_run().step_graph.steps[s as int]).stage
                == split_stage(),
        wit_run().step_graph.steps[0].stage == load_stage(),
        forall|e: EdgeId| #[trigger]
            parent(wit_run().step_graph, StepId(1), e) == (if e == load_edge() {
                Some(StepId(0))
            } else {
                None
            }),
        forall|e: EdgeId| #[trigger]
            parent(wit_run().step_graph, StepId(2), e) == (if e == load_edge() {
                Some(StepId(0))
            } else if e == EdgeId(0) {
                Some(StepId(1))
            } else {
                None
            }),
        wit_run().engine_fed == ISet::<ValueId>::empty(),
        edge_chain(wit_run().step_graph, EdgeId(0), StepId(1)) == seq![StepId(1)],
        edge_chain(wit_run().step_graph, EdgeId(0), StepId(2)) == seq![StepId(1), StepId(2)],
{
    lemma_wit_run();
    lemma_run_step_graph();
    assert(wit_run().engine_fed == ISet::<ValueId>::empty()) by {
        reveal(wit_run);
    }
    let g = wit_run().step_graph;
    lemma_chain_first(g, EdgeId(0), StepId(1));
    lemma_chain_step(g, EdgeId(0), StepId(2), StepId(1));
    assert(seq![StepId(1)].push(StepId(2)) =~= seq![StepId(1), StepId(2)]);
}

/// What a serving step got at the three client leaves.
proof fn lemma_claim_ingress(s: nat)
    requires
        1 <= s <= 2,
    ensures
        ({
            let (i, at) = (wit_run().ingress, StepId(s));
            &&& i.contains_key(ValueId { step: at, node: n_x() }) && i[ValueId {
                step: at,
                node: n_x(),
            }] == seq![s as real]
            &&& i.contains_key(ValueId { step: at, node: n_words() }) && i[ValueId {
                step: at,
                node: n_words(),
            }] == Seq::new(7, |e: int| 0real)
            &&& i.contains_key(ValueId { step: at, node: n_pos() }) && i[ValueId {
                step: at,
                node: n_pos(),
            }] == seq![(s - 1) as real]
        }),
{
    lemma_wit_run();
}

/// The graph of the run: its client leaves are the row, the words and the position, and a serving
/// step has the row.
proof fn lemma_claim_graph()
    ensures
        ({
            let d = wit_d(run_reference_graph(), run_split());
            &&& instantiated(
                optimized_graph(d),
                wit_run().step_graph,
                ValueId { step: StepId(1), node: n_x() },
            )
            &&& instantiated(
                optimized_graph(d),
                wit_run().step_graph,
                ValueId { step: StepId(2), node: n_x() },
            )
            &&& forall|s: StepId, n: GraphNodeId| #[trigger]
                instantiated(optimized_graph(d), wit_run().step_graph, ValueId { step: s, node: n })
                    && input_node(d, n) ==> n == n_x() || n == n_words() || n == n_pos()
            &&& forall|s: StepId| !#[trigger] is_pad(optimized_graph(d), wit_run().step_graph, s)
        }),
{
    lemma_run_model();
    lemma_we_optimized_graph(run_reference_graph(), run_split());
    lemma_claim_steps();
    reveal(is_full);
}

/// Steps 1 and 2 have the positions 0 and 1.
proof fn lemma_claim_depth(s: nat)
    requires
        1 <= s <= 2,
    ensures
        steps_before_on_edges(
            optimized_graph(wit_d(run_reference_graph(), run_split())),
            wit_run().step_graph,
            StepId(s),
        )(EdgeId(0)) == s - 1,
{
    lemma_claim_steps();
    lemma_claim_graph();
    reveal_with_fuel(steps_before, 3);
}

// ---------------------------------------------------------------- The request table
/// The step at place `i` of request `s`'s input took in its prompt's token there, from the host.
proof fn lemma_claim_token(l: LinksV, s: nat, i: int)
    requires
        l == token_links(claim_words()),
        1 <= s <= 2,
        0 <= i < s,
    ensures
        input_tokens(claim_input(s)).len() == s,
        takes_input_token(wit_run(), l, StepId((i + 1) as nat)),
        feed_parent(wit_run().step_graph, l, StepId((i + 1) as nat)) is None,
        input_tokens(claim_input(s))[i].meaning(wit_codecs()) == Some(
            wit_run().ingress[input_value(l, StepId((i + 1) as nat))],
        ),
{
    lemma_claim_links(l);
    let ws = Seq::new(s, |i: int| (i + 1) as u32);
    lemma_claim_tensor(ws);
    let rows = input_tokens(claim_input(s));
    lemma_claim_ingress((i + 1) as nat);
    assert(rows[i] == claim_tensor(ws).row(i));
    lemma_int_meaning(rows[i], seq![(i + 1) as int], wit_codecs());
    assert(rows[i].meaning(wit_codecs())->0 =~= seq![(i + 1) as real]);
}

/// Request `s`'s input steps took in its prompt's tokens, one a step.
proof fn lemma_claim_rows(l: LinksV, s: nat)
    requires
        l == token_links(claim_words()),
        1 <= s <= 2,
    ensures
        chain_of(wit_run(), l, claim_spec(s)) == Seq::new(s, |i: int| StepId((i + 1) as nat)),
        took_input_tokens(
            wit_run(),
            l,
            wit_codecs(),
            chain_of(wit_run(), l, claim_spec(s)),
            input_tokens(claim_input(s)),
        ),
{
    lemma_claim_links(l);
    lemma_claim_steps();
    let (c, rows) = (chain_of(wit_run(), l, claim_spec(s)), input_tokens(claim_input(s)));
    assert(c =~= Seq::new(s, |i: int| StepId((i + 1) as nat)));
    lemma_claim_token(l, s, 0);
    assert(c.len() == rows.len());
    assert forall|i: int| 0 <= i < c.len() implies #[trigger] takes_input_token(wit_run(), l, c[i])
        && feed_parent(wit_run().step_graph, l, c[i]) is None && rows[i].meaning(wit_codecs())
        == Some(wit_run().ingress[input_value(l, c[i])]) by {
        let t = StepId((i + 1) as nat);
        assert(c[i] == t);
        lemma_claim_token(l, s, i);
        assert(takes_input_token(wit_run(), l, t));
        assert(feed_parent(wit_run().step_graph, l, t) is None);
        assert(rows[i].meaning(wit_codecs()) == Some(wit_run().ingress[input_value(l, t)]));
    }
    lemma_took_input_tokens(wit_run(), l, wit_codecs(), c, rows);
}

/// `took_input_tokens` from its length and its facts of each step, in a context of these alone.
proof fn lemma_took_input_tokens(
    r: Run,
    l: LinksV,
    cx: CodecEnv,
    c: Seq<StepId>,
    tokens: Seq<TensorDataV>,
)
    requires
        c.len() == tokens.len(),
        forall|i: int|
            0 <= i < c.len() ==> #[trigger] takes_input_token(r, l, c[i]) && feed_parent(
                r.step_graph,
                l,
                c[i],
            ) is None && tokens[i].meaning(cx) == Some(r.ingress[input_value(l, c[i])]),
    ensures
        took_input_tokens(r, l, cx, c, tokens),
{
    reveal(took_input_tokens);
}

/// The parents of serving step `t` are the load step, on the load edge, and for step 2 also step 1.
proof fn lemma_claim_step_parents(l: LinksV, q: ReqInput, t: nat, inside: spec_fn(StepId) -> bool)
    requires
        l == token_links(claim_words()),
        1 <= t <= 2,
        t == 2 ==> inside(StepId(1)),
    ensures
        parents_in(claim_served(), l, q, StepId(t), inside),
{
    reveal(parents_in);
    lemma_claim_links(l);
    lemma_claim_steps();
    lemma_wit_run();
    assert(load_step(claim_served(), l, StepId(0)));
}

/// The parents of the steps on a request's input chain, and of its own step, are steps of that
/// chain or the load step.
proof fn lemma_claim_parents(l: LinksV, s: nat)
    requires
        l == token_links(claim_words()),
        1 <= s <= 2,
    ensures
        parents_stay(
            claim_served(),
            l,
            claim_input(s),
            chain_of(wit_run(), l, claim_spec(s)),
            claim_spec(s).own,
        ),
{
    reveal(parents_stay);
    lemma_claim_rows(l, s);
    let (w, c, own) = (claim_served(), chain_of(wit_run(), l, claim_spec(s)), claim_spec(s).own);
    assert(c.len() == s);
    assert(c[0] == StepId(1));
    assert(c.contains(StepId(1)));
    lemma_claim_step_parents(l, claim_input(s), s, |p: StepId| own.contains(p) || c.contains(p));
    lemma_claim_step_parents(l, claim_input(s), 1, |p: StepId| c.contains(p));
    lemma_claim_step_parents(l, claim_input(s), 2, |p: StepId| c.contains(p));
}

/// The steps of a request's input chain each took in a client's row, and its own step is the last
/// of them.
proof fn lemma_claim_own(l: LinksV, s: nat)
    requires
        l == token_links(claim_words()),
        1 <= s <= 2,
    ensures
        own_input(wit_run(), l, chain_of(wit_run(), l, claim_spec(s)), claim_spec(s)),
        forall|i: int|
            0 <= i < s ==> input_token_step(
                claim_served(),
                l,
                #[trigger] chain_of(wit_run(), l, claim_spec(s))[i],
            ),
{
    reveal(input_token_step);
    reveal(own_input);
    lemma_claim_links(l);
    lemma_claim_steps();
    lemma_claim_graph();
    lemma_claim_rows(l, s);
    lemma_claim_ingress(1);
    lemma_claim_ingress(2);
}

/// Each request is placed in the run as the request map asks.
proof fn lemma_claim_request(l: LinksV, s: nat)
    requires
        l == token_links(claim_words()),
        1 <= s <= 2,
    ensures
        request_ok(claim_served(), l, claim_spec(s)),
{
    reveal(request_ok);
    lemma_claim_links(l);
    lemma_claim_steps();
    lemma_claim_rows(l, s);
    lemma_claim_parents(l, s);
    lemma_claim_own(l, s);
    assert(values_ok(claim_served(), l, chain_of(wit_run(), l, claim_spec(s)), claim_spec(s))) by {
        lemma_wit_run();
        lemma_witness_lone();
        let (d, c) = (wit_run().step_graph, chain_of(wit_run(), l, claim_spec(s)));
        assert forall|i: int| 0 <= i < c.len() implies (#[trigger] c[i]).0 < d.steps.len()
            && group_of_one(d, c[i]) by {
            reveal(steps_lone);
            assert(c[i] == StepId((i + 1) as nat) && d.steps[i + 1].last == StepId((i + 1) as nat));
        }
        lemma_no_kind_values(
            claim_served(),
            l,
            chain_of(wit_run(), l, claim_spec(s)),
            claim_spec(s),
        );
    }
    assert(chain_of(wit_run(), l, claim_spec(s))[s - 1] == StepId(s));
}

/// Every other leaf of the requests' steps has the rule's value.
proof fn lemma_claim_leaves<
    O: OpList + At<Sample, PlaceIn<H, Sample>> + At<FeedToken, PlaceIn<H, FeedToken>> + Send + Sync,
    H: Holds<Sample> + Holds<FeedToken> + Send + Sync,
>(rule: SampleOne<O, H>)
    requires
        rule.words() == claim_words(),
    ensures
        leaves_ok(
            claim_served(),
            token_links(claim_words()),
            rule_place::<O, SampleOne<O, H>>(rule),
            rule_request::<O, SampleOne<O, H>>(rule),
        ),
{
    reveal(leaves_ok);
    rule.lemma_reads();
    let (w, l) = (claim_served(), token_links(claim_words()));
    lemma_claim_links(l);
    lemma_claim_graph();
    let (place, request) = (
        rule_place::<O, SampleOne<O, H>>(rule),
        rule_request::<O, SampleOne<O, H>>(rule),
    );
    assert(l.leaves[0] == (n_pos(), LeafDependence::ByPlace) && l.leaves[1] == (
        n_words(),
        LeafDependence::ByRequestLocal,
    ));
    assert forall|q: ReqId, s: StepId, n: GraphNodeId|
        #![trigger w.m[q].own.contains(s), instantiated(optimized_graph(w.d), w.r.step_graph, ValueId { step: s, node: n })]
        #![trigger chain_of(w.r, l, w.m[q]).contains(s), instantiated(optimized_graph(w.d), w.r.step_graph, ValueId { step: s, node: n })]
        w.m.contains_key(q) && (w.m[q].own.contains(s) || l.marks(n, LeafDependence::ByPlace)
            && chain_of(w.r, l, w.m[q]).contains(s)) && n != l.input_node && instantiated(
            optimized_graph(w.d),
            w.r.step_graph,
            ValueId { step: s, node: n },
        ) && input_node(w.d, n) implies {
        &&& l.marks(n, LeafDependence::ByPlace) || l.marks(n, LeafDependence::ByRequestLocal)
        &&& w.r.ingress.contains_key(ValueId { step: s, node: n })
        &&& leaf_value(w, l, place, request, w.m[q], s, n).meaning(w.sem.codecs) == Some(
            w.r.ingress[ValueId { step: s, node: n }],
        )
    } by {
        lemma_claim_rows(l, q.0 as nat);
        assert(s == StepId(1) || s == StepId(2));
        lemma_claim_position((s.0 - 1) as nat);
        lemma_claim_input(q.0 as nat);
        lemma_claim_ingress(s.0);
        lemma_claim_depth(s.0);
        if n == n_pos() {
            assert(l.marks(n, LeafDependence::ByPlace));
        } else {
            assert(l.marks(n, LeafDependence::ByRequestLocal));
            assert(!l.marks(n, LeafDependence::ByPlace));
        }
    }
}

// ---------------------------------------------------------------- The history
/// The token both requests got: 1.
pub open spec fn claim_token() -> TensorDataV {
    claim_tensor(seq![1u32])
}

/// What request `s` got: step `s`'s token, as its first and last chunk.
pub open spec fn claim_entry(s: nat) -> Delivered<()> {
    Delivered {
        req: ReqId(s as u64),
        record: s,
        judged: None,
        commit: GhostCommit {
            req: ReqId(s as u64),
            outs: seq![claim_token()],
            steps: seq![StepId(s)],
        },
        cut: GhostCut {
            chunk: Some(ChunkV { at: 0, data: claim_token(), settled: true }),
            ending: Ending::Done,
        },
        before: (),
        after: (),
    }
}

/// The history: request 1's token, then request 2's.
pub open spec fn claim_history() -> Deliveries<()> {
    seq![claim_entry(1), claim_entry(2)]
}

/// Entry `s` is the token cut of step `s`'s output, which the run emitted.
proof fn lemma_claim_entry(s: nat)
    requires
        1 <= s <= 2,
    ensures
        commit_ran(wit_sem(), wit_run(), n_token(), claim_entry(s)),
        token(claim_token(), 2),
        token_cut_ok(claim_entry(s).commit, claim_input(s), 0, claim_entry(s).cut),
        entry_owned(claim_table(), claim_entry(s)),
{
    reveal(commit_ran::<()>);
    reveal(emitted_at);
    reveal(entry_owned::<()>);
    lemma_wit_run();
    lemma_claim_tensor(seq![1u32]);
    assert(ints(seq![1u32]) =~= seq![1int]);
    lemma_int_meaning(claim_token(), seq![1int], wit_codecs());
    assert(claim_token().meaning(wit_codecs())->0 =~= seq![1real]);
    lemma_wit_in_record(s as int, StepId(s));
    let e = wit_run().emitted[s - 1];
    assert(e.invocation == s && e.value == (ValueId { step: StepId(s), node: n_token() }) && e.out
        == seq![1real]);
    lemma_claim_input(s);
    lemma_last_token_cut(claim_entry(s).commit, claim_input(s), 0, claim_entry(s).cut);
}

/// **The run's requests and history meet the served rule's conditions.** For the token rule with
/// this graph's words:
/// - the request table is right, and every client leaf of the requests' steps has the rule's value;
/// - every delivered step is its request's own, and the history is one of the rule's;
/// - the clients saw one token each, and both requests are done.
pub proof fn lemma_run_requests<
    O: OpList + At<Sample, PlaceIn<H, Sample>> + At<FeedToken, PlaceIn<H, FeedToken>> + Send + Sync,
    H: Holds<Sample> + Holds<FeedToken> + Send + Sync,
>(rule: SampleOne<O, H>)
    requires
        rule.words() == claim_words(),
    ensures
        rule_requests_ok::<O, SampleOne<O, H>>(claim_served(), rule),
        steps_owned(claim_table(), claim_history()),
        rule.log_ok(claim_served(), claim_history()),
        sent(claim_history()) == seq![
            (ReqId(1), ChunkV { at: 0, data: claim_token(), settled: true }),
            (ReqId(2), ChunkV { at: 0, data: claim_token(), settled: true }),
        ],
        done_set(claim_history()) == ISet::empty().insert(ReqId(1)).insert(ReqId(2)),
{
    let (w, h, l) = (claim_served(), claim_history(), token_links(claim_words()));
    rule.lemma_reads();
    lemma_claim_links(l);
    assert(request_map_ok(w, l)) by {
        reveal(request_map_ok);
        lemma_witness_lone();
        lemma_lone_stay(w, l);
        lemma_no_kind_loaded(w, l);
        lemma_claim_request(l, 1);
        lemma_claim_request(l, 2);
    }
    lemma_claim_leaves(rule);
    lemma_claim_entry(1);
    lemma_claim_entry(2);
    assert(steps_owned(w.m, h)) by {
        reveal(steps_owned::<()>);
    }
    rule.lemma_first_outputs_log(w, h);
    lemma_claim_sent();
}

/// What the clients saw, and which requests are done.
proof fn lemma_claim_sent()
    ensures
        sent(claim_history()) == seq![
            (ReqId(1), ChunkV { at: 0, data: claim_token(), settled: true }),
            (ReqId(2), ChunkV { at: 0, data: claim_token(), settled: true }),
        ],
        done_set(claim_history()) == ISet::empty().insert(ReqId(1)).insert(ReqId(2)),
{
    reveal(done_in::<()>);
    reveal_with_fuel(sent, 3);
    let h = claim_history();
    assert(h.drop_last() =~= seq![claim_entry(1)]);
    assert(h.drop_last().drop_last() =~= Seq::<Delivered<()>>::empty());
    assert(sent(h) =~= claim_entry(1).chunks() + claim_entry(2).chunks());
    assert(h[0].req == ReqId(1) && h[1].req == ReqId(2));
    assert forall|q: ReqId| done_in(h, q) <==> q == ReqId(1) || q == ReqId(2) by {
        if q == ReqId(1) {
            assert(h[0].req == q);
        }
        if q == ReqId(2) {
            assert(h[1].req == q);
        }
    }
    assert(done_set(h) =~= ISet::empty().insert(ReqId(1)).insert(ReqId(2)));
}

} // verus!
