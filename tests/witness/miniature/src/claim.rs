//! **The clean run serves two requests by the rule `ArgmaxOne`.** Their prompts are two rows each.
//! The first row is the same, and step 1 takes it in for both: that is the shared prefix, whose
//! page both read. Step 2 takes in request 1's second row and puts out its token, step 3 request
//! 2's. Each asks for one token, so each is done after it: request 1 gets the token 0 and request 2
//! the token 1.
//!
//! The overflow run is not used here: it never writes down request 1's token.
use crate::deployment::*;
use crate::optimized_graph::*;
use crate::model::*;
use crate::place::*;
use crate::rule::*;
#[cfg(verus_keep_ghost)]
use crate::run_ingress::*;
use crate::run_vals::*;
use crate::run_with::*;
use crate::seal_t1::*;
use coral_decode_rules::token::shared::*;
#[cfg(verus_keep_ghost)]
use coral_decode_rules::token::stream::*;
use coral_spec::model::value::{CodecIx, RuleIx, WordKindData};
use coral_plan_ir::plugin::decode::DecodeSpec;
use coral_plan_ir::plugin::links::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::{GhostNamedTensor, TensorCodec, TensorDataV, numel, tensor_named};
use coral_runtime_plugin::plugin::request_map::*;
use coral_runtime_plugin::plugin::step_rule::*;
use coral_runtime_plugin::plugin::*;
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::*;
use coral_spec::execution::run::*;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::links::LinksV;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{
    ChunkV, ReqId, ReqInput, ReqSpec, RequestMap, Served, chain_of, feed_parent, input_tokens,
    input_tensor, input_value, last_input, load_step, input_token_step, takes_input_token,
    took_input_tokens,
};

verus! {

// ---------------------------------------------------------------- Tensors
/// A tensor of `u32` words with one axis.
pub open spec fn words_tensor(ws: Seq<u32>) -> TensorDataV {
    TensorDataV {
        codec: TensorCodec::Int(WordKindData::U32),
        shape: seq![ws.len()],
        bytes: u32s_bytes(ws),
    }
}

/// Its words, and what it means.
proof fn lemma_words_tensor(ws: Seq<u32>, cx: CodecEnv)
    requires
        ws.len() > 0,
    ensures
        words_tensor(ws).wf() && words_tensor(ws).words() == ints(ws) && words_tensor(ws).count()
            == ws.len(),
        words_tensor(ws).meaning(cx) == Some(Seq::new(ws.len(), |i: int| ws[i] as real)),
{
    let t = words_tensor(ws);
    lemma_u32s_words(t, ws);
    assert(t.words().len() == t.count());
    assert(t.meaning(cx)->0 =~= Seq::new(ws.len(), |i: int| ws[i] as real));
}

/// The bytes of step `s`'s row: two numbers in BF16.
// verus-lint: allow(bytes): a request's row, as a client sends it
pub open spec fn row_bytes(s: nat) -> Seq<u8> {
    let (a, b) = (b1_tok_bits(true, s, 0), b1_tok_bits(true, s, 1));
    seq![b1_lo(a), b1_hi(a), b1_lo(b), b1_hi(b)]
}

/// The prompt of the request whose own step is `s`: step 1's row, then step `s`'s.
pub open spec fn prompt(s: nat) -> TensorDataV {
    TensorDataV {
        codec: TensorCodec::Table(CodecIx(0)),
        shape: seq![2nat, 2],
        bytes: row_bytes(1) + row_bytes(s),
    }
}

/// A row's two cells.
proof fn lemma_row_cells(t: TensorDataV, x: nat)
    requires
        t.codec == TensorCodec::Table(CodecIx(0)),
        t.shape == seq![2nat],
        t.bytes == row_bytes(x),
    ensures
        t.count() == 2,
        t.cell(0) == seq![b1_lo(b1_tok_bits(true, x, 0)), b1_hi(b1_tok_bits(true, x, 0))],
        t.cell(1) == seq![b1_lo(b1_tok_bits(true, x, 1)), b1_hi(b1_tok_bits(true, x, 1))],
{
    reveal_with_fuel(numel, 2);
    assert(seq![2nat].drop_last() =~= Seq::<nat>::empty());
    assert(t.count() == 2 && t.cell_width() == 2);
    let (a, b) = (b1_tok_bits(true, x, 0), b1_tok_bits(true, x, 1));
    assert(t.cell(0) =~= seq![b1_lo(a), b1_hi(a)]);
    assert(t.cell(1) =~= seq![b1_lo(b), b1_hi(b)]);
}

/// A row with step `x`'s bytes means step `x`'s input.
proof fn lemma_row_meaning(t: TensorDataV, x: nat)
    requires
        t.codec == TensorCodec::Table(CodecIx(0)),
        t.shape == seq![2nat],
        t.bytes == row_bytes(x),
        1 <= x <= 3,
    ensures
        t.meaning(b1_codecs()) == Some(b1_token_clean_of(x)),
{
    reveal(TensorDataV::table_meaning);
    reveal(b1_tok_bits);
    lemma_row_cells(t, x);
    lemma_b1_dec_small();
    lemma_b1_codecs_decode(CodecId(0), 0, seq![t.cell(0)]);
    lemma_b1_codecs_decode(CodecId(0), 0, seq![t.cell(1)]);
    let v = b1_token_clean_of(x);
    assert forall|i: int| 0 <= i < 2 implies #[trigger] (b1_codecs().decode)(
        CodecId(0),
        0,
        seq![t.cell(i)],
    ) == Scalar::Finite(v[i]) by {
        assert(i == 0 || i == 1);
    }
    assert(t.meaning(b1_codecs())->0 =~= v);
}

/// The prompt's rows mean the inputs of steps 1 and `s`.
proof fn lemma_prompt_rows(s: nat, i: int)
    requires
        s == 2 || s == 3,
        0 <= i < 2,
    ensures
        prompt(s).rows() == 2,
        prompt(s).row(i).meaning(b1_codecs()) == Some(
            b1_token_clean_of(
                if i == 0 {
                    1
                } else {
                    s
                },
            ),
        ),
{
    let t = prompt(s);
    let r = t.row(i);
    let x: nat = if i == 0 {
        1
    } else {
        s
    };
    assert(row_bytes(1).len() == 4 && row_bytes(s).len() == 4 && t.bytes.len() == 8);
    assert(t.rows() == 2);
    assert(8int / 2int == 4);
    let n = (t.bytes.len() / t.rows()) as int;
    assert(n == 4);
    vstd::arithmetic::mul::lemma_mul_basics(n);
    if i == 0 {
        assert(i * n == 0);
    } else {
        assert(i * n == 4);
    }
    assert(r.bytes == t.bytes.subrange(4 * i, 4 * i + 4));
    assert(i == 0 || i == 1);
    assert(r.shape =~= seq![2nat]);
    assert(r.bytes =~= row_bytes(x));
    lemma_row_meaning(r, x);
}

// ---------------------------------------------------------------- The requests
/// The request whose own step is `s`: it asks for one token, with settings that the rule does not
/// read.
pub open spec fn claim_input(s: nat) -> ReqInput {
    ReqInput {
        inputs: seq![GhostNamedTensor { name: "prompt"@, data: prompt(s) }],
        params: seq![
            GhostNamedTensor { name: "max_new"@, data: words_tensor(seq![1u32]) },
            GhostNamedTensor { name: "sampling"@, data: words_tensor(seq![0u32, 0, 0, 0]) },
        ],
        rule: RuleIx(0),
    }
}

/// Where it sits in the run: step 1 is shared, and step `s` takes in its last row and puts out its
/// token.
pub open spec fn claim_spec(s: nat) -> ReqSpec {
    ReqSpec {
        input: claim_input(s),
        resolved_seed: 0,
        base: 1,
        first_out: s,
        own: ISet::empty().insert(StepId(s)),
    }
}

/// The request table: requests 1 and 2.
pub open spec fn claim_table() -> RequestMap {
    Map::empty().insert(ReqId(1), claim_spec(2)).insert(ReqId(2), claim_spec(3))
}

/// The clean run with its requests.
pub open spec fn claim_served() -> Served {
    Served { sem: b1_sem(mini_tol()), d: b1_deployment(), r: b1_run_with(true), m: claim_table() }
}

/// Its parameters, by name.
proof fn lemma_claim_params(s: nat)
    ensures
        claim_input(s).param("max_new"@) == Some(words_tensor(seq![1u32])),
        claim_input(s).param("sampling"@) == Some(words_tensor(seq![0u32, 0, 0, 0])),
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

/// What they are: a budget of one, and four zeros.
proof fn lemma_claim_words()
    ensures
        ({
            let (one, zeros) = (words_tensor(seq![1u32]), words_tensor(seq![0u32, 0, 0, 0]));
            &&& one.wf() && one.codec is Int && one.count() == 1 && one.words()[0] == 1
            &&& zeros.wf() && zeros.codec is Int && zeros.count() == 4
            &&& forall|i: int| 0 <= i < 4 ==> #[trigger] zeros.words()[i] == 0
        }),
{
    let zeros = seq![0u32, 0, 0, 0];
    lemma_words_tensor(seq![1u32], b1_codecs());
    lemma_words_tensor(zeros, b1_codecs());
    assert forall|i: int| 0 <= i < 4 implies #[trigger] words_tensor(zeros).words()[i] == 0 by {
        assert(ints(zeros)[i] == zeros[i]);
    }
}

/// The request's parameters are good, and it asks for one token.
proof fn lemma_claim_input(s: nat)
    requires
        s == 2 || s == 3,
    ensures
        params_ok(claim_input(s)) && max_new(claim_input(s)) == 1,
{
    lemma_claim_params(s);
    lemma_claim_words();
    lemma_prompt_rows(s, 0);
    lemma_plain_params(claim_input(s));
}

// ---------------------------------------------------------------- The steps
/// The run's steps, their stages and parents, and what each took in.
proof fn lemma_mini_steps()
    ensures
        ({
            let r = b1_run_with(true);
            &&& r.step_graph == b1_step_graph() && r.step_graph.steps.len() == 4 && r.engine_fed
                == ISet::<ValueId>::empty()
            &&& r.step_graph.steps[0].stage == StageId(2) && r.step_graph.steps[1].stage == StageId(
                0,
            )
            &&& r.step_graph.steps[2].stage == StageId(1) && r.step_graph.steps[3].stage == StageId(
                1,
            )
            &&& forall|e: EdgeId| #[trigger]
                parent(r.step_graph, StepId(1), e) == (if e == EdgeId(1) {
                    Some(StepId(0))
                } else {
                    None
                })
            &&& forall|s: nat, e: EdgeId|
                2 <= s <= 3 ==> #[trigger] parent(r.step_graph, StepId(s), e) == (if e == EdgeId(
                    1,
                ) {
                    Some(StepId(0))
                } else if e == EdgeId(0) {
                    Some(StepId(1))
                } else {
                    None
                })
            &&& forall|s: StepId| #[trigger]
                takes_input_token(r, argmax_links(), s) <==> 1 <= s.0 <= 3
            &&& forall|s: nat|
                1 <= s <= 3 ==> r.ingress[#[trigger] input_value(argmax_links(), StepId(s))]
                    == b1_token_clean_of(s)
        }),
{
    lemma_b1_rw_fields(true);
    assert(b1_run_with(true).engine_fed == ISet::<ValueId>::empty()) by {
        reveal(b1_run_with);
    }
}

/// The rows of a request go in at step 1 and at its own step.
proof fn lemma_mini_chain(s: nat)
    requires
        s == 2 || s == 3,
    ensures
        chain_of(b1_run_with(true), argmax_links(), claim_spec(s)) == seq![StepId(1), StepId(s)],
{
    lemma_mini_steps();
    let g = b1_run_with(true).step_graph;
    lemma_chain_first(g, EdgeId(0), StepId(1));
    lemma_chain_step(g, EdgeId(0), StepId(s), StepId(1));
    assert(seq![StepId(1)].push(StepId(s)) =~= seq![StepId(1), StepId(s)]);
}

/// The one node of the rewritten graph that a client fills is the row's, and the serving steps have
/// it.
proof fn lemma_mini_graph()
    ensures
        ({
            let (g, step_graph) = (optimized_graph(b1_deployment()), b1_run_with(true).step_graph);
            &&& forall|n: GraphNodeId| #[trigger]
                g.nodes.contains_key(n) && input_node(b1_deployment(), n) ==> n == b1_n_tok()
            &&& forall|s: nat|
                1 <= s <= 3 ==> instantiated(
                    g,
                    step_graph,
                    #[trigger] input_value(argmax_links(), StepId(s)),
                )
            &&& forall|s: StepId| !#[trigger] is_pad(g, step_graph, s)
        }),
{
    reveal(b1_expand_facts);
    reveal(b1_kind_of_op);
    reveal(b1_node_of);
    reveal(b1_optimized_graph_node);
    lemma_mini_steps();
    lemma_b1_deployment();
    lemma_b1_expand_facts();
    lemma_b1_optimized_graph_no_pad();
    lemma_b1_optimized_graph_entry_facts();
    lemma_b1_optimized_graph_shape_from_expand();
    let (g1, c) = (b1_reference_graph(), b1_cert());
    let g = optimized_graph(b1_deployment());
    assert(g == derive(g1, c));
    assert forall|n: GraphNodeId| #[trigger]
        g.nodes.contains_key(n) && input_node(b1_deployment(), n) implies n == b1_n_tok() by {
        let b = base_id(n);
        lemma_b1_reference_graph_node(b);
        assert(g1.nodes.contains_key(b) && expand(g1, c, b).contains_key(n));
        assert(b == b1_nid(n.base));
        assert(expand(g1, c, b1_nid(n.base)) == b1_expansion(n.base));
        assert(b1_optimized_graph_id(n));
        lemma_b1_optimized_graph_at(g, n);
        lemma_b1_optimized_graph_kind(g, g.nodes[n].op);
    }
    assert forall|s: nat| 1 <= s <= 3 implies instantiated(
        g,
        b1_run_with(true).step_graph,
        #[trigger] input_value(argmax_links(), StepId(s)),
    ) by {
        let n = b1_n_tok();
        lemma_b1_optimized_graph_inst(s, 0);
        lemma_b1_optimized_graph_at(g, n);
        lemma_b1_reference_graph_stage(b1_step_graph().steps[s as int].stage, n);
        assert(input_value(argmax_links(), StepId(s)) == (ValueId {
            step: StepId(s),
            node: b1_nid(0),
        }));
    }
}

// ---------------------------------------------------------------- The request table
/// Row `i` of its prompt went in at its step: step 1, then its own.
proof fn lemma_mini_row(s: nat, i: int)
    requires
        s == 2 || s == 3,
        0 <= i < 2,
    ensures
        ({
            let (r, l, x) = (
                b1_run_with(true),
                argmax_links(),
                StepId(
                    if i == 0 {
                        1
                    } else {
                        s
                    },
                ),
            );
            &&& takes_input_token(r, l, x) && feed_parent(r.step_graph, l, x) is None
            &&& input_tokens(claim_input(s)).len() == 2
            &&& input_tokens(claim_input(s))[i].meaning(b1_codecs()) == Some(
                r.ingress[input_value(l, x)],
            )
        }),
{
    lemma_mini_steps();
    lemma_prompt_rows(s, i);
    let x: nat = if i == 0 {
        1
    } else {
        s
    };
    assert(input_tensor(claim_input(s)) == prompt(s));
    assert(input_tokens(claim_input(s))[i] == prompt(s).row(i));
    assert(b1_run_with(true).ingress[input_value(argmax_links(), StepId(x))] == b1_token_clean_of(
        x,
    ));
}

/// Two steps that took a row each took the rows.
proof fn lemma_took_two(
    r: Run,
    l: LinksV,
    cx: CodecEnv,
    a: StepId,
    b: StepId,
    rows: Seq<TensorDataV>,
)
    requires
        rows.len() == 2,
        takes_input_token(r, l, a) && feed_parent(r.step_graph, l, a) is None && rows[0].meaning(cx)
            == Some(r.ingress[input_value(l, a)]),
        takes_input_token(r, l, b) && feed_parent(r.step_graph, l, b) is None && rows[1].meaning(cx)
            == Some(r.ingress[input_value(l, b)]),
    ensures
        took_input_tokens(r, l, cx, seq![a, b], rows),
{
    reveal(took_input_tokens);
}

/// Its input steps took in its prompt's rows, one a step.
proof fn lemma_mini_rows(s: nat)
    requires
        s == 2 || s == 3,
    ensures
        input_tokens(claim_input(s)).len() == 2,
        took_input_tokens(
            b1_run_with(true),
            argmax_links(),
            b1_codecs(),
            seq![StepId(1), StepId(s)],
            input_tokens(claim_input(s)),
        ),
{
    lemma_mini_row(s, 0);
    lemma_mini_row(s, 1);
    lemma_took_two(
        b1_run_with(true),
        argmax_links(),
        b1_codecs(),
        StepId(1),
        StepId(s),
        input_tokens(claim_input(s)),
    );
}

/// The parents of its steps are the shared step, or the load step on the load edge.
proof fn lemma_mini_parents(s: nat)
    requires
        s == 2 || s == 3,
    ensures
        parents_stay(
            claim_served(),
            argmax_links(),
            claim_input(s),
            seq![StepId(1), StepId(s)],
            claim_spec(s).own,
        ),
{
    let (w, l, c, own) = (
        claim_served(),
        argmax_links(),
        seq![StepId(1), StepId(s)],
        claim_spec(s).own,
    );
    lemma_mini_steps();
    reveal(parents_stay);
    reveal(parents_in);
    assert(c[0] == StepId(1) && c[1] == StepId(s));
    assert(c.contains(StepId(1)));
    assert(load_step(w, l, StepId(0)));
    assert forall|x: StepId| #[trigger] own.contains(x) implies parents_in(
        w,
        l,
        claim_input(s),
        x,
        |p: StepId| own.contains(p) || c.contains(p),
    ) by {
        assert(x == StepId(s));
    }
    assert forall|i: int| 0 <= i < c.len() implies parents_in(
        w,
        l,
        claim_input(s),
        #[trigger] c[i],
        |p: StepId| c.contains(p),
    ) by {
        assert(i == 0 || i == 1);
    }
}

/// Both its steps are ones that take a row in, and the second is its own.
proof fn lemma_mini_own(s: nat)
    requires
        s == 2 || s == 3,
    ensures
        ({
            let (w, l, c) = (claim_served(), argmax_links(), seq![StepId(1), StepId(s)]);
            &&& input_token_step(w, l, StepId(1)) && input_token_step(w, l, StepId(s))
            &&& own_input(w.r, l, c, claim_spec(s))
        }),
{
    let (w, l, c) = (claim_served(), argmax_links(), seq![StepId(1), StepId(s)]);
    lemma_mini_steps();
    lemma_mini_graph();
    assert(instantiated(optimized_graph(w.d), w.r.step_graph, input_value(l, StepId(1))));
    assert(instantiated(optimized_graph(w.d), w.r.step_graph, input_value(l, StepId(s))));
    reveal(input_token_step);
    assert(c[0] == StepId(1) && c[1] == StepId(s));
    reveal(own_input);
}

/// A request whose rows go in at `a` and `b`, the second its own and its first output's, is placed
/// as the request map asks.
proof fn lemma_two_steps(w: Served, l: LinksV, q: ReqSpec, a: StepId, b: StepId)
    requires
        chain_of(w.r, l, q) == seq![a, b],
        last_input(w.r, l, q) is Some,
        StepId(q.first_out) == b && q.own == ISet::<StepId>::empty().insert(b),
        b.0 < w.r.step_graph.steps.len(),
        w.r.step_graph.steps[b.0 as int].stage == l.first_stage && l.first_stage != l.load_stage,
        l.input_first,
        took_input_tokens(w.r, l, w.sem.codecs, seq![a, b], input_tokens(q.input)),
        input_token_step(w, l, a) && input_token_step(w, l, b),
        own_input(w.r, l, seq![a, b], q),
        parents_stay(w, l, q.input, seq![a, b], q.own),
        values_ok(w, l, seq![a, b], q),
        reads_own(w, l, q.own, b),
    ensures
        request_ok(w, l, q),
{
    let c = seq![a, b];
    assert(c[0] == a && c[1] == b);
    assert(c.contains(c[1]));
    reveal(request_ok);
}

/// Its own step has the prompt's last row, and reads the shared step, the load step and itself.
proof fn lemma_mini_ends(s: nat)
    requires
        s == 2 || s == 3,
    ensures
        last_input(b1_run_with(true), argmax_links(), claim_spec(s)) is Some,
        reads_own(claim_served(), argmax_links(), claim_spec(s).own, StepId(s)),
        s < b1_run_with(true).step_graph.steps.len(),
        b1_run_with(true).step_graph.steps[s as int].stage == argmax_links().first_stage,
{
    lemma_mini_steps();
}

/// Each request is placed in the run as the request map asks.
proof fn lemma_mini_request(s: nat)
    requires
        s == 2 || s == 3,
    ensures
        request_ok(claim_served(), argmax_links(), claim_spec(s)),
{
    lemma_mini_chain(s);
    lemma_mini_rows(s);
    lemma_mini_parents(s);
    lemma_mini_own(s);
    lemma_mini_ends(s);
    lemma_mini_steps();
    lemma_b1_lone();
    reveal(steps_lone);
    lemma_no_kind_values(claim_served(), argmax_links(), seq![StepId(1), StepId(s)], claim_spec(s));
    lemma_two_steps(claim_served(), argmax_links(), claim_spec(s), StepId(1), StepId(s));
}

/// **The request table is right.**
proof fn lemma_mini_map()
    ensures
        request_map_ok(claim_served(), argmax_links()),
{
    lemma_mini_request(2);
    lemma_mini_request(3);
    let m = claim_table();
    assert(m[ReqId(1)] == claim_spec(2) && m[ReqId(2)] == claim_spec(3));
    assert(steps_lone(claim_served().r.step_graph)) by {
        lemma_mini_steps();
        lemma_b1_lone();
    }
    lemma_lone_stay(claim_served(), argmax_links());
    lemma_no_kind_loaded(claim_served(), argmax_links());
    reveal(request_map_ok);
}

/// No other leaf is a client's, so none is asked for a value.
proof fn lemma_mini_other_leaves()
    ensures
        leaves_ok(
            claim_served(),
            argmax_links(),
            rule_place::<MiniOps, ArgmaxOne>(ArgmaxOne),
            rule_request::<MiniOps, ArgmaxOne>(ArgmaxOne),
        ),
{
    lemma_mini_graph();
    reveal(leaves_ok);
}

// ---------------------------------------------------------------- The history
/// The token of the request whose own step is `s`: 0 for step 2, 1 for step 3.
pub open spec fn claim_token(s: nat) -> TensorDataV {
    words_tensor(seq![(s - 2) as u32])
}

/// What it got: that token, as its first and last chunk.
pub open spec fn claim_entry(s: nat) -> Delivered<()> {
    let q = ReqId((s - 1) as u64);
    Delivered {
        req: q,
        record: s,
        judged: None,
        commit: GhostCommit { req: q, outs: seq![claim_token(s)], steps: seq![StepId(s)] },
        cut: GhostCut {
            chunk: Some(ChunkV { at: 0, data: claim_token(s), settled: true }),
            ending: Ending::Done,
        },
        before: (),
        after: (),
    }
}

/// The history: request 1's token, then request 2's.
pub open spec fn claim_history() -> Deliveries<()> {
    seq![claim_entry(2), claim_entry(3)]
}

/// Its token is a word below 2, and means what its step put out.
proof fn lemma_mini_token(s: nat)
    requires
        s == 2 || s == 3,
    ensures
        token(claim_token(s), 2) && claim_token(s).count() == 1,
        claim_token(s).meaning(b1_codecs()) == Some(b1_emitted(true)[s - 2].out),
{
    let v = (s - 2) as u32;
    lemma_words_tensor(seq![v], b1_codecs());
    assert(claim_token(s).words()[0] == v);
    assert(b1_emitted(true)[s - 2].out =~= Seq::new(1, |i: int| seq![v][i] as real));
}

/// Record `s` ran its step.
proof fn lemma_mini_in(s: nat)
    requires
        s == 2 || s == 3,
    ensures
        in_invocation(b1_run_with(true), s as int, StepId(s)),
{
    crate::emit::lemma_b1_e_rec(true, s);
}

/// The run wrote its token down there.
proof fn lemma_mini_emitted(s: nat)
    requires
        s == 2 || s == 3,
    ensures
        emitted_at(
            b1_sem(mini_tol()),
            b1_run_with(true),
            s,
            StepId(s),
            argmax_links().output,
            claim_token(s),
        ),
{
    reveal(emitted_at);
    lemma_b1_rw_fields(true);
    lemma_mini_token(s);
    let e = b1_run_with(true).emitted[s - 2];
    assert(e.invocation == s && e.value == (ValueId {
        step: StepId(s),
        node: argmax_links().output,
    }));
}

/// So its entry came through at its step.
proof fn lemma_mini_ran(s: nat)
    requires
        s == 2 || s == 3,
    ensures
        commit_ran(b1_sem(mini_tol()), b1_run_with(true), argmax_links().output, claim_entry(s)),
{
    lemma_mini_in(s);
    lemma_mini_emitted(s);
    reveal(commit_ran::<()>);
    let c = claim_entry(s).commit;
    assert(c.steps.len() == 1 && c.steps[0] == StepId(s) && c.outs[0] == claim_token(s));
}

/// The entry is the token cut of its step's output, and the step is its request's own.
proof fn lemma_mini_entry(s: nat)
    requires
        s == 2 || s == 3,
    ensures
        token_cut_ok(claim_entry(s).commit, claim_input(s), 0, claim_entry(s).cut),
        entry_owned(claim_table(), claim_entry(s)),
{
    reveal(entry_owned::<()>);
    lemma_mini_token(s);
    lemma_claim_input(s);
    lemma_last_token_cut(claim_entry(s).commit, claim_input(s), 0, claim_entry(s).cut);
}

// ---------------------------------------------------------------- Together
/// Every delivered step is its request's own.
proof fn lemma_mini_owned()
    ensures
        steps_owned(claim_table(), claim_history()),
{
    lemma_mini_entry(2);
    lemma_mini_entry(3);
    reveal(steps_owned::<()>);
}

/// What the rule asks of an entry that is its request's first and only one.
#[verifier::opaque]
spec fn first_ok(w: Served, e: Delivered<()>) -> bool {
    &&& w.m.contains_key(e.req) && e.judged is None
    &&& e.commit.steps == seq![StepId(w.m[e.req].first_out)]
    &&& e.commit.outs.len() == 1 && argmax_tokens().contains(e.commit.outs[0])
    &&& commit_ran(w.sem, w.r, argmax_links().output, e)
    &&& token_cut_ok(e.commit, w.m[e.req].input, 0, e.cut)
}

/// The request of step `s` in the table.
proof fn lemma_mini_table(s: nat)
    requires
        s == 2 || s == 3,
    ensures
        claim_table().contains_key(claim_entry(s).req),
        claim_table()[claim_entry(s).req] == claim_spec(s),
{
    let m = claim_table();
    assert(m[ReqId(1)] == claim_spec(2) && m[ReqId(2)] == claim_spec(3));
}

/// An entry is one if its request is `q` in the table, and it has `q`'s first output step alone,
/// with a token cut as the rule cuts.
proof fn lemma_first_of(w: Served, e: Delivered<()>, q: ReqSpec)
    requires
        w.m.contains_key(e.req) && w.m[e.req] == q,
        e.judged is None,
        e.commit.steps == seq![StepId(q.first_out)],
        e.commit.outs.len() == 1 && token(e.commit.outs[0], 2),
        commit_ran(w.sem, w.r, argmax_links().output, e),
        token_cut_ok(e.commit, q.input, 0, e.cut),
    ensures
        first_ok(w, e),
{
    reveal(first_ok);
}

/// The entry of step `s` is one.
proof fn lemma_mini_first(s: nat)
    requires
        s == 2 || s == 3,
    ensures
        first_ok(claim_served(), claim_entry(s)),
{
    lemma_mini_token(s);
    lemma_mini_ran(s);
    lemma_mini_entry(s);
    lemma_mini_table(s);
    lemma_first_of(claim_served(), claim_entry(s), claim_spec(s));
}

/// Two such entries of two requests are a history of the rule.
proof fn lemma_two_first(w: Served, a: Delivered<()>, b: Delivered<()>)
    requires
        a.req != b.req,
        first_ok(w, a) && first_ok(w, b),
    ensures
        stream_ok(argmax_shape(), w, seq![a, b]),
{
    reveal(first_ok);
    lemma_first_outputs(argmax_shape(), w, seq![a, b]);
}

/// The history is one of the rule's.
proof fn lemma_mini_log()
    ensures
        stream_ok(argmax_shape(), claim_served(), claim_history()),
{
    lemma_mini_first(2);
    lemma_mini_first(3);
    lemma_two_first(claim_served(), claim_entry(2), claim_entry(3));
}

/// **The clean run's requests and history meet the rule's conditions**: the request table is right,
/// every delivered step is its request's own, and the history is one of the rule's.
pub proof fn lemma_mini_requests()
    ensures
        rule_requests_ok::<MiniOps, ArgmaxOne>(claim_served(), ArgmaxOne),
        steps_owned(claim_table(), claim_history()),
        <ArgmaxOne as StepRule<MiniOps>>::log_ok(&ArgmaxOne, claim_served(), claim_history()),
{
    lemma_mini_map();
    lemma_mini_other_leaves();
    lemma_mini_owned();
    lemma_mini_log();
}

} // verus!
