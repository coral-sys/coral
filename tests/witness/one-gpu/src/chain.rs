//! **The steps of the real session follow each other as the run's do** (`lemma_chains`), and they
//! took in the example's words, places and settings (`lemma_took_in`). A program looks at every
//! live step and at each client's request (`looks_right`): it compares their numbers, the step
//! before each, their rows and the settings. The session's invariant (`ExecutionParts::holds`)
//! gives the rest: that a batched request of a record has the chain that the engine keeps, and that
//! the run holds at each leaf what the step took in.
//!
//! The request must name no seed: a named seed, also the seed 0, sets the seventh settings word.
#[cfg(verus_keep_ghost)]
use super::deploy::*;
#[cfg(verus_keep_ghost)]
use super::is_run::OneParts;
#[cfg(verus_keep_ghost)]
use super::linked::*;
#[cfg(verus_keep_ghost)]
use super::data::one_words;
#[cfg(verus_keep_ghost)]
use super::fits::lemma_parts;
#[cfg(verus_keep_ghost)]
use super::run::*;
#[cfg(verus_keep_ghost)]
use super::size::TOKEN_AT;
#[cfg(verus_keep_ghost)]
use super::told::*;
#[cfg(verus_keep_ghost)]
use super::world::*;
#[cfg(verus_keep_ghost)]
use coral_decode_rules::token::rule::{
    lemma_node, lemma_position_word, lemma_token_links, position, settings, token_links,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::PageReusePolicy;
#[cfg(verus_keep_ghost)]
use coral_runtime_session::execution_state::built_of::shown::{ints_of, ShownStep};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::SubmittedAs;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::batch::Batch;
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::{TensorCodec, TensorDataV, WordKindData, numel};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::decode::DecodeSpec;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::links::LeafDependence;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::Backend;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::step_rule::StepRule;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{Depth, ReqId};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::tensor::{lemma_u32s_words, u32_bytes, u32s_bytes};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::optimization::eval::expand_lemmas::lemmas::{
    lemma_derive_fields, lemma_derive_node, lemma_expand, lemma_expand_cases,
};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{decode_word, le_u32};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::input_node;
use vstd::prelude::*;

verus! {

/// The bytes of the word `t`, below 256.
// verus-lint: allow(bytes): the four bytes of one word, which the example compares with what a client read
pub open spec fn word_bytes(t: u8) -> Seq<u8> {
    seq![t, 0u8, 0u8, 0u8]
}

/// The word in the token's leaf of step `s`, as a row: the prompt is a list of tokens, so a row of
/// it has no axis. Its bytes are those of the step's row of its record's block.
pub open spec fn leaf_row(s: nat) -> TensorDataV {
    TensorDataV {
        codec: TensorCodec::Int(WordKindData::U32),
        shape: Seq::empty(),
        bytes: Seq::new(
            4,
            |i: int| block_byte(step_record(s), (TOKEN_AT + 4 * step_row(s) + i) as nat),
        ),
    }
}

/// The settings of a greedy request that names no seed, and was given the seed 0.
pub open spec fn zero_settings() -> TensorDataV {
    TensorDataV {
        codec: TensorCodec::Int(WordKindData::U32),
        shape: seq![7nat],
        bytes: Seq::new(28, |i: int| 0u8),
    }
}

/// The step before, as a look shows it.
pub open spec fn before_is(b: Option<usize>, p: Option<nat>) -> bool {
    match p {
        None => b is None,
        Some(n) => b matches Some(m) && m == n,
    }
}

/// `a` is what the engine keeps of a live step, whatever words its chain took in.
pub open spec fn step_seen<P: PageReusePolicy, B: Backend, W>(
    x: OneParts<P, B, W>,
    a: ShownStep,
) -> bool {
    exists|words: Seq<u8>| #[trigger] x.step_shown(a, words)
}

/// `a` is step `s` of the run: its number, the step before it, its token, and its client, whose
/// request is number `q` and has the step's settings.
pub open spec fn step_right<P: PageReusePolicy, B: Backend, W>(
    x: OneParts<P, B, W>,
    a: ShownStep,
    s: nat,
    q: u64,
) -> bool {
    &&& step_seen(x, a) && a.number == s && before_is(a.before, step_before(s)) && a.stage == 0
        && a.input_token@ == leaf_row(s)
    &&& a.request == q && x.asked_shown(ReqId(q), node(2), settings_row(s))
}

/// What a look showed of step `s`, in a list that starts at step 1.
pub open spec fn seen_step(ss: Seq<ShownStep>, s: nat) -> ShownStep {
    ss[s - 1]
}

/// **What the program saw**: every step of the run, `ss`, each of the client that the run says;
/// `qs`: the clients' request numbers.
pub open spec fn looks_right<P: PageReusePolicy, B: Backend, W>(
    x: OneParts<P, B, W>,
    ss: Seq<ShownStep>,
    qs: Seq<u64>,
) -> bool {
    &&& ss.len() + 1 == n_steps()
    &&& forall|s: nat|
        1 <= s < n_steps() ==> step_right(
            x,
            #[trigger] seen_step(ss, s),
            s,
            qs[step_request(s) as int],
        )
}

/// The engine has the run's step before `s`.
proof fn lemma_before_right<P: PageReusePolicy, B: Backend, W>(
    x: OneParts<P, B, W>,
    ss: Seq<ShownStep>,
    qs: Seq<u64>,
    s: nat,
)
    requires
        looks_right(x, ss, qs),
        1 <= s < n_steps(),
    ensures
        match step_before(s) {
            None => x.before(StepId(s)) is None,
            Some(p) => x.before(StepId(s)) == Some(StepId(p)),
        },
{
    let a = seen_step(ss, s);
    assert(step_right(x, a, s, qs[step_request(s) as int]));
    let words = choose|words: Seq<u8>| #[trigger] x.step_shown(a, words);
    x.lemma_shown_before(a, words);
}

/// `c` is a chain in the engine's graph: its first step has none before it, and each other one has
/// the one that stands before it.
spec fn chained<P: PageReusePolicy, B: Backend, W>(x: OneParts<P, B, W>, c: Seq<StepId>) -> bool {
    forall|i: int|
        0 <= i < c.len() ==> x.before(#[trigger] c[i]) == if i == 0 {
            None::<StepId>
        } else {
            Some(c[i - 1])
        }
}

/// Two chains that end at one step are one.
proof fn lemma_one_chain<P: PageReusePolicy, B: Backend, W>(
    x: OneParts<P, B, W>,
    c: Seq<StepId>,
    d: Seq<StepId>,
)
    requires
        chained(x, c) && chained(x, d),
        c.len() > 0 && d.len() > 0 && c.last() == d.last(),
    ensures
        c == d,
    decreases c.len(),
{
    let (n, m) = (c.len() - 1, d.len() - 1);
    assert(x.before(c[n]) == x.before(d[m]));
    if n == 0 || m == 0 {
        assert(n == 0 && m == 0);
        assert(c =~= d);
    } else {
        let (c1, d1) = (c.drop_last(), d.drop_last());
        assert(c[n - 1] == d[m - 1]);
        assert forall|i: int| 0 <= i < c1.len() implies x.before(#[trigger] c1[i]) == if i == 0 {
            None::<StepId>
        } else {
            Some(c1[i - 1])
        } by {
            assert(c1[i] == c[i]);
        }
        assert forall|i: int| 0 <= i < d1.len() implies x.before(#[trigger] d1[i]) == if i == 0 {
            None::<StepId>
        } else {
            Some(d1[i - 1])
        } by {
            assert(d1[i] == d[i]);
        }
        lemma_one_chain(x, c1, d1);
        assert(c =~= c1.push(c.last()) && d =~= d1.push(d.last()));
    }
}

/// **Batched request `r` of record `k` has the run's chain**, once it is known to end at that
/// chain's last step.
pub proof fn lemma_chains<P: PageReusePolicy, B: Backend, W>(
    x: OneParts<P, B, W>,
    ss: Seq<ShownStep>,
    qs: Seq<u64>,
    k: nat,
    r: nat,
    bt: Batch,
)
    requires
        x.holds() && !x.stopped && looks_right(x, ss, qs),
        0 < k < n_records() && r < n_batch(k),
        k < x.path.lists.2.len() && x.kinds[k as int] == SubmittedAs::Tokens(bt),
        r < bt.den().len() && bt.den()[r as int].chain.len() > 0 && bt.den()[r as int].chain.last()
            == chain_of(k, r).last(),
    ensures
        bt.den()[r as int].chain == chain_of(k, r),
{
    let (c, d) = (bt.den()[r as int].chain, chain_of(k, r));
    x.lemma_row_before(k as int, bt, r as int);
    lemma_chain_known(k, r);
    assert forall|i: int| 0 <= i < d.len() implies x.before(#[trigger] d[i]) == if i == 0 {
        None::<StepId>
    } else {
        Some(d[i - 1])
    } by {
        lemma_before_right(x, ss, qs, d[i].0);
    }
    lemma_one_chain(x, c, d);
}

// ---------------------------------------------------------------- What the rule and the graph say
/// The rule's links on this deployment, as far as the leaves need them.
pub proof fn lemma_links_here<P: PageReusePolicy, B: Backend, W>(x: OneParts<P, B, W>)
    requires
        x.startup.rule.words() == one_words(),
    ensures
        x.links().input_node == node(0) && x.links().input_edge == EdgeId(0)
            && x.links().aux_input_kinds.len() == 0 && x.links().feed is None,
        x.links().marks(node(1), LeafDependence::ByPlace) && !x.links().marks(
            node(2),
            LeafDependence::ByPlace,
        ),
        x.links().marks(node(2), LeafDependence::ByRequestLocal),
        forall|at: Depth, n: GraphNodeId| #[trigger]
            x.startup.rule.place_leaf(at, n) == position(at(EdgeId(0))),
        forall|q: coral_spec::serving::request::ReqInput, sd: u64, at: Depth, n: GraphNodeId|
         #[trigger]
            x.startup.rule.request_leaf(q, sd, at, n) == settings(q, sd),
{
    let w = one_words();
    x.lemma_links_are();
    x.startup.rule.lemma_reads();
    lemma_token_links(w);
    lemma_node(0);
    lemma_node(1);
    lemma_node(2);
    let ls = x.links().leaves;
    assert(ls == seq![
        (node(1), LeafDependence::ByPlace),
        (node(2), LeafDependence::ByRequestLocal),
    ]);
    assert(ls[0] == (node(1), LeafDependence::ByPlace) && ls[1] == (
        node(2),
        LeafDependence::ByRequestLocal,
    ));
}

/// Nodes 1 and 2 are leaves of stage 0, and the graph pads nothing.
proof fn lemma_leaves_here(n: nat)
    requires
        n == 1 || n == 2,
    ensures
        ({
            let g = optimized_graph(one_d());
            &&& g.stages.contains_key(StageId(0)) && g.stages[StageId(0)].contains(node(n))
                && g.nodes.contains_key(node(n))
            &&& input_node(one_d(), node(n)) && g.padding.pad is None
        }),
{
    hide(one_d);
    lemma_parts();
    let (g1, cert, m) = (one_graph(), one_cert(), node(n));
    lemma_derive_fields(g1, cert);
    lemma_derive_node(g1, cert, m);
    assert(base_id(m) == m);
    assert(cert.rewrites[m] is Identity);
    lemma_expand_cases(g1, cert, m, m);
    lemma_expand(g1, cert, m, m);
    assert(optimized_graph(one_d()).nodes.contains_key(m));
    assert(g1.nodes[m] == one_nodes()[n as int]);
    assert(optimized_graph(one_d()).nodes[m].op == OpId(n));
}

/// The word in step `s`'s leaf means its number.
proof fn lemma_leaf_row(s: nat)
    requires
        1 <= s < n_steps(),
    ensures
        ints_of(leaf_row(s)) == seq![leaf_num(s) as real],
{
    let r = leaf_row(s);
    assert(numel(Seq::<nat>::empty()) == 1);
    assert(r.cell_width() == 4 && r.cell(0) =~= r.bytes);
    reveal(decode_word);
    assert(le_u32(r.bytes) == leaf_num(s));
    assert(r.words()[0] == leaf_num(s));
    assert(ints_of(r) =~= seq![leaf_num(s) as real]);
}

/// The settings mean seven zeros.
pub(crate) proof fn lemma_zero_settings()
    ensures
        ints_of(zero_settings()) == Seq::new(7, |i: int| 0real),
{
    let (r, w) = (zero_settings(), Seq::new(7, |i: int| 0u32));
    assert(u32_bytes(0) =~= seq![0u8, 0u8, 0u8, 0u8]);
    assert(r.bytes =~= u32s_bytes(w));
    lemma_u32s_words(r, w);
    assert(r.words().len() == 7);
    assert(ints_of(r) =~= Seq::new(7, |i: int| 0real));
}

// ---------------------------------------------------------------- What the steps took in
/// A step's place in the engine's graph is the run's.
proof fn lemma_place_right<P: PageReusePolicy, B: Backend, W>(
    x: OneParts<P, B, W>,
    ss: Seq<ShownStep>,
    qs: Seq<u64>,
    s: nat,
)
    requires
        looks_right(x, ss, qs) && x.startup.d == one_d(),
        1 <= s < n_steps(),
    ensures
        x.place(StepId(s)) == place_num(s),
    decreases s,
{
    hide(one_d);
    lemma_step_known(s);
    lemma_before_right(x, ss, qs, s);
    match step_before(s) {
        None => x.lemma_place_first(StepId(s)),
        Some(p) => {
            lemma_place_right(x, ss, qs, p);
            lemma_leaves_here(1);
            x.lemma_place_next(StepId(s), StepId(p));
        },
    }
}

/// The place of a step, as the run holds it.
proof fn lemma_place_in<P: PageReusePolicy, B: Backend, W>(x: OneParts<P, B, W>, s: ShownStep)
    requires
        x.holds() && !x.stopped && x.startup.d == one_d() && x.startup.rule.words() == one_words(),
        step_seen(x, s) && s.stage == 0 && x.place(StepId(s.number as nat)) <= u32::MAX,
    ensures
        x.took.values.contains_key(value_at(s.number as nat, 1)) && x.took.values[value_at(
            s.number as nat,
            1,
        )] == seq![x.place(StepId(s.number as nat)) as real],
{
    hide(one_d);
    lemma_links_here(x);
    lemma_leaves_here(1);
    let p = x.place(StepId(s.number as nat));
    assert forall|at: Depth| (#[trigger] x.startup.rule.place_leaf(at, node(1))).codec is Int by {
        coral_decode_rules::token::rule::lemma_position(at(EdgeId(0)));
    }
    let words = choose|words: Seq<u8>| #[trigger] x.step_shown(s, words);
    let at = x.lemma_shown_place(s, words, node(1));
    lemma_position_word(p);
    assert(position(p).words().len() == 1);
    assert(ints_of(position(p)) =~= seq![p as real]);
}

/// **What the leaves of step `s` hold**: the example's word, its place, and its settings.
pub proof fn lemma_took_in<P: PageReusePolicy, B: Backend, W>(
    x: OneParts<P, B, W>,
    ss: Seq<ShownStep>,
    qs: Seq<u64>,
    s: nat,
)
    requires
        x.holds() && !x.stopped && x.startup.d == one_d() && x.startup.rule.words() == one_words(),
        looks_right(x, ss, qs),
        1 <= s < n_steps(),
    ensures
        x.took.values.contains_key(value_at(s, 0)) && x.took.values.contains_key(value_at(s, 1))
            && x.took.values.contains_key(value_at(s, 2)),
        x.took.values[value_at(s, 0)] == seq![leaf_num(s) as real],
        x.took.values[value_at(s, 1)] == seq![place_num(s) as real],
        x.took.values[value_at(s, 2)] == Seq::new(7, |i: int| setting_num(s, i) as real),
{
    hide(one_d);
    let a = seen_step(ss, s);
    assert(step_right(x, a, s, qs[step_request(s) as int]));
    lemma_links_here(x);
    lemma_leaves_here(2);
    let words = choose|words: Seq<u8>| #[trigger] x.step_shown(a, words);
    // The word.
    x.lemma_shown_row(a, words);
    lemma_leaf_row(s);
    // The place.
    lemma_place_right(x, ss, qs, s);
    lemma_place_in(x, a);
    // The settings.
    lemma_settings_row(s);
    x.lemma_shown_asked(a, words, node(2), settings_row(s));
}

} // verus!
