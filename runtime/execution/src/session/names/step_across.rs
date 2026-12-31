//! **The step before a batch token, where the rule has an edge of its own for it.** Most rules have
//! one edge along which the steps of a request follow one another, and the step before is the one
//! ahead in the request's chain: the names of the batch say it (`frame_names`, group -3). A round
//! of a block follows two steps: the last one of the prompt, on the edge of the chain, and the
//! round before, on the edge between records. The step graph says which one that is, for every
//! step. So a record's names take it from there and lay it over those of the batch
//! (`across_names`), as they lay the kept outputs over them. The batch itself says nothing of it.
//!
//! Where the rule has one edge nothing is laid over, and the names are those of the batch.
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, dead_code))]
#[cfg(verus_keep_ghost)]
use super::edges::session_edges;
#[cfg(verus_keep_ghost)]
use super::previous_steps::{carries_chain, lemma_batch_token_keys, lemma_row_parent};
use super::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::store_driver::has_words_match_batch;
use coral_runtime_table_checks::staged_facts::record_states::RequestStateRead;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::step_graph_wf;
use coral_spec::model::graph::StepId;
use vstd::prelude::*;

verus! {

/// For each step that a record runs, the step before it on the edge between records, if that edge
/// is not the one along which a request's chain runs. `None`: the rule has one edge for both, so
/// the chain says it.
pub type Across = Option<Seq<Option<StepId>>>;

/// The step that key `k` names, if it names one: key `(-3, t)` entry `t` of `a`, and every other
/// key what it names in `n`.
// verus-lint: allow(no-new-open-spec): the names proof reads one key at a time
pub open spec fn across_step(n: Names, a: Seq<Option<StepId>>, k: ItemKey) -> Option<StepId> {
    if k.group != -3 && n.contains_key(k) {
        Some(n[k])
    } else if k.group == -3 && 0 <= k.index < a.len() {
        a[k.index]
    } else {
        None
    }
}

/// The names `n`, where key `(-3, t)` stands for entry `t` of `a`, or for nothing (`across_step`).
// verus-lint: allow(no-new-open-spec): a choice of two maps
pub open spec fn across_names(n: Names, a: Across) -> Names {
    match a {
        None => n,
        Some(a) => IMap::new(
            |k: ItemKey| across_step(n, a, k) is Some,
            |k: ItemKey| across_step(n, a, k)->0,
        ),
    }
}

/// `across_names` for a record of tokens. No other record runs a round of a batch.
// verus-lint: allow(no-new-open-spec): one case of the kind
pub open spec fn laid_across(kind: SubmittedAs, n: Names, a: Across) -> Names {
    if kind is Tokens {
        across_names(n, a)
    } else {
        n
    }
}

/// **`names` are the names `n` of the record's batched requests, with the kept outputs `prev`**
/// (`with_kept`). In a record of tokens key `(-3, t)` may name another step than the batch says
/// (`batch_over`).
// verus-lint: allow(no-new-open-spec): two cases of the kind
pub open spec fn names_over(names: Names, kind: SubmittedAs, n: Names, prev: Seq<StepId>) -> bool {
    match kind {
        SubmittedAs::Tokens(b) => batch_over(names, b, n, prev),
        _ => names == n,
    }
}

/// `names_over` of a record of tokens: something may be laid across the names of the batch. Which
/// step key `(-3, t)` then names says `backs_named`.
#[verifier::opaque]
pub open spec fn batch_over(names: Names, b: Batch, n: Names, prev: Seq<StepId>) -> bool {
    exists|a: Across| names == #[trigger] value_names(kept_names(across_names(n, a), prev), b.held@)
}

/// **Key `(-3, t)` names the step before the `t`-th step that the record runs**, on the edge `e` of
/// the step graph `d`, and nothing if there is none. No other key of the group has a name.
#[verifier::opaque]
pub open spec fn backs_named(names: Names, d: StepGraph, e: EdgeId, steps: Seq<StepId>) -> bool {
    &&& forall|t: int| 0 <= t < steps.len() ==> (#[trigger] steps[t]).0 < d.steps.len()
    &&& forall|k: ItemKey|
        k.group == -3 ==> (#[trigger] names.contains_key(k) <==> 0 <= k.index < steps.len()
            && parent(d, steps[k.index], e) is Some)
    &&& forall|k: ItemKey|
        k.group == -3 && #[trigger] names.contains_key(k) ==> parent(d, steps[k.index], e) == Some(
            names[k],
        )
}

/// `backs_named` of a record of tokens. The other kinds name no step before by a batch.
// verus-lint: allow(no-new-open-spec): one case of the kind
pub open spec fn kind_backs_named(
    kind: SubmittedAs,
    sub: SubmittedInvocation,
    d: StepGraph,
    g: StepSchema,
) -> bool {
    kind is Tokens ==> backs_named(sub.names, d, session_edges(g).back, sub.steps)
}

/// **The word `has` says whether there is a step before the first one that the record runs**, on
/// the edge `on.1` of the step graph `on.0`, for each batched request that runs something.
#[verifier::opaque]
pub open spec fn has_words_match_graph(
    w: Seq<RequestStateRead>,
    on: (StepGraph, EdgeId),
    b: Seq<BatchedRequest>,
) -> bool {
    w.len() == b.len() && forall|s: int|
        0 <= s < b.len() && (#[trigger] b[s]).count > 0 ==> w[s].has == (parent(
            on.0,
            b[s].chain[b[s].chain.len() - b[s].count],
            on.1,
        ) is Some)
}

// ---------------------------------------------------------------- What the names say
/// The names that a record goes out with are of this form, whatever is laid across.
pub proof fn lemma_names_over(kind: SubmittedAs, n: Names, a: Across, prev: Seq<StepId>)
    ensures
        names_over(with_kept(kind, laid_across(kind, n, a), prev), kind, n, prev),
{
    reveal(batch_over);
}

/// **What each key names**: `(-4, i)` step `prev[i]`, a key of a kept value the step whose value
/// the unit holds, and every other key but those of group -3 what it names in `n`.
pub proof fn lemma_over_keys(names: Names, b: Batch, n: Names, prev: Seq<StepId>)
    requires
        batch_over(names, b, n, prev),
    ensures
        forall|k: ItemKey|
            #![trigger names.contains_key(k)]
            #![trigger names[k]]
            k.group == -4 ==> (names.contains_key(k) <==> 0 <= k.index < prev.len()) && (
            names.contains_key(k) ==> names[k] == prev[k.index]),
        forall|k: ItemKey|
            k.group > -4 && k.group != -3 ==> (#[trigger] names.contains_key(k) <==> n.contains_key(
                k,
            )) && (names.contains_key(k) ==> names[k] == n[k]),
        forall|k: u64, u: nat| #[trigger]
            b.held@.contains_key((k as nat, u)) ==> ({
                let key = ItemKey { group: value_group(k), index: u as int };
                names.contains_key(key) && names[key] == b.held@[(k as nat, u)]
            }),
{
    reveal(batch_over);
    let a = choose|a: Across|
        names == #[trigger] value_names(kept_names(across_names(n, a), prev), b.held@);
    let m = across_names(n, a);
    lemma_kept_names(m, prev);
    lemma_value_names(kept_names(m, prev), b.held@);
    assert forall|k: ItemKey| k.group > -4 && k.group != -3 implies (#[trigger] names.contains_key(
        k,
    ) <==> n.contains_key(k)) && (names.contains_key(k) ==> names[k] == n[k]) by {
        assert(kept_names(m, prev).contains_key(k) <==> m.contains_key(k));
    }
    assert forall|k: ItemKey|
        #![trigger names.contains_key(k)]
        #![trigger names[k]]
        k.group == -4 implies (names.contains_key(k) <==> 0 <= k.index < prev.len()) && (
    names.contains_key(k) ==> names[k] == prev[k.index]) by {
        assert(names.contains_key(k) <==> kept_names(m, prev).contains_key(k));
        if 0 <= k.index < prev.len() {
            let p = prev[k.index];
            assert(k == ItemKey { group: -4, index: k.index });
            assert(kept_names(m, prev).contains_key(k) && kept_names(m, prev)[k] == p);
            assert(names[k] == p);
        }
    }
}

/// What `backs_named` says of one key.
pub proof fn lemma_back_key(names: Names, d: StepGraph, e: EdgeId, steps: Seq<StepId>, k: ItemKey)
    requires
        backs_named(names, d, e, steps),
        k.group == -3,
    ensures
        names.contains_key(k) <==> 0 <= k.index < steps.len() && parent(
            d,
            steps[k.index],
            e,
        ) is Some,
        names.contains_key(k) ==> steps[k.index].0 < d.steps.len() && parent(d, steps[k.index], e)
            == Some(names[k]),
{
    reveal(backs_named);
    assert(names.contains_key(k) || !names.contains_key(k));
    if names.contains_key(k) {
        assert(steps[k.index].0 < d.steps.len());
    }
}

/// **A record names only steps below the end of the graph `d`**, if its batch does, and the kept
/// outputs and values are of such steps: a step before one of its own is that step's parent.
pub proof fn lemma_over_below(
    names: Names,
    b: Batch,
    n: Names,
    prev: Seq<StepId>,
    on: (StepGraph, EdgeId),
    steps: Seq<StepId>,
)
    requires
        batch_over(names, b, n, prev),
        backs_named(names, on.0, on.1, steps) && step_graph_wf(on.0),
        forall|k: ItemKey| #[trigger] n.contains_key(k) ==> n[k].0 < on.0.steps.len(),
        forall|i: int| 0 <= i < prev.len() ==> (#[trigger] prev[i]).0 < on.0.steps.len(),
        forall|at: (nat, nat)| #[trigger]
            b.held@.contains_key(at) ==> b.held@[at].0 < on.0.steps.len(),
    ensures
        forall|k: ItemKey| #[trigger] names.contains_key(k) ==> names[k].0 < on.0.steps.len(),
{
    reveal(batch_over);
    let end = on.0.steps.len();
    let a = choose|a: Across|
        names == #[trigger] value_names(kept_names(across_names(n, a), prev), b.held@);
    let m = across_names(n, a);
    lemma_kept_names(m, prev);
    lemma_value_names(kept_names(m, prev), b.held@);
    assert forall|k: ItemKey| #[trigger] m.contains_key(k) implies m[k].0 < end by {
        if k.group == -3 {
            assert(kept_names(m, prev).contains_key(k));
            assert(names.contains_key(k) && names[k] == m[k]);
            lemma_back_key(names, on.0, on.1, steps, k);
        } else {
            assert(n.contains_key(k));
        }
    }
    lemma_kept_below(m, prev, end);
    lemma_value_below(kept_names(m, prev), b.held@, end);
}

/// Batch token `i` of batched request `s` runs the step at its position in the request's chain.
pub proof fn lemma_own_step(b: Seq<BatchedRequest>, s: int, i: int)
    requires
        0 <= s < b.len() && 0 <= i < b[s].count && b[s].wf(),
    ensures
        ({
            let (t, at) = (first_token_index(b, s) + i, b[s].chain.len() - b[s].count + i);
            &&& 0 <= t < batch_steps(b, b.len() as int).len() && 0 <= at < b[s].chain.len()
            &&& batch_steps(b, b.len() as int)[t] == b[s].chain[at]
        }),
{
    reveal(BatchedRequest::wf);
    lemma_batch_steps(b, b.len() as int, s, i);
    assert(b[s].chain[b[s].chain.len() - b[s].count + i] == StepId((b[s].first + i) as nat));
}

// ---------------------------------------------------------------- Where they come from
/// The kept outputs and values take none of the keys `(-3, t)`, so the names `m` name the steps
/// before exactly if they do with those laid over them.
pub proof fn lemma_backs_kept(
    m: Names,
    b: Batch,
    prev: Seq<StepId>,
    on: (StepGraph, EdgeId),
    steps: Seq<StepId>,
)
    ensures
        backs_named(value_names(kept_names(m, prev), b.held@), on.0, on.1, steps) == backs_named(
            m,
            on.0,
            on.1,
            steps,
        ),
{
    let names = value_names(kept_names(m, prev), b.held@);
    lemma_kept_names(m, prev);
    lemma_value_names(kept_names(m, prev), b.held@);
    assert forall|k: ItemKey|
        #![trigger names.contains_key(k)]
        #![trigger m.contains_key(k)]
        k.group == -3 implies names.contains_key(k) == m.contains_key(k) && (m.contains_key(k)
        ==> names[k] == m[k]) by {
        assert(kept_names(m, prev).contains_key(k) <==> m.contains_key(k));
        if m.contains_key(k) {
            assert(names[k] == kept_names(m, prev)[k]);
        }
    }
    reveal(backs_named);
}

/// **Under a rule with one edge the names of the batch are the graph's word already**: the step
/// before is the one ahead in the chain.
pub proof fn lemma_chain_named(bt: Batch, d: StepGraph, g: StepSchema, steps: Seq<StepId>)
    requires
        bt.wf() && carries_chain(g),
        batched_requests_in_step_graph(d, g, SubmittedAs::Tokens(bt)),
        steps == batch_steps(bt.den(), bt.den().len() as int),
        forall|t: int| 0 <= t < steps.len() ==> (#[trigger] steps[t]).0 < d.steps.len(),
    ensures
        backs_named(frame_names(bt.den(), StepId(0)), d, session_edges(g).back, steps),
{
    let (n, e) = (frame_names(bt.den(), StepId(0)), session_edges(g).back);
    assert forall|k: ItemKey| k.group == -3 implies (#[trigger] n.contains_key(k) <==> 0 <= k.index
        < steps.len() && parent(d, steps[k.index], e) is Some) && (n.contains_key(k) ==> parent(
        d,
        steps[k.index],
        e,
    ) == Some(n[k])) by {
        if n.contains_key(k) {
            lemma_frame_key(bt.den(), StepId(0), k);
        }
        if 0 <= k.index < steps.len() {
            lemma_batch_token_keys(d, g, bt, k.index);
            lemma_token_names(bt.den(), StepId(0), k.index);
            assert(k == ItemKey { group: -3, index: k.index });
        }
    }
    reveal(backs_named);
}

/// **So under such a rule a record's names are those of its batch and the kept outputs, to the
/// letter**, whatever was laid across.
pub proof fn lemma_names_by_chain(
    names: Names,
    bt: Batch,
    prev: Seq<StepId>,
    d: StepGraph,
    g: StepSchema,
    steps: Seq<StepId>,
)
    requires
        bt.wf() && carries_chain(g),
        batched_requests_in_step_graph(d, g, SubmittedAs::Tokens(bt)),
        steps == batch_steps(bt.den(), bt.den().len() as int),
        batch_over(names, bt, frame_names(bt.den(), StepId(0)), prev),
        backs_named(names, d, session_edges(g).back, steps),
    ensures
        names == value_names(kept_names(frame_names(bt.den(), StepId(0)), prev), bt.held@),
{
    let (n, e) = (frame_names(bt.den(), StepId(0)), session_edges(g).back);
    assert(forall|t: int| 0 <= t < steps.len() ==> (#[trigger] steps[t]).0 < d.steps.len()) by {
        reveal(backs_named);
    }
    lemma_chain_named(bt, d, g, steps);
    reveal(batch_over);
    let a = choose|a: Across|
        names == #[trigger] value_names(kept_names(across_names(n, a), prev), bt.held@);
    let m = across_names(n, a);
    lemma_backs_kept(m, bt, prev, (d, e), steps);
    assert forall|k: ItemKey|
        #![trigger m.contains_key(k)]
        #![trigger n.contains_key(k)]
        #![trigger m[k]]
        #![trigger n[k]]
        m.contains_key(k) == n.contains_key(k) && (n.contains_key(k) ==> m[k] == n[k]) by {
        if k.group == -3 {
            lemma_back_key(m, d, e, steps, k);
            lemma_back_key(n, d, e, steps, k);
        }
    }
    assert(m =~= n);
}

/// A record that runs no step names no step before.
pub proof fn lemma_none_backs(bt: Batch, prev: Seq<StepId>, d: StepGraph, e: EdgeId)
    requires
        runs_none(bt),
    ensures
        backs_named(
            with_kept(SubmittedAs::Tokens(bt), frame_names(bt.den(), StepId(0)), prev),
            d,
            e,
            Seq::empty(),
        ),
{
    let n = frame_names(bt.den(), StepId(0));
    lemma_runs_no_step(bt);
    assert forall|k: ItemKey| k.group == -3 implies !#[trigger] n.contains_key(k) by {
        if n.contains_key(k) {
            lemma_frame_key(bt.den(), StepId(0), k);
        }
    }
    assert(backs_named(n, d, e, Seq::empty())) by {
        reveal(backs_named);
    }
    lemma_backs_kept(n, bt, prev, (d, e), Seq::empty());
}

/// **What the graph says of a linked step stays when more steps are linked.** `d0`: an earlier
/// graph of the run. So a record's names say of a later graph what they said when it was sent.
pub proof fn lemma_backs_stay(
    names: Names,
    d0: StepGraph,
    d1: StepGraph,
    e: EdgeId,
    steps: Seq<StepId>,
)
    requires
        backs_named(names, d0, e, steps),
        d0.steps.is_prefix_of(d1.steps),
    ensures
        backs_named(names, d1, e, steps),
{
    reveal(backs_named);
    assert forall|t: int| 0 <= t < steps.len() implies (#[trigger] steps[t]).0 < d1.steps.len()
        && parent(d1, steps[t], e) == parent(d0, steps[t], e) by {
        assert(d0.steps[steps[t].0 as int] == d1.steps[steps[t].0 as int]);
    }
}

/// **Under a rule with one edge the two readings of `has` are one**: the graph's, and the one that
/// each store gives by the batch (`store_driver::has_words_match_batch`).
pub proof fn lemma_has_by_chain(w: Seq<RequestStateRead>, d: StepGraph, g: StepSchema, bt: Batch)
    requires
        bt.wf() && carries_chain(g),
        batched_requests_in_step_graph(d, g, SubmittedAs::Tokens(bt)),
    ensures
        has_words_match_graph(w, (d, session_edges(g).back), bt.den()) == has_words_match_batch(
            w,
            bt.den(),
        ),
{
    let b = bt.den();
    reveal(has_words_match_graph);
    reveal(has_words_match_batch);
    assert forall|s: int| 0 <= s < b.len() && (#[trigger] b[s]).count > 0 implies (parent(
        d,
        b[s].chain[b[s].chain.len() - b[s].count],
        session_edges(g).back,
    ) is Some) == (b[s].before() is Some) by {
        lemma_row_parent(d, g, bt, s, 0);
    }
}

/// The batch of the two controls: one request whose chain is steps 1, 2 and 10, of which the record
/// runs step 10. Its chain has step 2 ahead of 10.
spec fn after_a_prompt() -> Seq<BatchedRequest> {
    seq![
        BatchedRequest {
            chain: seq![StepId(1), StepId(2), StepId(10)],
            first: 10,
            count: 1,
            way: None,
        },
    ]
}

/// Control: **the first round of a request names no step before**, though its chain has older
/// steps. The batch alone would name the prompt's last one.
proof fn control_a_first_round_follows_none(load: StepId)
    ensures
        ({
            let (b, k) = (after_a_prompt(), ItemKey { group: -3, index: 0 });
            let n = frame_names(b, load);
            &&& b[0].before() == Some(StepId(2)) && n.contains_key(k) && n[k] == StepId(2)
            &&& !across_names(n, Some(seq![None])).contains_key(k)
        }),
{
    let b = after_a_prompt();
    reveal(BatchedRequest::wf);
    assert(b[0].wf());
    reveal_with_fuel(first_token_index, 1);
    lemma_back_name(b, load, 0, 0);
}

/// Control: **a later round names the round before it**, here step 7. Both maps have the key, so a
/// proof that asks only whether there is a step before would take the one for the other.
proof fn control_a_round_follows_the_round(load: StepId)
    ensures
        ({
            let (b, k) = (after_a_prompt(), ItemKey { group: -3, index: 0 });
            let (n, m) = (
                frame_names(b, load),
                across_names(frame_names(b, load), Some(seq![Some(StepId(7))])),
            );
            n.contains_key(k) && m.contains_key(k) && m[k] == StepId(7) && n[k] != m[k]
        }),
{
    control_a_first_round_follows_none(load);
}

/// Control: **the batch says nothing of a round**. A request of one step has none before it by the
/// batch, whatever round the graph names. A store whose proof reads the batch depends on this: it
/// finds the step before by its place in the chain.
proof fn control_one_step_goes_on_from_none(round: StepId)
    ensures
        ({
            let r = BatchedRequest { chain: seq![StepId(1)], first: 1, count: 1, way: None };
            let k = ItemKey { group: -3, index: 0 };
            &&& r.wf() && r.before() is None
            &&& across_names(frame_names(seq![r], StepId(0)), Some(seq![Some(round)]))[k] == round
        }),
{
    reveal(BatchedRequest::wf);
}

} // verus!
