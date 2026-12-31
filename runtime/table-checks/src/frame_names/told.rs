//! **A batched request told along another edge**: its steps along the edge on which the rule's
//! steps follow one another, every one from the first to its own, with the numbers of the batched
//! request itself. At each key below 0 the names made from such batched requests are those made
//! from the real ones (`lemma_told_frame`). At a request's positions they are not, and nothing here
//! says so.
use super::*;
#[cfg(verus_keep_ghost)]
use crate::names_carry::agree_below_zero;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{is_chain_to, lemma_chain_parent, lemma_chain_first};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::parent;
use coral_spec::model::graph::{EdgeId, StepGraph};

verus! {

/// Step `s` and the steps before it along edge `e`, first step first. It is read off the step
/// graph.
pub closed spec fn steps_along(d: StepGraph, s: StepId, e: EdgeId) -> Seq<StepId>
    decreases s.0,
{
    match parent(d, s, e) {
        Some(p) => if p.0 < s.0 {
            steps_along(d, p, e).push(s)
        } else {
            seq![s]
        },
        None => seq![s],
    }
}

/// **They are a whole chain of the graph**: none is left out. The one ahead of `s` is its parent.
pub proof fn lemma_steps_along(d: StepGraph, s: StepId, e: EdgeId)
    ensures
        is_chain_to(d, s, e, steps_along(d, s, e)),
        steps_along(d, s, e).len() > 0 && steps_along(d, s, e).last() == s,
        match parent(d, s, e) {
            Some(p) => steps_along(d, s, e).len() > 1 && steps_along(d, s, e)[steps_along(
                d,
                s,
                e,
            ).len() - 2] == p,
            None => steps_along(d, s, e).len() == 1,
        },
    decreases s.0,
{
    match parent(d, s, e) {
        Some(p) => {
            lemma_steps_along(d, p, e);
            lemma_chain_parent(d, s, e, p, steps_along(d, p, e));
        },
        None => {
            lemma_chain_first(d, s, e);
            assert(steps_along(d, s, e) =~= Seq::<StepId>::empty().push(s));
        },
    }
}

/// The batched request `r` told along edge `e`. One that runs nothing has no chain. One of several
/// steps stays as it is: where the edge is one of its own these all go back to one parent and are
/// no chain, so a record with a state is refused there (`RoundOfSeveralSteps`).
pub closed spec fn told(d: StepGraph, e: EdgeId, r: BatchedRequest) -> BatchedRequest {
    if r.count != 1 {
        untold(r)
    } else {
        BatchedRequest { chain: steps_along(d, r.chain.last(), e), ..r }
    }
}

/// A batched request that does not run one step, as the stores are told of it.
pub closed spec fn untold(r: BatchedRequest) -> BatchedRequest {
    if r.count == 0 {
        BatchedRequest { chain: Seq::empty(), ..r }
    } else {
        r
    }
}

/// It runs as many steps, and none has no chain.
pub proof fn lemma_untold(d: StepGraph, e: EdgeId, r: BatchedRequest)
    requires
        r.count != 1,
    ensures
        told(d, e, r) == untold(r),
        untold(r).first == r.first && untold(r).count == r.count && untold(r).way == r.way,
        r.count == 0 ==> untold(r).wf() && untold(r).chain.len() == 0,
{
    reveal(BatchedRequest::wf);
}

/// **What the told batched request says of its own step and of the one before it**, which is the
/// step's parent on that edge.
pub proof fn lemma_told(d: StepGraph, e: EdgeId, r: BatchedRequest)
    requires
        r.wf() && r.count == 1,
    ensures
        ({
            let t = told(d, e, r);
            &&& t.wf() && is_chain_to(d, t.chain.last(), e, t.chain)
            &&& t.first == r.first && t.count == r.count && t.way == r.way && t.chain.last()
                == r.chain.last() && t.chain.last() == StepId(r.first)
            &&& t.before() == parent(d, r.chain.last(), e)
        }),
{
    reveal(BatchedRequest::wf);
    lemma_steps_along(d, r.chain.last(), e);
    assert(r.chain[r.chain.len() - r.count + 0] == StepId(r.first));
}

/// The two batches run the same steps in the same rows, each with as many before a state on the
/// way. Which steps those go on from is not said: a store may be told of another edge than that of
/// the pages.
#[verifier::opaque]
pub open spec fn same_rows(a: Seq<BatchedRequest>, b: Seq<BatchedRequest>) -> bool {
    &&& a.len() == b.len()
    &&& forall|i: int|
        0 <= i < a.len() ==> (#[trigger] a[i]).first == b[i].first && a[i].count == b[i].count
            && a[i].way == b[i].way
}

/// The first `n` batched requests run the same steps.
pub proof fn lemma_same_lists(a: Seq<BatchedRequest>, b: Seq<BatchedRequest>, n: int)
    requires
        same_rows(a, b) && 0 <= n <= a.len(),
    ensures
        batch_steps(a, n) == batch_steps(b, n) && first_token_index(a, n) == first_token_index(
            b,
            n,
        ),
    decreases n,
{
    reveal(same_rows);
    if n > 0 {
        lemma_same_lists(a, b, n - 1);
        assert(a[n - 1].steps() =~= b[n - 1].steps());
    }
}

/// **What the names of a told batch say at each key below 0**: at `(-3, t)` the parent of the
/// record's step `t` on the edge, or nothing, and at every other one what those of the batch say.
pub proof fn lemma_told_frame(
    d: StepGraph,
    e: EdgeId,
    b: Seq<BatchedRequest>,
    load: StepId,
    k: ItemKey,
)
    requires
        forall|i: int| 0 <= i < b.len() ==> (#[trigger] b[i]).wf() && b[i].count <= 1,
        k.group < 0,
    ensures
        ({
            let t = told_batch(Telling { graph: d, across: Some(e) }, b);
            let (x, y, steps) = (
                frame_names(t, load),
                frame_names(b, load),
                batch_steps(b, b.len() as int),
            );
            &&& k.group != -3 ==> x.contains_key(k) == y.contains_key(k) && (x.contains_key(k)
                ==> x[k] == y[k])
            &&& k.group == -3 ==> (x.contains_key(k) <==> 0 <= k.index < steps.len() && parent(
                d,
                steps[k.index],
                e,
            ) is Some) && (x.contains_key(k) ==> Some(x[k]) == parent(d, steps[k.index], e))
        }),
{
    let tl = Telling { graph: d, across: Some(e) };
    let (t, n) = (told_batch(tl, b), b.len() as int);
    lemma_told_batch(tl, b);
    assert(same_rows(t, b)) by {
        reveal(same_rows);
    }
    lemma_same_lists(t, b, n);
    if k.group == -3 {
        lemma_backs_len(t, n);
        lemma_batch_len(t, n);
        if 0 <= k.index < batch_steps(t, n).len() {
            let (s, i) = lemma_batch_token_at(t, n, k.index);
            assert(b[s].wf() && b[s].count == 1 && i == 0);
            lemma_told(d, e, b[s]);
            assert(t[s] == told(d, e, b[s]));
            lemma_batch_backs(t, n, s, i);
            lemma_batch_steps(t, n, s, i);
            assert(t[s].previous_steps()[0] == t[s].before());
        }
    }
}

/// **Names that agree below 0 do so with the kept outputs and the kept values laid over them.**
pub proof fn lemma_laid_over_agree(
    x: Names,
    y: Names,
    prev: Seq<StepId>,
    held: Map<(nat, nat), StepId>,
)
    requires
        agree_below_zero(x, y),
    ensures
        agree_below_zero(
            value_names(kept_names(x, prev), held),
            value_names(kept_names(y, prev), held),
        ),
{
    let (p, q) = (kept_names(x, prev), kept_names(y, prev));
    assert(agree_below_zero(p, q)) by {
        reveal(agree_below_zero);
        assert forall|k: ItemKey|
            #![trigger p.contains_key(k)]
            #![trigger q.contains_key(k)]
            k.group < 0 implies p.contains_key(k) == q.contains_key(k) && (p.contains_key(k)
            ==> p[k] == q[k]) by {
            assert(x.contains_key(k) == y.contains_key(k));
            assert(kept_step(x, prev, k) == kept_step(y, prev, k));
        }
    }
    let (v, w) = (value_names(p, held), value_names(q, held));
    assert(agree_below_zero(v, w)) by {
        reveal(agree_below_zero);
        assert forall|k: ItemKey|
            #![trigger v.contains_key(k)]
            #![trigger w.contains_key(k)]
            k.group < 0 implies v.contains_key(k) == w.contains_key(k) && (v.contains_key(k)
            ==> v[k] == w[k]) by {
            assert(p.contains_key(k) == q.contains_key(k));
            assert(held_step(p, held, k) == held_step(q, held, k));
        }
    }
}

// ---------------------------------------------------------------- As the graph grows
/// The step graph `b` is `a` with more steps behind it.
#[verifier::opaque]
pub open spec fn grows(a: StepGraph, b: StepGraph) -> bool {
    a.steps.len() <= b.steps.len() && forall|i: int|
        0 <= i < a.steps.len() ==> #[trigger] b.steps[i] == a.steps[i]
}

/// The steps up to an old one stay.
pub proof fn lemma_steps_along_stay(a: StepGraph, b: StepGraph, s: StepId, e: EdgeId)
    requires
        grows(a, b) && s.0 < a.steps.len(),
    ensures
        steps_along(b, s, e) == steps_along(a, s, e),
    decreases s.0,
{
    reveal(grows);
    assert(b.steps[s.0 as int] == a.steps[s.0 as int]);
    assert(parent(b, s, e) == parent(a, s, e));
    if let Some(p) = parent(a, s, e) {
        lemma_steps_along_stay(a, b, p, e);
    }
}

/// How batches are told to a store: along edge `across` of the graph, or as they are.
pub ghost struct Telling {
    /// The steps of the run.
    pub graph: StepGraph,
    /// The edge on which a step goes on from the one before it, where it is not that of the pages.
    pub across: Option<EdgeId>,
}

/// **The batch as a store is told of it.**
pub closed spec fn told_batch(t: Telling, b: Seq<BatchedRequest>) -> Seq<BatchedRequest> {
    match t.across {
        Some(e) => Seq::new(b.len(), |i: int| told(t.graph, e, b[i])),
        None => b,
    }
}

/// What `told_batch` is, entry by entry.
pub proof fn lemma_told_batch(t: Telling, b: Seq<BatchedRequest>)
    ensures
        told_batch(t, b).len() == b.len(),
        t.across is None ==> told_batch(t, b) == b,
        t.across matches Some(e) ==> forall|i: int|
            0 <= i < b.len() ==> #[trigger] told_batch(t, b)[i] == told(t.graph, e, b[i]),
        forall|i: int|
            0 <= i < b.len() ==> (#[trigger] told_batch(t, b)[i]).first == b[i].first && told_batch(
                t,
                b,
            )[i].count == b[i].count && told_batch(t, b)[i].way == b[i].way,
{
}

/// **What a store was told of an older record stays true**: later steps change nothing of it.
pub proof fn lemma_told_batch_stays(t: Telling, u: Telling, b: Seq<BatchedRequest>)
    requires
        t.across == u.across && grows(t.graph, u.graph),
        forall|i: int|
            0 <= i < b.len() && (#[trigger] b[i]).count == 1 ==> b[i].chain.last().0
                < t.graph.steps.len(),
    ensures
        told_batch(u, b) == told_batch(t, b),
{
    if let Some(e) = t.across {
        assert forall|i: int| 0 <= i < b.len() implies told(u.graph, e, #[trigger] b[i]) == told(
            t.graph,
            e,
            b[i],
        ) by {
            if b[i].count == 1 {
                lemma_steps_along_stay(t.graph, u.graph, b[i].chain.last(), e);
            }
        }
        assert(told_batch(u, b) =~= told_batch(t, b));
    }
}

/// The batched request `r` of one new step, told before the graph has that step: it goes on from
/// `before`.
// verus-lint: allow(no-new-open-spec): the row's chain made of two parts, which the session joins
pub open spec fn told_ahead(
    d: StepGraph,
    e: EdgeId,
    before: Option<StepId>,
    r: BatchedRequest,
) -> BatchedRequest {
    BatchedRequest {
        chain: match before {
            Some(p) => steps_along(d, p, e),
            None => Seq::empty(),
        }.push(r.chain.last()),
        ..r
    }
}

/// Its step before is `before`, and its own one is the request's.
pub proof fn lemma_told_ahead(d: StepGraph, e: EdgeId, before: Option<StepId>, r: BatchedRequest)
    requires
        r.wf() && r.count == 1,
    ensures
        ({
            let t = told_ahead(d, e, before, r);
            &&& t.wf() && t.before() == before && t.chain.last() == r.chain.last()
            &&& t.first == r.first && t.count == r.count && t.way == r.way
        }),
{
    reveal(BatchedRequest::wf);
    assert(r.chain[r.chain.len() - r.count + 0] == StepId(r.first));
    if let Some(p) = before {
        lemma_steps_along(d, p, e);
    }
}

/// **Once the step is linked, that is what `told` says**, if the graph has it behind `before`.
pub proof fn lemma_told_linked(
    d: StepGraph,
    u: StepGraph,
    e: EdgeId,
    before: Option<StepId>,
    r: BatchedRequest,
)
    requires
        grows(d, u) && r.count == 1,
        before matches Some(p) ==> p.0 < d.steps.len(),
        parent(u, r.chain.last(), e) == before,
    ensures
        told(u, e, r) == told_ahead(d, e, before, r),
{
    let s = r.chain.last();
    match before {
        Some(p) => {
            lemma_steps_along_stay(d, u, p, e);
        },
        None => {
            assert(steps_along(u, s, e) =~= Seq::<StepId>::empty().push(s));
        },
    }
}

} // verus!
