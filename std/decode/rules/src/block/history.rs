//! What a delivery history of this rule satisfies, and that the chunks it sent come from one chain
//! of rounds per request. Everything is stated per request, over the request's deliveries that
//! brought a round, in order (`of`). An output the engine's gate dropped brings none, and ends its
//! request.
#[cfg(verus_keep_ghost)]
use crate::block::graph::*;
#[cfg(verus_keep_ghost)]
use crate::block::rule::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::step_rule::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::*;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::links::names_edge;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::request_map::{request_map_ok, request_ok};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::request_map::reach::{
    kept::{
        committed_closed, goes_on_among, goes_on_kept, kept_by, lemma_all_is_first, lemma_kept_by,
        all_kept_steps, first_kept_steps,
    },
    lemma_last_input_in_chain,
};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::Run;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{ChunkV, ReqId, ReqSpec, Served, follows, keeps_parents, last_input};
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::TensorDataV;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::{
    ClientOutput, chain_ok, comes_before, gave, output_has_token, output_tokens_in_order,
    tokens_placed,
};

verus! {

/// The outputs that may be sent: whole blocks.
// verus-lint: allow(no-new-open-spec): a short piece of what a history says, read as stated
pub open spec fn blocks(p: BlockParams) -> ISet<TensorDataV> {
    ISet::new(|t: TensorDataV| block_tensor(p, t))
}

/// What the rule with words `p` fixes for the engine.
// verus-lint: allow(no-new-open-spec): a short piece of what a history says, read as stated
pub open spec fn block_shape(p: BlockParams) -> RuleShape {
    RuleShape { links: round_links(p.prompt_node, p.emit), valid: blocks(p) }
}

/// Request `q`'s deliveries that brought a round, in order.
// verus-lint: allow(no-new-open-spec): a short piece of what a history says, read as stated
pub open spec fn of(h: Deliveries<()>, q: ReqId) -> Deliveries<()>
    decreases h.len(),
{
    if h.len() == 0 {
        Seq::empty()
    } else if h.last().req == q && h.last().commit.outs.len() > 0 {
        of(h.drop_last(), q).push(h.last())
    } else {
        of(h.drop_last(), q)
    }
}

/// **What `cut` gives the client** for the block `out` of the round after `before` rounds. A round
/// is sent whole, and settled exactly if it is the last; a settled block has no mask. The last
/// round ends the request: as finished with its block sent, and as failed when a mask is left in
/// it, which is not sent. An earlier round is sent only if the deployment sends them.
#[verifier::opaque]
pub open spec fn block_cut_ok(p: BlockParams, out: TensorDataV, before: nat, x: GhostCut) -> bool {
    let last = before + 1 >= rounds(p);
    &&& x.ending == if !last {
        Ending::GoesOn
    } else if no_mask(p, out) {
        Ending::Done
    } else {
        Ending::Failed
    }
    &&& match x.chunk {
        Some(c) => chunk_ok(p, c, last) && c.data == out,
        None => if last {
            !no_mask(p, out)
        } else {
            !p.early
        },
    }
}

/// What a delivery sent is the cut of its one block; `before` rounds were delivered earlier.
// verus-lint: allow(no-new-open-spec): a short piece of what a history says, read as stated
pub open spec fn cut_of_round(p: BlockParams, c: GhostCommit, before: nat, x: GhostCut) -> bool {
    if c.outs.len() == 1 {
        block_cut_ok(p, c.outs[0], before, x)
    } else {
        x.chunk is None && x.ending is Failed
    }
}

/// Control: a settled block that still has a mask is not what `cut` may send, whatever the round.
proof fn control_settled_block_with_a_mask(
    p: BlockParams,
    out: TensorDataV,
    before: nat,
    x: GhostCut,
    j: int,
)
    requires
        x.chunk is Some && x.chunk->0.settled,
        0 <= j < x.chunk->0.data.count(),
        x.chunk->0.data.words()[j] == p.unmask.mask,
    ensures
        !block_cut_ok(p, out, before, x),
{
    reveal(block_cut_ok);
    reveal(chunk_ok);
    reveal(no_mask);
}

/// Control: a last block with a mask never ends the request as finished.
proof fn control_masked_block_is_not_done(
    p: BlockParams,
    out: TensorDataV,
    before: nat,
    x: GhostCut,
    j: int,
)
    requires
        0 <= j < out.count(),
        out.words()[j] == p.unmask.mask,
        x.ending is Done,
    ensures
        !block_cut_ok(p, out, before, x),
{
    reveal(block_cut_ok);
    reveal(no_mask);
}

/// A delivery follows the one before it, whose round is step `prev`: its one candidate has that
/// round as its parent on the round edge, and the same prompt.
#[verifier::opaque]
pub open spec fn goes_on(r: Run, s: Delivered<()>, prev: StepId) -> bool {
    &&& s.judged matches Some(x) && x.advance.kept.len() > 0 && x.c.len() == 1 && x.c.up[0] is None
        && x.c.steps == s.commit.steps
    &&& follows(r.step_graph, s.commit.steps[0], prev, round_edge())
    &&& parent(r.step_graph, s.commit.steps[0], prompt_edge()) == parent(
        r.step_graph,
        prev,
        prompt_edge(),
    )
}

/// Delivery `i` of a request holds one round, that ran and was read. The first is the request's
/// first output step; a later one follows the round delivered before it.
#[verifier::opaque]
pub open spec fn round_delivered(
    w: Served,
    p: BlockParams,
    q: ReqSpec,
    ds: Deliveries<()>,
    i: int,
) -> bool {
    let s = ds[i];
    &&& s.commit.steps.len() == 1 && s.commit.outs.len() == 1 && !s.stopped()
    &&& commit_ran(w.sem, w.r, p.emit, s) && block_tensor(p, s.commit.outs[0])
    &&& s.branches() == seq![(s.commit.steps[0], s.commit.outs[0])]
    &&& cut_of_round(p, s.commit, i as nat, s.cut)
    &&& if i == 0 {
        s.commit.steps[0] == StepId(q.first_out)
    } else {
        i < rounds(p) && is_round(w.r, s.commit.steps[0]) && goes_on(
            w.r,
            s,
            ds[i - 1].commit.steps[0],
        )
    }
}

/// Every delivery of one request is one of its rounds, in order.
#[verifier::opaque]
pub open spec fn request_history_ok(
    w: Served,
    p: BlockParams,
    q: ReqSpec,
    ds: Deliveries<()>,
) -> bool {
    forall|i: int| 0 <= i < ds.len() ==> #[trigger] round_delivered(w, p, q, ds, i)
}

/// The delivery is of an admitted request of the table. One that brought no round had its output
/// dropped by the gate, which ended the request: it sent nothing, and its cut ends nothing.
// verus-lint: allow(no-new-open-spec): a short piece of what a history says, read as stated
pub open spec fn entry_ok(w: Served, p: BlockParams, s: Delivered<()>) -> bool {
    &&& w.m.contains_key(s.req) && admitted(p, w.m[s.req].input)
    &&& s.commit.outs.len() == s.commit.steps.len()
    &&& s.commit.outs.len() == 0 ==> s.stopped() && s.cut.chunk is None && !s.cut.ending.ends()
}

/// **The history**: every delivery is of an admitted request of the table, and each request's
/// deliveries are its rounds in order.
#[verifier::opaque]
pub open spec fn history_ok(w: Served, p: BlockParams, h: Deliveries<()>) -> bool {
    &&& forall|i: int| 0 <= i < h.len() ==> entry_ok(w, p, #[trigger] h[i])
    &&& forall|q: ReqId| #[trigger]
        w.m.contains_key(q) ==> request_history_ok(w, p, w.m[q], of(h, q))
}

// ---------------------------------------------------------------- One request's deliveries
/// Every delivery of `of(h, q)` is one of `h`'s, of request `q`.
pub proof fn lemma_of_in(h: Deliveries<()>, q: ReqId, i: int) -> (j: int)
    requires
        0 <= i < of(h, q).len(),
    ensures
        0 <= j < h.len(),
        h[j] == of(h, q)[i],
        h[j].req == q,
        h[j].commit.outs.len() > 0,
    decreases h.len(),
{
    let l = h.drop_last();
    if h.last().req == q && h.last().commit.outs.len() > 0 && i == of(h, q).len() - 1 {
        h.len() - 1
    } else {
        lemma_of_in(l, q, i)
    }
}

/// Every delivery of request `q` that brought a round is in `of(h, q)`, and the one after it there
/// comes later in `h`.
proof fn lemma_in_of(h: Deliveries<()>, q: ReqId, j: int) -> (i: int)
    requires
        0 <= j < h.len(),
        h[j].req == q,
        h[j].commit.outs.len() > 0,
    ensures
        0 <= i < of(h, q).len(),
        of(h, q)[i] == h[j],
        i + 1 < of(h, q).len() ==> exists|k: int|
            j < k < h.len() && #[trigger] h[k] == of(h, q)[i + 1] && h[k].req == q,
    decreases h.len(),
{
    let l = h.drop_last();
    if j == h.len() - 1 {
        of(h, q).len() - 1
    } else {
        assert(l[j] == h[j]);
        let i = lemma_in_of(l, q, j);
        if i + 1 < of(l, q).len() {
            let k = choose|k: int|
                j < k < l.len() && #[trigger] l[k] == of(l, q)[i + 1] && l[k].req == q;
            assert(h[k] == l[k]);
        } else if i + 1 < of(h, q).len() {
            assert(h[h.len() - 1] == of(h, q)[i + 1]);
        }
        i
    }
}

/// With one output per delivery, the rounds delivered are the deliveries.
proof fn lemma_count(h: Deliveries<()>, q: ReqId)
    requires
        forall|i: int| 0 <= i < of(h, q).len() ==> (#[trigger] of(h, q)[i]).commit.outs.len() == 1,
    ensures
        delivered_steps(h, q) == of(h, q).len(),
    decreases h.len(),
{
    reveal(delivered_steps::<()>);
    if h.len() > 0 {
        let l = h.drop_last();
        if h.last().req == q && h.last().commit.outs.len() > 0 {
            assert(of(h, q)[of(h, q).len() - 1] == h.last());
        }
        assert forall|i: int| 0 <= i < of(l, q).len() implies (#[trigger] of(
            l,
            q,
        )[i]).commit.outs.len() == 1 by {
            assert(of(h, q)[i] == of(l, q)[i]);
        }
        lemma_count(l, q);
    }
}

// ---------------------------------------------------------------- What a kept round goes on from
/// Round `n` of request `q` reads the request's prompt, and follows no round or one that was kept.
proof fn lemma_round_goes_on(p: BlockParams, w: Served, h: Deliveries<()>, q: ReqId, n: int)
    requires
        history_ok(w, p, h),
        request_map_ok(w, block_shape(p).links),
        w.m.contains_key(q),
        0 <= n < of(h, q).len(),
    ensures
        ({
            let (d, s) = (w.r.step_graph, of(h, q)[n].commit.steps[0]);
            &&& is_round(w.r, s)
            &&& parent(d, s, prompt_edge()) == last_input(w.r, block_shape(p).links, w.m[q])
            &&& parent(d, s, round_edge()) matches Some(b) ==> kept_by(h, q, b)
        }),
    decreases n,
{
    let ds = of(h, q);
    reveal(history_ok);
    reveal(request_history_ok);
    reveal(round_delivered);
    assert(request_history_ok(w, p, w.m[q], ds));
    assert(round_delivered(w, p, w.m[q], ds, n));
    if n == 0 {
        reveal(request_map_ok);
        reveal(request_ok);
        reveal(round_links);
        assert(request_ok(w, block_shape(p).links, w.m[q]));
    } else {
        lemma_round_goes_on(p, w, h, q, n - 1);
        assert(round_delivered(w, p, w.m[q], ds, n - 1));
        reveal(goes_on);
        let j = lemma_of_in(h, q, n - 1);
        lemma_kept_by(h, j, 0);
    }
}

/// **A kept round reads no round that was refused**: each goes on from the round delivered before
/// it, and reads the request's own prompt.
pub proof fn lemma_rounds_closed(p: BlockParams, w: Served, h: Deliveries<()>)
    requires
        history_ok(w, p, h),
        request_map_ok(w, block_shape(p).links),
    ensures
        committed_closed(w, block_shape(p).links, h),
{
    let l = block_shape(p).links;
    reveal(committed_closed);
    assert forall|i: int, j: int|
        #![trigger h[i].commit.steps[j]]
        0 <= i < h.len() && 0 <= j < h[i].commit.steps.len() implies goes_on_kept(
        w,
        l,
        h,
        h[i].req,
        h[i].commit.steps[j],
    ) by {
        let q = h[i].req;
        assert(entry_ok(w, p, h[i])) by {
            reveal(history_ok);
        }
        let n = lemma_in_of(h, q, i);
        assert(round_delivered(w, p, w.m[q], of(h, q), n)) by {
            reveal(history_ok);
            reveal(request_history_ok);
        }
        assert(h[i].commit.steps.len() == 1) by {
            reveal(round_delivered);
        }
        lemma_round_goes_on(p, w, h, q, n);
        lemma_last_input_in_chain(w, l, q);
        reveal(goes_on_among);
        reveal(round_links);
        assert forall|e: EdgeId| #[trigger] names_edge(l, e) && e != l.load_edge implies e
            == round_edge() || e == prompt_edge() by {}
    }
}

// ---------------------------------------------------------------- Appending
/// The delivery of one candidate that this rule kept.
// verus-lint: allow(no-new-open-spec): a short piece of what a history says, read as stated
pub open spec fn one_kept(s: Delivered<()>) -> bool {
    s.judged matches Some(x) && x.c.len() == 1 && x.advance.next.len() == 1
}

/// The one candidate of a delivery is what is delivered, unless the gate dropped it.
proof fn lemma_one_candidate(p: BlockParams, w: Served, h: Deliveries<()>, s: Delivered<()>)
    requires
        delivered(block_shape(p), w, h, s),
        one_kept(s),
    ensures
        s.judged->0.c.up[0] is None,
        s.judged->0.advance.kept.len() > 0,
        s.commit.outs.len() == 0 ==> s.stopped(),
        s.commit.outs.len() > 0 ==> {
            &&& s.commit.steps == s.judged->0.c.steps && s.commit.outs == s.judged->0.c.outs
            &&& s.commit.steps.len() == 1 && s.commit.outs.len() == 1 && !s.stopped()
            &&& s.branches() == seq![(s.commit.steps[0], s.commit.outs[0])]
        },
{
    reveal(delivered::<()>);
    reveal(selection_ok);
    reveal(gated);
    reveal(GhostCandidates::wf);
    reveal(round_links);
    let x = s.judged->0;
    let (c, advance, g) = (x.c, x.advance, x.through);
    assert(advance.kept.contains(advance.next[0].candidate));
    assert(c.outs.len() == 1);
    if advance.kept.len() > 1 {
        assert(advance.kept[0] < advance.kept[1]);
        assert(advance.kept[1] < c.len());
    }
    assert(advance.kept[0] < c.len());
    assert(advance.kept =~= seq![0u32]);
    assert(g.len() == s.commit.outs.len());
    if g.len() > 0 {
        assert(g.contains(g[0]));
        if g.len() > 1 {
            assert(g.contains(g[1]));
        }
        assert(g =~= seq![0u32]);
        assert(g == advance.kept);
        assert(s.commit.steps =~= c.steps);
        assert(s.commit.outs =~= c.outs);
        assert(s.branches() =~= seq![(s.commit.steps[0], s.commit.outs[0])]);
    }
}

/// The round a request goes on from is the last one delivered to it: no delivery came after the one
/// it links to.
proof fn lemma_branch_is_last(
    p: BlockParams,
    w: Served,
    h: Deliveries<()>,
    s: Delivered<()>,
    i0: int,
) -> (x: int)
    requires
        history_ok(w, p, h),
        w.m.contains_key(s.req),
        !ended(h, s.req),
        s.judged is Some,
        s.judged->0.c.req == s.req,
        from_branch(w.r.step_graph, block_shape(p).links, h, s.judged->0.c, 0, i0),
    ensures
        x == of(h, s.req).len() - 1,
        0 <= x,
        of(h, s.req)[x] == h[i0],
        round_delivered(w, p, w.m[s.req], of(h, s.req), x),
{
    reveal(ended::<()>);
    reveal(from_branch::<()>);
    reveal(Delivered::<()>::goes_on_from);
    reveal(round_links);
    reveal(history_ok);
    reveal(request_history_ok);
    let q = s.req;
    let ds = of(h, q);
    let c = s.judged->0.c;
    assert(entry_ok(w, p, h[i0]));
    let x = lemma_in_of(h, q, i0);
    assert(round_delivered(w, p, w.m[q], ds, x));
    if x + 1 < ds.len() {
        let k = choose|k: int| i0 < k < h.len() && #[trigger] h[k] == ds[x + 1] && h[k].req == q;
        assert(round_delivered(w, p, w.m[q], ds, x + 1));
        reveal(round_delivered);
        reveal(goes_on);
        let last = ds[x].commit.steps[0];
        assert(follows(w.r.step_graph, h[k].judged->0.c.steps[0], last, round_edge()));
        assert(h[k].goes_on_from(w.r.step_graph, last, round_edge()));
        assert(h[i0].branches()[0].0 == last);
        assert(false);
    }
    x
}

/// A linked round follows the last round delivered to its request, and that round did not end it.
proof fn lemma_follows_last(p: BlockParams, w: Served, h: Deliveries<()>, s: Delivered<()>)
    requires
        history_ok(w, p, h),
        delivered(block_shape(p), w, h, s),
        one_kept(s),
        s.commit.outs.len() > 0,
    ensures
        0 < of(h, s.req).len() < rounds(p),
        goes_on(w.r, s, of(h, s.req).last().commit.steps[0]),
        is_round(w.r, s.commit.steps[0]),
{
    reveal(entry_owned::<()>);
    reveal(delivered::<()>);
    reveal(linked::<()>);
    reveal(linked_at::<()>);
    reveal(fed_ok);
    reveal(from_branch::<()>);
    reveal(keeps_parents);
    reveal(ended::<()>);
    reveal(round_links);
    lemma_one_candidate(p, w, h, s);
    let l = block_shape(p).links;
    let c = s.judged->0.c;
    let ds = of(h, s.req);
    assert(linked_at(w.r.step_graph, l, h, c, 0));
    assert(fed_at(w.sem, w.r, l, c, 0));
    let i0 = choose|i0: int| from_branch(w.r.step_graph, l, h, c, 0, i0);
    let x = lemma_branch_is_last(p, w, h, s, i0);
    assert(!h[i0].cut.ending.ends()) by {
        assert(!ended(h, s.req));
    }
    reveal(round_delivered);
    reveal(block_cut_ok);
    reveal(goes_on);
    let last = ds[x].commit.steps[0];
    assert(h[i0].branches()[0].0 == last);
    assert(follows(w.r.step_graph, c.steps[0], last, round_edge()));
    assert(keeps_parents(w.r.step_graph, c.steps[0], last, l.kept));
    assert(l.kept[0] == prompt_edge());
}

/// A request's first delivery comes before any other.
proof fn lemma_first_is_first(p: BlockParams, w: Served, h: Deliveries<()>, s: Delivered<()>)
    requires
        delivered(block_shape(p), w, h, s),
        s.judged is None,
    ensures
        of(h, s.req).len() == 0,
{
    reveal(delivered::<()>);
    reveal(round_links);
    if of(h, s.req).len() > 0 {
        let j = lemma_of_in(h, s.req, 0);
        assert(h[j].req != s.req);
    }
}

/// The new delivery is its request's next round.
proof fn lemma_new_round(p: BlockParams, w: Served, h: Deliveries<()>, s: Delivered<()>)
    requires
        history_ok(w, p, h),
        delivered(block_shape(p), w, h, s),
        s.judged is Some ==> one_kept(s),
        s.commit.outs.len() > 0,
        cut_of_round(p, s.commit, delivered_steps(h, s.req), s.cut),
    ensures
        round_delivered(w, p, w.m[s.req], of(h, s.req).push(s), of(h, s.req).len() as int),
{
    reveal(entry_owned::<()>);
    reveal(delivered::<()>);
    reveal(round_links);
    let q = w.m[s.req];
    let ds = of(h, s.req);
    assert(delivered_steps(h, s.req) == ds.len()) by {
        reveal(history_ok);
        reveal(request_history_ok);
        assert forall|i: int| 0 <= i < ds.len() implies (#[trigger] ds[i]).commit.outs.len()
            == 1 by {
            assert(round_delivered(w, p, q, ds, i));
            reveal(round_delivered);
        }
        lemma_count(h, s.req);
    }
    let ds2 = ds.push(s);
    assert(ds2[ds.len() as int] == s);
    if s.judged is Some {
        lemma_one_candidate(p, w, h, s);
        lemma_follows_last(p, w, h, s);
        assert(ds2[ds.len() - 1] == ds.last());
        reveal(goes_on);
    } else {
        lemma_first_is_first(p, w, h, s);
        assert(s.commit.steps[0] == StepId(q.first_out));
        assert(s.branches() =~= seq![(s.commit.steps[0], s.commit.outs[0])]);
    }
    assert(commit_ran(w.sem, w.r, p.emit, s));
    assert(blocks(p).contains(s.commit.outs[0]));
    reveal(round_delivered);
}

/// One more delivery keeps the history.
pub proof fn lemma_history_push(p: BlockParams, w: Served, h: Deliveries<()>, s: Delivered<()>)
    requires
        history_ok(w, p, h),
        delivered(block_shape(p), w, h, s),
        admitted(p, w.m[s.req].input),
        s.judged is Some ==> one_kept(s),
        s.commit.steps.len() > 0 ==> cut_of_round(p, s.commit, delivered_steps(h, s.req), s.cut),
    ensures
        history_ok(w, p, h.push(s)),
{
    reveal(entry_owned::<()>);
    reveal(delivered::<()>);
    let h2 = h.push(s);
    assert(h2.drop_last() =~= h);
    if s.judged is Some {
        lemma_one_candidate(p, w, h, s);
    }
    if s.commit.outs.len() > 0 {
        lemma_new_round(p, w, h, s);
    }
    assert(entry_ok(w, p, s));
    reveal(history_ok);
    assert forall|i: int| 0 <= i < h2.len() implies entry_ok(w, p, #[trigger] h2[i]) by {
        if i < h.len() {
            assert(h2[i] == h[i]);
        }
    }
    assert forall|q: ReqId| #[trigger] w.m.contains_key(q) implies request_history_ok(
        w,
        p,
        w.m[q],
        of(h2, q),
    ) by {
        assert(request_history_ok(w, p, w.m[q], of(h, q)));
        if q == s.req && s.commit.outs.len() > 0 {
            lemma_request_push(p, w, w.m[q], of(h, q), s);
        }
    }
}

/// A request's history with its next round appended.
proof fn lemma_request_push(
    p: BlockParams,
    w: Served,
    q: ReqSpec,
    ds: Deliveries<()>,
    s: Delivered<()>,
)
    requires
        request_history_ok(w, p, q, ds),
        round_delivered(w, p, q, ds.push(s), ds.len() as int),
    ensures
        request_history_ok(w, p, q, ds.push(s)),
{
    reveal(request_history_ok);
    assert forall|i: int| 0 <= i < ds.len() + 1 implies #[trigger] round_delivered(
        w,
        p,
        q,
        ds.push(s),
        i,
    ) by {
        if i < ds.len() {
            assert(round_delivered(w, p, q, ds, i));
            reveal(round_delivered);
            assert(ds.push(s)[i] == ds[i]);
            if i > 0 {
                assert(ds.push(s)[i - 1] == ds[i - 1]);
            }
        }
    }
}

// ---------------------------------------------------------------- Another run
/// Step `s` is in both step graphs, with the same stage and parents.
// verus-lint: allow(no-new-open-spec): a short piece of what a history says, read as stated
pub open spec fn same_step(r: Run, r2: Run, s: StepId) -> bool {
    s.0 < r.step_graph.steps.len() && s.0 < r2.step_graph.steps.len()
        && r2.step_graph.steps[s.0 as int] == r.step_graph.steps[s.0 as int]
}

/// What the history needs of another run: each delivery's request is still in the table, asking the
/// same from the same first round, and its steps ran there too, with the same parents.
#[verifier::opaque]
pub open spec fn still_ran(p: BlockParams, w: Served, w2: Served, s: Delivered<()>) -> bool {
    &&& w2.m.contains_key(s.req) && w2.m[s.req].input == w.m[s.req].input && w2.m[s.req].first_out
        == w.m[s.req].first_out
    &&& commit_ran(w2.sem, w2.r, p.emit, s)
    &&& forall|k: int|
        0 <= k < s.commit.steps.len() && (#[trigger] s.commit.steps[k]).0
            < w.r.step_graph.steps.len() ==> same_step(w.r, w2.r, s.commit.steps[k])
}

/// The history holds of another run that ran the same deliveries.
pub proof fn lemma_history_moves(p: BlockParams, w: Served, w2: Served, h: Deliveries<()>)
    requires
        history_ok(w, p, h),
        forall|i: int| 0 <= i < h.len() ==> still_ran(p, w, w2, #[trigger] h[i]),
    ensures
        history_ok(w2, p, h),
{
    reveal(still_ran);
    reveal(history_ok);
    assert forall|i: int| 0 <= i < h.len() implies entry_ok(w2, p, #[trigger] h[i]) by {
        assert(still_ran(p, w, w2, h[i]));
        assert(entry_ok(w, p, h[i]));
    }
    assert forall|q: ReqId| #[trigger] w2.m.contains_key(q) implies request_history_ok(
        w2,
        p,
        w2.m[q],
        of(h, q),
    ) by {
        reveal(request_history_ok);
        let ds = of(h, q);
        assert forall|i: int| 0 <= i < ds.len() implies #[trigger] round_delivered(
            w2,
            p,
            w2.m[q],
            ds,
            i,
        ) by {
            let j = lemma_of_in(h, q, i);
            assert(still_ran(p, w, w2, h[j]));
            assert(entry_ok(w, p, h[j]));
            assert(round_delivered(w, p, w.m[q], ds, i));
            if i > 0 {
                let j0 = lemma_of_in(h, q, i - 1);
                assert(still_ran(p, w, w2, h[j0]));
                assert(round_delivered(w, p, w.m[q], ds, i - 1));
            }
            lemma_round_moves(p, w, w2, q, ds, i);
        }
    }
}

/// `lemma_history_moves` for one delivery.
proof fn lemma_round_moves(
    p: BlockParams,
    w: Served,
    w2: Served,
    q: ReqId,
    ds: Deliveries<()>,
    i: int,
)
    requires
        0 <= i < ds.len(),
        round_delivered(w, p, w.m[q], ds, i),
        i > 0 ==> round_delivered(w, p, w.m[q], ds, i - 1) && still_ran(p, w, w2, ds[i - 1]),
        still_ran(p, w, w2, ds[i]),
        ds[i].req == q,
    ensures
        round_delivered(w2, p, w2.m[q], ds, i),
{
    reveal(still_ran);
    reveal(round_delivered);
    reveal(goes_on);
    if i > 0 {
        let (x, prev) = (ds[i].commit.steps[0], ds[i - 1].commit.steps[0]);
        assert(prev.0 < x.0 < w.r.step_graph.steps.len());
        assert(same_step(w.r, w2.r, x) && same_step(w.r, w2.r, prev));
    }
}

/// Every delivery of a history is of a request of the table; one that brought a round ran.
pub proof fn lemma_history_ran(p: BlockParams, w: Served, h: Deliveries<()>, i: int)
    requires
        history_ok(w, p, h),
        0 <= i < h.len(),
    ensures
        w.m.contains_key(h[i].req),
        h[i].commit.outs.len() == h[i].commit.steps.len(),
        h[i].commit.outs.len() > 0 ==> h[i].commit.steps.len() == 1 && commit_ran(
            w.sem,
            w.r,
            p.emit,
            h[i],
        ),
{
    reveal(history_ok);
    assert(entry_ok(w, p, h[i]));
    if h[i].commit.outs.len() > 0 {
        let q = h[i].req;
        let x = lemma_in_of(h, q, i);
        reveal(request_history_ok);
        assert(round_delivered(w, p, w.m[q], of(h, q), x));
        reveal(round_delivered);
    }
}

// ---------------------------------------------------------------- From the history to the log
/// The chunks of a request's deliveries, in order.
spec fn cuts(ds: Deliveries<()>) -> Seq<ChunkV>
    decreases ds.len(),
{
    if ds.len() == 0 {
        Seq::empty()
    } else {
        match ds.last().cut.chunk {
            Some(c) => cuts(ds.drop_last()).push(c),
            None => cuts(ds.drop_last()),
        }
    }
}

/// The positions of the deliveries that sent a chunk.
spec fn cut_at(ds: Deliveries<()>) -> Seq<nat>
    decreases ds.len(),
{
    if ds.len() == 0 {
        Seq::empty()
    } else {
        match ds.last().cut.chunk {
            Some(c) => cut_at(ds.drop_last()).push((ds.len() - 1) as nat),
            None => cut_at(ds.drop_last()),
        }
    }
}

proof fn lemma_cut_at(ds: Deliveries<()>)
    ensures
        cut_at(ds).len() == cuts(ds).len(),
        forall|j: int|
            #![trigger cuts(ds)[j]]
            #![trigger cut_at(ds)[j]]
            0 <= j < cuts(ds).len() ==> cut_at(ds)[j] < ds.len() && ds[cut_at(
                ds,
            )[j] as int].cut.chunk == Some(cuts(ds)[j]),
        forall|j: int, k: int|
            0 <= j < k < cuts(ds).len() ==> #[trigger] cut_at(ds)[j] < #[trigger] cut_at(ds)[k],
    decreases ds.len(),
{
    if ds.len() > 0 {
        lemma_cut_at(ds.drop_last());
    }
}

/// A request's chunks in the output log are the cuts of its deliveries: one that brought no round
/// sent nothing.
proof fn lemma_chunks_of_sent(h: Deliveries<()>, q: ReqId)
    requires
        forall|i: int|
            0 <= i < h.len() && (#[trigger] h[i]).commit.outs.len() == 0 ==> h[i].cut.chunk is None,
    ensures
        log_of(sent(h), q) == cuts(of(h, q)),
    decreases h.len(),
{
    if h.len() > 0 {
        let l = h.drop_last();
        assert forall|i: int|
            0 <= i < l.len() && (#[trigger] l[i]).commit.outs.len()
                == 0 implies l[i].cut.chunk is None by {
            assert(l[i] == h[i]);
        }
        lemma_chunks_of_sent(l, q);
        assert(h[h.len() - 1] == h.last());
        if h.last().req == q && h.last().commit.outs.len() > 0 {
            assert(of(h, q).drop_last() =~= of(l, q));
        }
        match h.last().cut.chunk {
            Some(c) => {
                assert(sent(h) =~= sent(l).push((h.last().req, c)));
                assert(sent(h).drop_last() =~= sent(l));
            },
            None => {
                assert(sent(h) =~= sent(l));
            },
        }
    }
}

/// Emission `k` of the run is the block round `s` left.
spec fn reads_block(r: Run, p: BlockParams, k: nat, s: StepId) -> bool {
    k < r.emitted.len() && r.emitted[k as int].value == ValueId { step: s, node: p.emit }
}

/// A delivered round's block was read at the emitted node.
proof fn lemma_delivered_read(
    w: Served,
    p: BlockParams,
    q: ReqSpec,
    ds: Deliveries<()>,
    i: int,
) -> (k: nat)
    requires
        0 <= i < ds.len(),
        round_delivered(w, p, q, ds, i),
    ensures
        reads_block(w.r, p, k, ds[i].commit.steps[0]),
        ds[i].commit.outs[0].meaning(w.sem.codecs) == Some(w.r.emitted[k as int].out),
{
    reveal(commit_ran::<()>);
    reveal(emitted_at);
    reveal(round_delivered);
    let s = ds[i];
    let r = w.r;
    assert(emitted_at(w.sem, r, s.record, s.commit.steps[0], p.emit, s.commit.outs[0])) by {
        assert(coral_spec::execution::run::in_invocation(r, s.record as int, s.commit.steps[0]));
    }
    let k = choose|k: int|
        0 <= k < r.emitted.len() && (#[trigger] r.emitted[k]).invocation == s.record
            && r.emitted[k].value == (ValueId { step: s.commit.steps[0], node: p.emit })
            && s.commit.outs[0].meaning(w.sem.codecs) == Some(r.emitted[k].out);
    k as nat
}

/// The chunk that delivery `i` sent is the block of its round.
proof fn lemma_cut_chunk(
    w: Served,
    p: BlockParams,
    q: ReqSpec,
    ds: Deliveries<()>,
    i: int,
    c: ChunkV,
)
    requires
        rounds(p) >= 1,
        0 <= i < ds.len(),
        round_delivered(w, p, q, ds, i),
        ds[i].cut.chunk == Some(c),
    ensures
        i < rounds(p),
        chunk_ok(p, c, i + 1 == rounds(p)),
        c.data == ds[i].commit.outs[0],
{
    reveal(round_delivered);
    reveal(block_cut_ok);
}

/// The deliveries of a finished request: every round is one, and the last one sent a settled block.
#[verifier::opaque]
spec fn all_rounds(p: BlockParams, ds: Deliveries<()>) -> bool {
    &&& ds.len() == rounds(p)
    &&& ds.last().cut.chunk is Some && ds.last().cut.chunk->0.settled
}

proof fn lemma_done_rounds(w: Served, p: BlockParams, h: Deliveries<()>, q: ReqId)
    requires
        rounds(p) >= 1,
        history_ok(w, p, h),
        w.m.contains_key(q),
        done_in(h, q),
    ensures
        all_rounds(p, of(h, q)),
{
    reveal(done_in::<()>);
    reveal(history_ok);
    reveal(request_history_ok);
    reveal(round_delivered);
    let ds = of(h, q);
    let i = choose|i: int| 0 <= i < h.len() && (#[trigger] h[i]).req == q && h[i].cut.ending.done();
    assert(entry_ok(w, p, h[i]));
    let x = lemma_in_of(h, q, i);
    assert(round_delivered(w, p, w.m[q], ds, x));
    assert(round_delivered(w, p, w.m[q], ds, ds.len() - 1));
    reveal(block_cut_ok);
    reveal(chunk_ok);
    assert(x == ds.len() - 1);
    reveal(all_rounds);
}

/// **A request that was sent the settled block of its last round is called done**: that round's
/// delivery ended it.
proof fn lemma_settled_done(w: Served, p: BlockParams, h: Deliveries<()>, q: ReqId, i: int)
    requires
        history_ok(w, p, h),
        w.m.contains_key(q),
        0 <= i < of(h, q).len(),
        of(h, q)[i].cut.chunk matches Some(c) && c.settled,
    ensures
        done_in(h, q),
{
    let ds = of(h, q);
    assert(round_delivered(w, p, w.m[q], ds, i)) by {
        reveal(history_ok);
        reveal(request_history_ok);
    }
    reveal(round_delivered);
    reveal(block_cut_ok);
    reveal(chunk_ok);
    let j = lemma_of_in(h, q, i);
    assert(h[j].cut.ending.done());
    reveal(done_in::<()>);
}

/// Whole blocks, each of a different round and in round order: their words are the outputs' words,
/// in order.
proof fn lemma_blocks_are_outputs(
    p: BlockParams,
    x: ClientOutput,
    outs: Seq<TensorDataV>,
    at: Seq<int>,
)
    requires
        blocks_at(p, x.chunks, outs, at),
    ensures
        output_tokens_in_order(x, outs),
{
    reveal(blocks_at);
    reveal(output_tokens_in_order);
    let from = |a: (int, int)| (at[a.0], a.1);
    assert(tokens_placed(x, outs, from)) by {
        reveal(tokens_placed);
        assert forall|a: (int, int)| #[trigger] output_has_token(x, a) implies 0 <= from(a).0
            < outs.len() && 0 <= from(a).1 < outs[from(a).0].words().len()
            && x.chunks[a.0].data.words()[a.1] == outs[from(a).0].words()[from(a).1] by {
            assert(x.chunks[a.0].data == outs[at[a.0]]);
        }
        assert forall|a: (int, int), b: (int, int)| #[trigger]
            output_has_token(x, a) && #[trigger] output_has_token(x, b) && comes_before(
                a,
                b,
            ) implies comes_before(from(a), from(b)) by {
            if a.0 < b.0 {
                assert(at[a.0] < at[b.0]);
            }
        }
    }
}

/// The deliveries of request `q` are one chain of its own rounds, and each left its block.
proof fn lemma_rounds_chain(w: Served, p: BlockParams, h: Deliveries<()>, q: ReqId)
    requires
        history_ok(w, p, h) && steps_owned(w.m, h),
        w.m.contains_key(q),
    ensures
        ({
            let ds = of(h, q);
            chain_ok(
                w,
                block_shape(p).links,
                blocks(p),
                q,
                Seq::new(ds.len(), |i: int| ds[i].commit.steps[0]),
                Seq::new(ds.len(), |i: int| ds[i].commit.outs[0]),
            )
        }),
{
    let (ds, l) = (of(h, q), block_shape(p).links);
    let (c, outs) = (
        Seq::new(ds.len(), |i: int| ds[i].commit.steps[0]),
        Seq::new(ds.len(), |i: int| ds[i].commit.outs[0]),
    );
    assert(l.output == p.emit && l.across == round_edge() && l.stage == round_stage() && l.kept
        == seq![prompt_edge()] && !l.fed) by {
        reveal(round_links);
    }
    reveal(chain_ok);
    assert forall|i: int| 0 <= i < ds.len() implies #[trigger] round_delivered(
        w,
        p,
        w.m[q],
        ds,
        i,
    ) by {
        reveal(history_ok);
        reveal(request_history_ok);
    }
    assert forall|i: int| 0 <= i < c.len() implies w.m[q].own.contains(#[trigger] c[i]) && blocks(
        p,
    ).contains(outs[i]) && gave(w, l, c[i], outs[i]) by {
        assert(round_delivered(w, p, w.m[q], ds, i));
        assert(block_tensor(p, outs[i]) && ds[i].commit.steps.len() == 1) by {
            reveal(round_delivered);
        }
        let k = lemma_delivered_read(w, p, w.m[q], ds, i);
        assert(gave(w, l, c[i], outs[i])) by {
            reveal(gave);
            assert(w.r.emitted[k as int].value == ValueId { step: c[i], node: l.output });
        }
        let j = lemma_of_in(h, q, i);
        assert(w.m[q].own.contains(ds[i].commit.steps[0])) by {
            reveal(steps_owned::<()>);
            reveal(entry_owned::<()>);
            assert(entry_owned(w.m, h[j]));
        }
    }
    assert forall|i: int| 0 < i < c.len() implies coral_spec::serving::session::goes_on(
        w,
        l,
        #[trigger] c[i],
        c[i - 1],
        outs[i - 1],
    ) by {
        assert(round_delivered(w, p, w.m[q], ds, i));
        reveal(round_delivered);
        reveal(goes_on);
        reveal(keeps_parents);
    }
    if ds.len() > 0 {
        assert(round_delivered(w, p, w.m[q], ds, 0));
        reveal(round_delivered);
    }
}

/// **The block rule's part of the release claim**: what the history delivered to the client of `q`
/// is whole blocks of one chain of its own rounds, in order.
pub proof fn lemma_history_output_ok(w: Served, p: BlockParams, h: Deliveries<()>, q: ReqId) -> (r:
    (Seq<StepId>, Seq<TensorDataV>))
    requires
        rounds(p) >= 1,
        history_ok(w, p, h) && steps_owned(w.m, h),
        client_output_of(h, q).chunks.len() > 0 || client_output_of(h, q).done,
    ensures
        w.m.contains_key(q),
        chain_ok(w, block_shape(p).links, blocks(p), q, r.0, r.1),
        output_tokens_in_order(client_output_of(h, q), r.1),
        block_outputs_cut_ok(p, client_output_of(h, q), r.1),
        first_kept_steps(h, q, r.0),
{
    let e = lemma_output_has_entry(h, q);
    lemma_history_ran(p, w, h, e);
    let (ds, x) = (of(h, q), client_output_of(h, q));
    let (c, outs) = (
        Seq::new(ds.len(), |i: int| ds[i].commit.steps[0]),
        Seq::new(ds.len(), |i: int| ds[i].commit.outs[0]),
    );
    lemma_rounds_chain(w, p, h, q);
    assert(x.chunks == cuts(ds)) by {
        reveal(history_ok);
        assert forall|i: int|
            0 <= i < h.len() && (#[trigger] h[i]).commit.outs.len()
                == 0 implies h[i].cut.chunk is None by {
            assert(entry_ok(w, p, h[i]));
        }
        lemma_chunks_of_sent(h, q);
    }
    assert forall|i: int| 0 <= i < ds.len() implies #[trigger] round_delivered(
        w,
        p,
        w.m[q],
        ds,
        i,
    ) by {
        reveal(history_ok);
        reveal(request_history_ok);
    }
    let at = Seq::new(cuts(ds).len(), |j: int| cut_at(ds)[j] as int);
    lemma_cut_at(ds);
    assert(blocks_at(p, x.chunks, outs, at)) by {
        reveal(blocks_at);
        assert forall|j: int| 0 <= j < x.chunks.len() implies 0 <= #[trigger] at[j] < outs.len()
            && x.chunks[j].data == outs[at[j]] && chunk_ok(
            p,
            x.chunks[j],
            at[j] + 1 == rounds(p),
        ) by {
            assert(round_delivered(w, p, w.m[q], ds, at[j]));
            lemma_cut_chunk(w, p, w.m[q], ds, at[j], cuts(ds)[j]);
        }
        assert forall|j: int, k: int| 0 <= j < k < at.len() implies #[trigger] at[j]
            < #[trigger] at[k] by {
            assert(cut_at(ds)[j] < cut_at(ds)[k]);
        }
    }
    lemma_blocks_are_outputs(p, x, outs, at);
    if x.done {
        lemma_done_rounds(w, p, h, q);
        reveal(all_rounds);
        // The last delivery sent the last chunk.
        assert(cuts(ds).last() == ds.last().cut.chunk->0);
    }
    if settled_last(x.chunks) {
        let j = x.chunks.len() - 1;
        assert(ds[cut_at(ds)[j] as int].cut.chunk == Some(cuts(ds)[j]));
        lemma_settled_done(w, p, h, q, cut_at(ds)[j] as int);
    }
    assert(outs.len() <= rounds(p)) by {
        if ds.len() > 0 {
            assert(round_delivered(w, p, w.m[q], ds, ds.len() - 1));
            reveal(round_delivered);
        }
    }
    reveal(block_outputs_cut_ok);
    lemma_rounds_first(w, p, h, q, c);
    (c, outs)
}

/// The rounds that were delivered are all the steps that the request keeps: each entry that kept
/// any kept one.
proof fn lemma_rounds_first(w: Served, p: BlockParams, h: Deliveries<()>, q: ReqId, c: Seq<StepId>)
    requires
        history_ok(w, p, h),
        w.m.contains_key(q),
        c == Seq::new(of(h, q).len(), |i: int| of(h, q)[i].commit.steps[0]),
    ensures
        first_kept_steps(h, q, c),
{
    let ds = of(h, q);
    assert forall|i: int| 0 <= i < ds.len() implies (#[trigger] ds[i]).commit.steps.len() == 1 by {
        reveal(history_ok);
        reveal(request_history_ok);
        assert(round_delivered(w, p, w.m[q], ds, i));
        reveal(round_delivered);
    }
    assert forall|s: StepId| #[trigger] c.contains(s) implies kept_by(h, q, s) by {
        let i = choose|i: int| 0 <= i < c.len() && c[i] == s;
        let j = lemma_of_in(h, q, i);
        lemma_kept_by(h, j, 0);
    }
    assert(all_kept_steps(h, q, c)) by {
        reveal(all_kept_steps);
        assert forall|t: StepId| #[trigger] kept_by(h, q, t) implies c.contains(t) by {
            reveal(kept_by);
            let (j, k) = choose|j: int, k: int|
                0 <= j < h.len() && 0 <= k < h[j].commit.steps.len() && h[j].req == q
                    && #[trigger] h[j].commit.steps[k] == t;
            assert(entry_ok(w, p, h[j])) by {
                reveal(history_ok);
            }
            let i = lemma_in_of(h, q, j);
            assert(ds[i].commit.steps.len() == 1);
            assert(c[i] == t);
        }
    }
    lemma_all_is_first(h, q, c);
}

} // verus!
