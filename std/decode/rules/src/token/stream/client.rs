//! **What a token request's client got, from the history** (`lemma_stream_output_ok`): the tokens
//! of one chain of the request's own steps, cut as it asked. The proof is by induction over the
//! history. Each entry of the request goes on from the last step of the entry before, and the cut
//! sends the first tokens of the entry. While the request has not ended, the cut sent all of them,
//! so the chain has every step committed so far.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
use super::*;
#[cfg(verus_keep_ghost)]
use crate::token::cut;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::request_map::reach::kept::{
    lemma_chain_in_order, lemma_first_empty, lemma_first_grows, lemma_first_same, all_kept_steps,
    first_kept_steps,
};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::{ClientOutput, chain_ok, gave, output_tokens_in_order};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{ChunkV, ReqInput};

verus! {

/// Entry `i` is the last one of request `q`.
spec fn last_of<S>(h: Deliveries<S>, q: ReqId, i: int) -> bool {
    &&& 0 <= i < h.len() && h[i].req == q
    &&& forall|k: int| i < k < h.len() ==> (#[trigger] h[k]).req != q
}

/// `c` is one chain of request `q`'s steps, with their outputs `outs`. It is empty if the request
/// has no entry, and while the request has not ended it ends at the last step of its last entry.
#[verifier::opaque]
spec fn on_chain<S>(
    x: RuleShape,
    w: Served,
    h: Deliveries<S>,
    q: ReqId,
    c: Seq<StepId>,
    outs: Seq<TensorDataV>,
) -> bool {
    &&& chain_ok(w, x.links, x.valid, q, c, outs) && c.len() == outs.len()
    &&& (forall|i: int| 0 <= i < h.len() ==> (#[trigger] h[i]).req != q) ==> outs.len() == 0
    &&& forall|i: int| #[trigger]
        last_of(h, q, i) && !ended(h, q) ==> outs.len() > 0 && c.last() == last_step(h[i])
            && outs.last() == last_out(h[i])
}

/// `c` and `outs` are the steps and outputs of the tokens that request `q` got by the history `h`.
/// While the request has not ended, they are all that it kept, and its next entry goes on from the
/// last of them.
#[verifier::opaque]
spec fn output_from_steps<S>(
    x: RuleShape,
    w: Served,
    h: Deliveries<S>,
    q: ReqId,
    c: Seq<StepId>,
    outs: Seq<TensorDataV>,
) -> bool {
    let input = w.m[q].input;
    &&& on_chain(x, w, h, q, c, outs) && cut::cut_ok(input, client_output_of(h, q), outs)
        && cut::done_when_whole(input, client_output_of(h, q))
    &&& first_kept_steps(h, q, c) && (!ended(h, q) ==> all_kept_steps(h, q, c))
    &&& (forall|i: int| 0 <= i < h.len() ==> (#[trigger] h[i]).req != q) ==> delivered_steps(h, q)
        == 0
    &&& forall|i: int| #[trigger]
        last_of(h, q, i) && !ended(h, q) ==> {
            &&& outs.len() == delivered_steps(h, q) && outs.len() < cut::most(input)
            &&& forall|k: int|
                0 <= k < outs.len() ==> !cut::stops(input, (#[trigger] outs[k]).words()[0])
        }
}

/// An entry that is valid in a history is also valid in the history without its last entry.
proof fn lemma_entry_before<S>(x: RuleShape, w: Served, h: Deliveries<S>, s: Delivered<S>, i: int)
    requires
        0 <= i < h.len(),
        entry_ok(x, w, h.push(s), i),
    ensures
        entry_ok(x, w, h, i),
{
    let h2 = h.push(s);
    assert(h2.take(i) =~= h.take(i));
    assert forall|k: int| 0 <= k <= i implies h2[k] == h[k] by {}
    if h[i].commit.steps.len() > 0 && exists|i0: int| #[trigger]
        just_before(h2, i0, i) && goes_on(x.links, w, h2, i0, i) {
        let i0 = choose|i0: int| #[trigger]
            just_before(h2, i0, i) && goes_on(x.links, w, h2, i0, i);
        assert(just_before(h, i0, i) && goes_on(x.links, w, h, i0, i));
    }
}

/// An empty history delivered nothing to any request.
proof fn lemma_empty_history_output<S>(x: RuleShape, w: Served, q: ReqId)
    requires
        params_ok(w.m[q].input),
    ensures
        output_from_steps(x, w, Seq::<Delivered<S>>::empty(), q, Seq::empty(), Seq::empty()),
{
    reveal(output_from_steps::<()>);
    reveal(on_chain::<()>);
    reveal(done_in::<()>);
    reveal(delivered_steps::<()>);
    reveal(chain_ok);
    reveal(cut::cut_ok);
    reveal(cut::done_when_whole);
    lemma_asks_for_some(w.m[q].input);
    lemma_first_empty::<S>(q);
}

/// The first `n` steps of the last entry are the request's own, and each ran and gave its output.
proof fn lemma_run_gave<S>(x: RuleShape, w: Served, h: Deliveries<S>, n: nat)
    requires
        h.len() > 0 && stream_ok(x, w, h) && steps_owned(w.m, h),
        1 <= n <= h.last().commit.steps.len(),
    ensures
        ({
            let (c, o) = (
                h.last().commit.steps.take(n as int),
                h.last().commit.outs.take(n as int),
            );
            &&& c.len() == n && o.len() == n
            &&& forall|i: int|
                0 <= i < c.len() ==> w.m[h.last().req].own.contains(#[trigger] c[i])
                    && x.valid.contains(o[i]) && gave(w, x.links, c[i], o[i])
        }),
{
    let (s, e) = (h.last(), h.len() - 1);
    let (c, o) = (s.commit.steps.take(n as int), s.commit.outs.take(n as int));
    assert(entry_ok(x, w, h, e) && link_ok(x, w, h, e));
    assert forall|i: int| 0 <= i < c.len() implies w.m[s.req].own.contains(#[trigger] c[i])
        && x.valid.contains(o[i]) && gave(w, x.links, c[i], o[i]) by {
        lemma_step_gave(x, w, h, e, i);
    }
}

/// Each of these steps but the first goes on from the one before it.
proof fn lemma_run_goes_on<S>(x: RuleShape, w: Served, h: Deliveries<S>, n: nat)
    requires
        h.len() > 0 && stream_ok(x, w, h),
        1 <= n <= h.last().commit.steps.len(),
    ensures
        ({
            let (c, o) = (
                h.last().commit.steps.take(n as int),
                h.last().commit.outs.take(n as int),
            );
            forall|i: int|
                0 < i < c.len() ==> coral_spec::serving::session::goes_on(
                    w,
                    x.links,
                    #[trigger] c[i],
                    c[i - 1],
                    o[i - 1],
                )
        }),
{
    let s = h.last();
    let (c, o) = (s.commit.steps.take(n as int), s.commit.outs.take(n as int));
    assert(within_chain(x.links, w, s) && s.commit.steps.len() == s.commit.outs.len()) by {
        assert(entry_ok(x, w, h, h.len() - 1));
    }
    assert forall|i: int| 0 < i < c.len() implies coral_spec::serving::session::goes_on(
        w,
        x.links,
        #[trigger] c[i],
        c[i - 1],
        o[i - 1],
    ) by {
        lemma_goes_on(x, w, s.commit.steps[i], s.commit.steps[i - 1], s.commit.outs[i - 1]);
    }
}

/// The first `n` steps of the last entry extend the request's chain before it: they are steps of
/// its own that ran, each computed on the token before it.
proof fn lemma_chain_grows<S>(
    x: RuleShape,
    w: Served,
    h: Deliveries<S>,
    q: ReqId,
    c: Seq<StepId>,
    outs: Seq<TensorDataV>,
    n: nat,
)
    requires
        h.len() > 0 && h.last().req == q,
        stream_ok(x, w, h) && steps_owned(w.m, h),
        on_chain(x, w, h.drop_last(), q, c, outs),
        1 <= n <= h.last().commit.steps.len(),
    ensures
        chain_ok(
            w,
            x.links,
            x.valid,
            q,
            c + h.last().commit.steps.take(n as int),
            outs + h.last().commit.outs.take(n as int),
        ),
{
    let (c1, o1) = (h.last().commit.steps.take(n as int), h.last().commit.outs.take(n as int));
    lemma_run_gave(x, w, h, n);
    lemma_run_goes_on(x, w, h, n);
    assert(chain_ok(w, x.links, x.valid, q, c, outs)) by {
        reveal(on_chain::<()>);
    }
    lemma_starts_or_goes_on(x, w, h, q, c, outs);
    if c.len() > 0 {
        lemma_goes_on(x, w, c1[0], c.last(), outs.last());
    }
    lemma_chains_join(x, w, q, (c, outs), (c1, o1));
}

/// The last entry starts the chain, or it goes on from the request's entry before it, whose last
/// step is the chain's last.
proof fn lemma_starts_or_goes_on<S>(
    x: RuleShape,
    w: Served,
    h: Deliveries<S>,
    q: ReqId,
    c: Seq<StepId>,
    outs: Seq<TensorDataV>,
)
    requires
        h.len() > 0 && h.last().req == q && h.last().commit.steps.len() > 0,
        stream_ok(x, w, h),
        on_chain(x, w, h.drop_last(), q, c, outs),
    ensures
        c.len() == 0 && h.last().commit.steps[0] == StepId(w.m[q].first_out) || c.len() > 0
            && goes_on_from_last(x, w, h.last(), c.last(), outs.last()),
{
    let (p, e) = (h.drop_last(), h.len() - 1);
    reveal(on_chain::<()>);
    assert(h.take(e) =~= p);
    assert(entry_ok(x, w, h, e) && link_ok(x, w, h, e));
    if exists|i0: int| #[trigger] just_before(h, i0, e) && goes_on(x.links, w, h, i0, e) {
        let i0 = choose|i0: int| #[trigger] just_before(h, i0, e) && goes_on(x.links, w, h, i0, e);
        assert(p[i0] == h[i0]);
        assert(last_of(p, q, i0)) by {
            assert forall|k: int| i0 < k < p.len() implies (#[trigger] p[k]).req != q by {
                assert(p[k] == h[k]);
            }
        }
    } else {
        assert forall|i: int| 0 <= i < p.len() implies (#[trigger] p[i]).req != q by {
            assert(p[i] == h[i]);
        }
    }
}

/// The first `n` steps of the last entry are appended to the request's chain. They are all of its
/// steps unless the request has ended.
proof fn lemma_on_chain_grows<S>(
    x: RuleShape,
    w: Served,
    h: Deliveries<S>,
    q: ReqId,
    c: Seq<StepId>,
    outs: Seq<TensorDataV>,
    n: nat,
)
    requires
        h.len() > 0 && h.last().req == q && h.last().commit.steps.len() > 0,
        stream_ok(x, w, h) && steps_owned(w.m, h),
        on_chain(x, w, h.drop_last(), q, c, outs),
        n <= h.last().commit.steps.len() && (n < h.last().commit.steps.len() ==> ended(h, q)),
    ensures
        on_chain(
            x,
            w,
            h,
            q,
            c + h.last().commit.steps.take(n as int),
            outs + h.last().commit.outs.take(n as int),
        ),
{
    let (s, e) = (h.last(), h.len() - 1);
    let (c1, o1) = (s.commit.steps.take(n as int), s.commit.outs.take(n as int));
    assert(h[e] == s && s.commit.steps.len() == s.commit.outs.len()) by {
        assert(entry_ok(x, w, h, e) && link_ok(x, w, h, e));
    }
    if n > 0 {
        lemma_chain_grows(x, w, h, q, c, outs, n);
    } else {
        assert(c + c1 =~= c && outs + o1 =~= outs);
    }
    reveal(on_chain::<()>);
    assert forall|i: int| #[trigger] last_of(h, q, i) && !ended(h, q) implies (outs + o1).len() > 0
        && (c + c1).last() == last_step(h[i]) && (outs + o1).last() == last_out(h[i]) by {
        if i < e {
            assert(h[e].req != q);
        }
    }
}

/// An entry of another request leaves the chain as it is.
proof fn lemma_on_chain_same<S>(
    x: RuleShape,
    w: Served,
    h: Deliveries<S>,
    q: ReqId,
    c: Seq<StepId>,
    outs: Seq<TensorDataV>,
)
    requires
        h.len() > 0 && h.last().req != q,
        on_chain(x, w, h.drop_last(), q, c, outs),
    ensures
        on_chain(x, w, h, q, c, outs),
{
    let (p, s) = (h.drop_last(), h.last());
    assert(p.push(s) =~= h);
    lemma_last_same(p, s, q);
    lemma_entry_push(p, s, q);
    reveal(on_chain::<()>);
}

/// A step that goes on from another in the terms of the token stream also does so in those of the
/// release claim (`serving::session::goes_on`).
proof fn lemma_goes_on(x: RuleShape, w: Served, s: StepId, p: StepId, t: TensorDataV)
    requires
        keeps_parents(w.r.step_graph, s, p, x.links.kept),
        on_stage(w, x.links, s),
        follows(w.r.step_graph, s, p, x.links.across) || follows(
            w.r.step_graph,
            s,
            p,
            x.links.within,
        ),
        x.links.fed ==> fed_with(w, x.links, s, p, t),
    ensures
        coral_spec::serving::session::goes_on(w, x.links, s, p, t),
{
}

/// A chain, followed by steps that go on from its last one, is one chain.
proof fn lemma_chains_join(
    x: RuleShape,
    w: Served,
    q: ReqId,
    a: (Seq<StepId>, Seq<TensorDataV>),
    b: (Seq<StepId>, Seq<TensorDataV>),
)
    requires
        chain_ok(w, x.links, x.valid, q, a.0, a.1),
        b.0.len() == b.1.len() && b.0.len() > 0,
        a.0.len() == 0 ==> b.0[0] == StepId(w.m[q].first_out),
        a.0.len() > 0 ==> coral_spec::serving::session::goes_on(
            w,
            x.links,
            b.0[0],
            a.0.last(),
            a.1.last(),
        ),
        forall|i: int|
            0 <= i < b.0.len() ==> w.m[q].own.contains(#[trigger] b.0[i]) && x.valid.contains(
                b.1[i],
            ) && gave(w, x.links, b.0[i], b.1[i]),
        forall|i: int|
            0 < i < b.0.len() ==> coral_spec::serving::session::goes_on(
                w,
                x.links,
                #[trigger] b.0[i],
                b.0[i - 1],
                b.1[i - 1],
            ),
    ensures
        chain_ok(w, x.links, x.valid, q, a.0 + b.0, a.1 + b.1),
{
    reveal(chain_ok);
    let (c, o, n) = (a.0 + b.0, a.1 + b.1, a.0.len());
    assert forall|i: int| 0 <= i < c.len() implies w.m[q].own.contains(#[trigger] c[i])
        && x.valid.contains(o[i]) && gave(w, x.links, c[i], o[i]) by {
        if i < n {
            assert(c[i] == a.0[i] && o[i] == a.1[i]);
        } else {
            assert(c[i] == b.0[i - n] && o[i] == b.1[i - n]);
        }
    }
    assert forall|i: int| 0 < i < c.len() implies coral_spec::serving::session::goes_on(
        w,
        x.links,
        #[trigger] c[i],
        c[i - 1],
        o[i - 1],
    ) by {
        if i < n {
            assert(c[i] == a.0[i] && c[i - 1] == a.0[i - 1] && o[i - 1] == a.1[i - 1]);
        } else if i > n {
            assert(c[i] == b.0[i - n] && c[i - 1] == b.0[i - n - 1] && o[i - 1] == b.1[i - n - 1]);
        } else {
            assert(c[i] == b.0[0] && c[i - 1] == a.0.last() && o[i - 1] == a.1.last());
        }
    }
}

/// The first step of `s` is of the stage of the steps that go on, follows step `p`, and computed on
/// its output `t` if the rule feeds tokens.
spec fn goes_on_from_last<S>(
    x: RuleShape,
    w: Served,
    s: Delivered<S>,
    p: StepId,
    t: TensorDataV,
) -> bool {
    &&& on_stage(w, x.links, s.commit.steps[0])
    &&& follows(w.r.step_graph, s.commit.steps[0], p, x.links.across) && keeps_parents(
        w.r.step_graph,
        s.commit.steps[0],
        p,
        x.links.kept,
    )
    &&& x.links.fed ==> fed_with(w, x.links, s.commit.steps[0], p, t)
}

/// Step `k` of entry `e` is one of the request's own, and the run emitted its output.
proof fn lemma_step_gave<S>(x: RuleShape, w: Served, h: Deliveries<S>, e: int, k: int)
    requires
        0 <= e < h.len(),
        link_ok(x, w, h, e) && steps_owned(w.m, h),
        0 <= k < h[e].commit.steps.len(),
    ensures
        w.m[h[e].req].own.contains(h[e].commit.steps[k]),
        x.valid.contains(h[e].commit.outs[k]),
        gave(w, x.links, h[e].commit.steps[k], h[e].commit.outs[k]),
{
    reveal(steps_owned::<()>);
    reveal(entry_owned::<()>);
    reveal(commit_ran::<()>);
    reveal(emitted_at);
    reveal(gave);
    let s = h[e];
    assert(entry_owned(w.m, h[e]));
    assert(emitted_at(w.sem, w.r, s.record, s.commit.steps[k], x.links.output, s.commit.outs[k]))
        by {
        assert(in_invocation(w.r, s.record as int, s.commit.steps[k]));
    }
}

/// While the request has not ended, what it got is all that was delivered: one output a step, none
/// of them a stop token, and cut as it asked.
proof fn lemma_unended_output_whole<S>(
    x: RuleShape,
    w: Served,
    p: Deliveries<S>,
    q: ReqId,
    c: Seq<StepId>,
    outs: Seq<TensorDataV>,
)
    requires
        output_from_steps(x, w, p, q, c, outs),
        !ended(p, q),
    ensures
        cut::cut_ok(w.m[q].input, client_output_of(p, q), outs) && cut::done_when_whole(
            w.m[q].input,
            client_output_of(p, q),
        ),
        outs.len() == delivered_steps(p, q),
        forall|k: int|
            0 <= k < outs.len() ==> !cut::stops(w.m[q].input, (#[trigger] outs[k]).words()[0]),
{
    reveal(output_from_steps::<()>);
    if exists|i: int| last_of(p, q, i) {
        let i = choose|i: int| last_of(p, q, i);
        assert(last_of(p, q, i));
    } else {
        lemma_no_last(p, q);
        reveal(on_chain::<()>);
    }
}

/// If the last entry has steps, it came while its request had not ended, has one output a step, and
/// sent the cut of its tokens after all that was delivered before.
proof fn lemma_last_cut<S>(x: RuleShape, w: Served, h: Deliveries<S>)
    requires
        h.len() > 0 && h.last().commit.steps.len() > 0,
        stream_ok(x, w, h),
    ensures
        !ended(h.drop_last(), h.last().req),
        h.last().commit.steps.len() == h.last().commit.outs.len(),
        token_cut_ok(
            h.last().commit,
            w.m[h.last().req].input,
            delivered_steps(h.drop_last(), h.last().req),
            h.last().cut,
        ),
{
    let e = h.len() - 1;
    assert(h.take(e) =~= h.drop_last());
    assert(entry_ok(x, w, h, e) && link_ok(x, w, h, e) && cut_links(w, h, e));
}

/// The tokens sent before, followed by the first `n` of the last entry, are cut as the request
/// asked.
proof fn lemma_cut_grows<S>(
    x: RuleShape,
    w: Served,
    h: Deliveries<S>,
    q: ReqId,
    c: Seq<StepId>,
    outs: Seq<TensorDataV>,
) -> (n: nat)
    requires
        h.len() > 0 && h.last().req == q && h.last().commit.steps.len() > 0,
        stream_ok(x, w, h),
        params_ok(w.m[q].input),
        output_from_steps(x, w, h.drop_last(), q, c, outs),
    ensures
        n <= h.last().commit.outs.len(),
        cut::cut_ok(
            w.m[q].input,
            client_output_of(h, q),
            outs + h.last().commit.outs.take(n as int),
        ),
        cut::done_when_whole(w.m[q].input, client_output_of(h, q)),
        n == 0 ==> ended(h, q),
        forall|k: int|
            0 <= k < outs.len() ==> !cut::stops(w.m[q].input, (#[trigger] outs[k]).words()[0]),
        !ended(h, q) ==> {
            &&& n == h.last().commit.outs.len() && outs.len() + n < cut::most(w.m[q].input)
                && outs.len() == delivered_steps(h.drop_last(), q)
            &&& forall|k: int|
                0 <= k < n ==> !cut::stops(
                    w.m[q].input,
                    (#[trigger] h.last().commit.outs[k]).words()[0],
                )
        },
{
    let (p, s, input) = (h.drop_last(), h.last(), w.m[q].input);
    assert(p.push(s) =~= h);
    lemma_last_cut(x, w, h);
    lemma_unended_output_whole(x, w, p, q, c, outs);
    let before = delivered_steps(p, q);
    let n = lemma_cut_output(s.commit, input, before, s.cut);
    lemma_entry_push(p, s, q);
    lemma_done_push(p, s, q);
    lemma_log_push(p, s, q);
    lemma_not_done(p, q);
    let (t0, t) = (client_output_of(p, q), client_output_of(h, q));
    let o2 = outs + s.commit.outs.take(n as int);
    if let Some(ch) = s.cut.chunk {
        assert(t.chunks == t0.chunks.push(ch));
        lemma_one_chunk_more(input, t0, t, outs, s.commit.outs.take(n as int), ch);
        assert(cut::done_when_whole(input, t)) by {
            reveal(cut::done_when_whole);
            reveal(cut::cut_ok);
            assert(t.chunks.last() == ch && t.chunks[t.chunks.len() - 1] == ch);
            assert(cut::tokens_before(t.chunks, t.chunks.len()) == before + n);
            assert(ch.data.words().last() == s.commit.outs[n - 1].words()[0]);
            assert(t.done == s.cut.ending.done());
        }
    } else {
        assert(o2 =~= outs);
        assert(t == t0);
    }
    n
}

/// A request without a last entry has no entry.
proof fn lemma_no_last<S>(h: Deliveries<S>, q: ReqId)
    requires
        !exists|i: int| last_of(h, q, i),
    ensures
        forall|i: int| 0 <= i < h.len() ==> (#[trigger] h[i]).req != q,
    decreases h.len(),
{
    if h.len() > 0 {
        let p = h.drop_last();
        assert(!last_of(h, q, h.len() - 1));
        assert forall|i: int| !#[trigger] last_of(p, q, i) by {
            if last_of(p, q, i) {
                assert forall|k: int| i < k < h.len() implies (#[trigger] h[k]).req != q by {
                    if k < p.len() {
                        assert(p[k] == h[k]);
                    }
                }
                assert(last_of(h, q, i));
            }
        }
        lemma_no_last(p, q);
        assert forall|i: int| 0 <= i < h.len() implies (#[trigger] h[i]).req != q by {
            if i < p.len() {
                assert(p[i] == h[i]);
            }
        }
    }
}

/// A request that has not ended is not done.
proof fn lemma_not_done<S>(h: Deliveries<S>, q: ReqId)
    ensures
        !ended(h, q) ==> !done_in(h, q),
{
    if done_in(h, q) {
        lemma_done_ended(h, q);
    }
}

/// **One chunk more**: `new` are the outputs whose tokens are in chunk `ch`, which comes after
/// those delivered before.
proof fn lemma_one_chunk_more(
    q: ReqInput,
    t0: ClientOutput,
    t: ClientOutput,
    outs: Seq<TensorDataV>,
    new: Seq<TensorDataV>,
    ch: ChunkV,
)
    requires
        cut::cut_ok(q, t0, outs) && t.chunks == t0.chunks.push(ch),
        ch.at == outs.len() && ch.settled && ch.data.words().len() == new.len() && new.len() >= 1,
        outs.len() + new.len() <= cut::most(q),
        forall|k: int| 0 <= k < new.len() ==> (#[trigger] ch.data.words()[k]) == new[k].words()[0],
        forall|k: int| 0 <= k < outs.len() ==> !cut::stops(q, (#[trigger] outs[k]).words()[0]),
        forall|k: int| 0 <= k < new.len() - 1 ==> !cut::stops(q, (#[trigger] new[k]).words()[0]),
        t.done ==> outs.len() + new.len() == cut::most(q) || cut::stops(q, new.last().words()[0]),
    ensures
        cut::cut_ok(q, t, outs + new),
{
    reveal(cut::cut_ok);
    let (o2, m) = (outs + new, t0.chunks.len());
    assert forall|j: nat| j <= m implies #[trigger] cut::tokens_before(t.chunks, j)
        == cut::tokens_before(t0.chunks, j) by {
        lemma_before_same(t0.chunks, t.chunks, j);
    }
    assert(cut::tokens_before(t.chunks, (m + 1) as nat) == outs.len() + new.len()) by {
        assert(cut::tokens_before(t.chunks, m) == outs.len() && t.chunks[m as int] == ch);
        assert(((m + 1) as nat - 1) as nat == m);
    }
    assert forall|j: int, k: int|
        0 <= j < t.chunks.len() && 0 <= k < t.chunks[j].data.words().len() implies (
    #[trigger] t.chunks[j].data.words()[k]) == o2[cut::tokens_before(t.chunks, j as nat)
        + k].words()[0] by {
        if j < m {
            assert(t.chunks[j] == t0.chunks[j]);
            assert(t0.chunks[j].data.words()[k] == outs[cut::tokens_before(t0.chunks, j as nat)
                + k].words()[0]);
            cut::lemma_tokens_before(t0.chunks, j as nat, m);
        } else {
            assert(o2[outs.len() + k] == new[k]);
        }
    }
    assert forall|j: int| 0 <= j < t.chunks.len() implies (#[trigger] t.chunks[j]).at
        == cut::tokens_before(t.chunks, j as nat) && t.chunks[j].settled by {
        if j < m {
            assert(t.chunks[j] == t0.chunks[j]);
        }
    }
    assert forall|i: int| 0 <= i < o2.len() - 1 implies !cut::stops(
        q,
        (#[trigger] o2[i]).words()[0],
    ) by {
        if i < outs.len() {
            assert(o2[i] == outs[i]);
        } else {
            assert(o2[i] == new[i - outs.len()]);
        }
    }
    assert(o2.last() == new.last());
}

/// The number of tokens before chunk `j` depends only on the chunks before it, whatever comes
/// after.
proof fn lemma_before_same(a: Seq<ChunkV>, b: Seq<ChunkV>, j: nat)
    requires
        j <= a.len() <= b.len(),
        forall|k: int| 0 <= k < a.len() ==> #[trigger] a[k] == b[k],
    ensures
        cut::tokens_before(b, j) == cut::tokens_before(a, j),
    decreases j,
{
    if j > 0 {
        lemma_before_same(a, b, (j - 1) as nat);
        assert(a[j - 1] == b[j - 1]);
    }
}

/// A valid history whose steps are the requests' own stays so without its last entry.
proof fn lemma_stream_before<S>(x: RuleShape, w: Served, h: Deliveries<S>)
    requires
        h.len() > 0,
        stream_ok(x, w, h) && steps_owned(w.m, h),
    ensures
        stream_ok(x, w, h.drop_last()) && steps_owned(w.m, h.drop_last()),
{
    let (p, s) = (h.drop_last(), h.last());
    assert(p.push(s) =~= h);
    assert forall|i: int| 0 <= i < p.len() implies #[trigger] entry_ok(x, w, p, i) by {
        assert(entry_ok(x, w, h, i));
        lemma_entry_before(x, w, p, s, i);
    }
    reveal(steps_owned::<()>);
    assert forall|i: int| 0 <= i < p.len() implies #[trigger] entry_owned(w.m, p[i]) by {
        assert(entry_owned(w.m, h[i]));
    }
}

/// One more entry of request `q`, with steps: those of its tokens that the cut sent come after the
/// ones delivered before.
proof fn lemma_output_by_entry<S>(
    x: RuleShape,
    w: Served,
    h: Deliveries<S>,
    q: ReqId,
    c: Seq<StepId>,
    outs: Seq<TensorDataV>,
) -> (r: (Seq<StepId>, Seq<TensorDataV>))
    requires
        h.len() > 0 && h.last().req == q && h.last().commit.steps.len() > 0,
        stream_ok(x, w, h) && steps_owned(w.m, h),
        params_ok(w.m[q].input),
        output_from_steps(x, w, h.drop_last(), q, c, outs),
    ensures
        output_from_steps(x, w, h, q, r.0, r.1),
{
    let (p, s, e) = (h.drop_last(), h.last(), h.len() - 1);
    assert(p.push(s) =~= h);
    lemma_entry_push(p, s, q);
    lemma_done_push(p, s, q);
    lemma_log_push(p, s, q);
    assert(entry_ok(x, w, h, e));
    let n = lemma_cut_grows(x, w, h, q, c, outs);
    let (c2, o2) = (c + s.commit.steps.take(n as int), outs + s.commit.outs.take(n as int));
    assert(link_ok(x, w, h, e));
    assert(on_chain(x, w, p, q, c, outs)) by {
        reveal(output_from_steps::<()>);
    }
    lemma_steps_grow(x, w, h, q, c, outs, n);
    lemma_on_chain_grows(x, w, h, q, c, outs, n);
    assert(output_from_steps(x, w, h, q, c2, o2)) by {
        reveal(output_from_steps::<()>);
        assert(h[e].req == q);
        assert forall|i: int| #[trigger] last_of(h, q, i) && !ended(h, q) implies i == e by {
            if i < e {
                assert(h[e].req != q);
            }
        }
        assert forall|k: int| 0 <= k < o2.len() && !ended(h, q) implies !cut::stops(
            w.m[q].input,
            (#[trigger] o2[k]).words()[0],
        ) by {
            if k < outs.len() {
                assert(o2[k] == outs[k]);
            } else {
                assert(o2[k] == s.commit.outs[k - outs.len()]);
            }
        }
    }
    (c2, o2)
}

/// What the history delivered to request `q`, by induction over its entries.
proof fn lemma_output_from_steps<S>(x: RuleShape, w: Served, h: Deliveries<S>, q: ReqId) -> (r: (
    Seq<StepId>,
    Seq<TensorDataV>,
))
    requires
        stream_ok(x, w, h) && steps_owned(w.m, h),
        params_ok(w.m[q].input),
    ensures
        output_from_steps(x, w, h, q, r.0, r.1),
    decreases h.len(),
{
    if h.len() == 0 {
        lemma_empty_history_output::<S>(x, w, q);
        assert(h =~= Seq::empty());
        return (Seq::empty(), Seq::empty());
    }
    let (p, s, e) = (h.drop_last(), h.last(), h.len() - 1);
    lemma_stream_before(x, w, h);
    let (c, outs) = lemma_output_from_steps(x, w, p, q);
    if s.req == q && s.commit.steps.len() > 0 {
        return lemma_output_by_entry(x, w, h, q, c, outs);
    }
    assert(p.push(s) =~= h);
    lemma_entry_push(p, s, q);
    lemma_done_push(p, s, q);
    lemma_log_push(p, s, q);
    assert(entry_ok(x, w, h, e));
    lemma_first_same(p, s, q, c);
    assert(output_from_steps(x, w, h, q, c, outs)) by {
        reveal(output_from_steps::<()>);
        if s.req == q {
            // The gate stopped this entry, and it sent nothing.
            assert(ended(h, q) && h[e].req == q);
            reveal(on_chain::<()>);
        } else {
            lemma_last_same(p, s, q);
            lemma_on_chain_same(x, w, h, q, c, outs);
        }
    }
    (c, outs)
}

/// The steps delivered before, followed by the first `n` steps of the last entry, are the first
/// steps that the request keeps, and all of them if `n` is all of the entry's.
proof fn lemma_steps_grow<S>(
    x: RuleShape,
    w: Served,
    h: Deliveries<S>,
    q: ReqId,
    c: Seq<StepId>,
    outs: Seq<TensorDataV>,
    n: nat,
)
    requires
        h.len() > 0 && h.last().req == q && h.last().commit.steps.len() > 0,
        stream_ok(x, w, h) && steps_owned(w.m, h),
        output_from_steps(x, w, h.drop_last(), q, c, outs),
        n <= h.last().commit.steps.len(),
    ensures
        first_kept_steps(h, q, c + h.last().commit.steps.take(n as int)),
        n == h.last().commit.steps.len() ==> all_kept_steps(
            h,
            q,
            c + h.last().commit.steps.take(n as int),
        ),
{
    let (p, s, e) = (h.drop_last(), h.last(), h.len() - 1);
    assert(p.push(s) =~= h && h.take(e) =~= p);
    assert(entry_ok(x, w, h, e) && h[e] == s);
    assert(first_kept_steps(p, q, c) && all_kept_steps(p, q, c) && on_chain(x, w, p, q, c, outs))
        by {
        reveal(output_from_steps::<()>);
    }
    let whole = s.commit.steps.len();
    lemma_chain_grows(x, w, h, q, c, outs, whole);
    assert(s.commit.steps.take(whole as int) =~= s.commit.steps);
    lemma_chain_in_order(
        w,
        x.links,
        x.valid,
        q,
        c + s.commit.steps,
        outs + s.commit.outs.take(whole as int),
    );
    lemma_first_grows(p, s, q, c, n as int);
}

/// An entry of another request does not change which entry is the last of `q`.
proof fn lemma_last_same<S>(p: Deliveries<S>, s: Delivered<S>, q: ReqId)
    requires
        s.req != q,
    ensures
        forall|i: int| #[trigger]
            last_of(p.push(s), q, i) ==> last_of(p, q, i) && p.push(s)[i] == p[i],
        (forall|i: int| 0 <= i < p.push(s).len() ==> (#[trigger] p.push(s)[i]).req != q) ==> forall|
            i: int,
        |
            0 <= i < p.len() ==> (#[trigger] p[i]).req != q,
{
    let h = p.push(s);
    assert forall|i: int| #[trigger] last_of(h, q, i) implies last_of(p, q, i) && h[i] == p[i] by {
        assert(h[p.len() as int] == s);
        assert forall|k: int| i < k < p.len() implies (#[trigger] p[k]).req != q by {
            assert(h[k] == p[k]);
        }
    }
    if forall|i: int| 0 <= i < h.len() ==> (#[trigger] h[i]).req != q {
        assert forall|i: int| 0 <= i < p.len() implies (#[trigger] p[i]).req != q by {
            assert(h[i] == p[i]);
        }
    }
}

/// The last entry of a request that has not ended has a step: an entry without one was stopped by
/// the gate, which ends the request.
proof fn lemma_goes_on_has_step<S>(x: RuleShape, w: Served, h: Deliveries<S>)
    requires
        h.len() > 0 && stream_ok(x, w, h) && !ended(h, h.last().req),
    ensures
        h.last().commit.steps.len() > 0 && h.last().commit.outs.len()
            == h.last().commit.steps.len(),
{
    let e = h.len() - 1;
    assert(entry_ok(x, w, h, e) && h[e] == h.last());
    assert(!h[e].stopped()) by {
        reveal(ended::<()>);
    }
    assert(link_ok(x, w, h, e));
}

/// While request `q` has not ended, what it kept is one chain, by induction over its entries.
proof fn lemma_kept_on_chain<S>(x: RuleShape, w: Served, h: Deliveries<S>, q: ReqId)
    requires
        stream_ok(x, w, h) && steps_owned(w.m, h) && !ended(h, q),
    ensures
        on_chain(x, w, h, q, steps_kept(h, q), outputs_kept(h, q)),
    decreases h.len(),
{
    if h.len() == 0 {
        reveal(chain_ok);
        reveal(on_chain::<()>);
        return;
    }
    let (p, s) = (h.drop_last(), h.last());
    assert(p.push(s) =~= h);
    lemma_stream_before(x, w, h);
    lemma_entry_push(p, s, q);
    lemma_kept_on_chain(x, w, p, q);
    if s.req == q {
        let n = s.commit.steps.len();
        lemma_goes_on_has_step(x, w, h);
        lemma_on_chain_grows(x, w, h, q, steps_kept(p, q), outputs_kept(p, q), n);
        assert(s.commit.steps.take(n as int) =~= s.commit.steps && s.commit.outs.take(n as int)
            =~= s.commit.outs);
    } else {
        lemma_on_chain_same(x, w, h, q, steps_kept(p, q), outputs_kept(p, q));
    }
}

/// **What a request that has not ended has kept is one chain**, and the chain is not empty once the
/// request has an entry.
pub proof fn lemma_stream_kept<S>(x: RuleShape, w: Served, h: Deliveries<S>, q: ReqId)
    requires
        stream_ok(x, w, h) && steps_owned(w.m, h) && !ended(h, q),
    ensures
        chain_ok(w, x.links, x.valid, q, steps_kept(h, q), outputs_kept(h, q)),
        forall|i: int|
            0 <= i < h.len() && (#[trigger] h[i]).req == q ==> w.m.contains_key(q) && steps_kept(
                h,
                q,
            ).len() > 0,
{
    lemma_kept_on_chain(x, w, h, q);
    assert(chain_ok(w, x.links, x.valid, q, steps_kept(h, q), outputs_kept(h, q))) by {
        reveal(on_chain::<()>);
    }
    assert forall|i: int| 0 <= i < h.len() && (#[trigger] h[i]).req == q implies w.m.contains_key(q)
        && steps_kept(h, q).len() > 0 by {
        assert(entry_ok(x, w, h, i));
        reveal(ended::<()>);
        lemma_some_kept(h, i);
    }
}

/// Each entry has at most one step: the history of a rule that keeps one step at a time.
#[verifier::opaque]
pub open spec fn steps_alone<S>(h: Deliveries<S>) -> bool {
    forall|i: int| 0 <= i < h.len() ==> (#[trigger] h[i]).commit.steps.len() <= 1
}

/// **If each entry has at most one step, the client gets one token at a time** (`cut::one_by_one`).
pub proof fn lemma_stream_one_by_one<S>(x: RuleShape, w: Served, h: Deliveries<S>, q: ReqId)
    requires
        stream_ok(x, w, h) && steps_alone(h),
        params_ok(w.m[q].input),
    ensures
        cut::one_by_one(client_output_of(h, q)),
    decreases h.len(),
{
    reveal(cut::one_by_one);
    if h.len() == 0 {
        return;
    }
    let (p, s, e) = (h.drop_last(), h.last(), h.len() - 1);
    assert(p.push(s) =~= h && h.take(e) =~= p);
    assert forall|i: int| 0 <= i < p.len() implies #[trigger] entry_ok(x, w, p, i) by {
        assert(entry_ok(x, w, h, i));
        lemma_entry_before(x, w, p, s, i);
    }
    assert(steps_alone(p)) by {
        reveal(steps_alone::<()>);
        assert forall|i: int| 0 <= i < p.len() implies (#[trigger] p[i]).commit.steps.len()
            <= 1 by {
            assert(p[i] == h[i]);
        }
    }
    lemma_stream_one_by_one(x, w, p, q);
    lemma_log_push(p, s, q);
    assert(entry_ok(x, w, h, e) && h[e] == s);
    assert(s.commit.steps.len() <= 1) by {
        reveal(steps_alone::<()>);
    }
    if s.req == q && s.commit.steps.len() == 1 {
        lemma_last_cut(x, w, h);
        let n = lemma_cut_output(s.commit, w.m[q].input, delivered_steps(p, q), s.cut);
        let (t0, t) = (client_output_of(p, q), client_output_of(h, q));
        if let Some(ch) = s.cut.chunk {
            assert(t.chunks == t0.chunks.push(ch) && n == 1);
            assert forall|j: int| 0 <= j < t.chunks.len() implies TensorDataV::words(
                (#[trigger] t.chunks[j]).data,
            ).len() == 1 by {
                if j < t0.chunks.len() {
                    assert(t.chunks[j] == t0.chunks[j]);
                }
            }
        }
    }
}

/// If every valid output is a token, each output of a chain is one word.
proof fn lemma_chain_of_tokens(
    w: Served,
    l: LinksV,
    valid: ISet<TensorDataV>,
    q: ReqId,
    of: (Seq<StepId>, Seq<TensorDataV>),
    vocab: nat,
)
    requires
        chain_ok(w, l, valid, q, of.0, of.1),
        forall|t: TensorDataV| #[trigger] valid.contains(t) ==> token(t, vocab),
    ensures
        forall|k: int| 0 <= k < of.1.len() ==> (#[trigger] of.1[k]).words().len() == 1,
{
    reveal(chain_ok);
    let (c, outs) = of;
    assert forall|k: int| 0 <= k < outs.len() implies (#[trigger] outs[k]).words().len() == 1 by {
        let s = c[k];
        assert(w.m[q].own.contains(s) && valid.contains(outs[k]));
        assert(token(outs[k], vocab));
    }
}

/// **The token rules' part of the release claim**: what the history delivered to the client of `q`
/// is the tokens of one chain of its own steps, cut as it asked.
pub proof fn lemma_stream_output_ok<S>(
    x: RuleShape,
    w: Served,
    h: Deliveries<S>,
    q: ReqId,
    vocab: nat,
) -> (r: (Seq<StepId>, Seq<TensorDataV>))
    requires
        stream_ok(x, w, h) && steps_owned(w.m, h),
        w.m.contains_key(q) ==> params_ok(w.m[q].input),
        client_output_of(h, q).chunks.len() > 0 || client_output_of(h, q).done,
        forall|t: TensorDataV| #[trigger] x.valid.contains(t) ==> token(t, vocab),
    ensures
        w.m.contains_key(q),
        chain_ok(w, x.links, x.valid, q, r.0, r.1),
        output_tokens_in_order(client_output_of(h, q), r.1),
        cut::cut_ok(w.m[q].input, client_output_of(h, q), r.1),
        cut::done_when_whole(w.m[q].input, client_output_of(h, q)),
        first_kept_steps(h, q, r.0),
{
    let i = lemma_output_has_entry(h, q);
    assert(entry_ok(x, w, h, i));
    let (c, outs) = lemma_output_from_steps(x, w, h, q);
    reveal(output_from_steps::<()>);
    reveal(on_chain::<()>);
    lemma_chain_of_tokens(w, x.links, x.valid, q, (c, outs), vocab);
    cut::lemma_cut_words_in_order(w.m[q].input, client_output_of(h, q), outs);
    (c, outs)
}

} // verus!
