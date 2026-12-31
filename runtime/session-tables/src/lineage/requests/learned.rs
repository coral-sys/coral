//! **A step that took its token on the GPU, once the host has read that token.** Until then the
//! step's line holds the filler that its leaf was given, and the record does not know the input
//! tokens of its chain (`known_input_tokens_ok`). Two things happen to it, one after the other:
//!
//! - **First the token is read** (`lemma_token_id_read`): the line holds the token, and the step
//!   has no parent on the feed edge, as if the host had fed it.
//! - **Then the input tokens of its chain become known** (`lemma_rows_known`), once those of the
//!   step before it are: they are those, and then its own. This asks nothing of how the step was
//!   fed, so it also serves a step that the host fed after one with an unknown token.
//!
//! After both, the record is that of a step that the host fed, so all that is shown of such a step
//! holds of it.
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, dead_code))]
use super::step_graph::*;
use super::*;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{edge_chain, input_tokens};

verus! {

/// The step graph in which step `s` has no parent on the feed edge.
#[verifier::opaque]
pub open spec fn without_edge(d: StepGraph, l: StepGraphLinks, s: StepId) -> StepGraph {
    if l.feed is Some && s.0 < d.steps.len() {
        let old = d.steps[s.0 as int];
        StepGraph {
            steps: d.steps.update(
                s.0 as int,
                Step { parents: old.parents.remove(l.feed->0), ..old },
            ),
            ..d
        }
    } else {
        d
    }
}

/// The record in which step `s` holds the input token `token_id`.
#[verifier::opaque]
pub open spec fn with_token(t: LineageLog, s: StepId, token_id: TensorDataV) -> LineageLog {
    LineageLog {
        steps: t.steps.update(s.0 as int, StepLine { token: Some(token_id), ..line(t.steps, s) }),
        ..t
    }
}

/// The record in which the chain of step `s` took in `tokens`.
#[verifier::opaque]
pub open spec fn with_took(t: LineageLog, s: StepId, tokens: Seq<TensorDataV>) -> LineageLog {
    LineageLog {
        steps: t.steps.update(s.0 as int, StepLine { took: Some(tokens), ..line(t.steps, s) }),
        ..t
    }
}

/// What [`without_edge`] changes: one parent of one step.
pub proof fn lemma_without_edge(d: StepGraph, l: StepGraphLinks, s: StepId)
    ensures
        ({
            let d2 = without_edge(d, l, s);
            &&& d2.steps.len() == d.steps.len()
            &&& forall|x: int|
                0 <= x < d.steps.len() ==> (#[trigger] d2.steps[x]).stage == d.steps[x].stage
            &&& forall|x: StepId, e: EdgeId| #[trigger]
                parent(d2, x, e) == if x == s && l.feed == Some(e) {
                    None
                } else {
                    parent(d, x, e)
                }
        }),
{
    reveal(without_edge);
}

/// What [`with_token`] changes: the input token of one line.
pub proof fn lemma_with_token(t: LineageLog, s: StepId, token_id: TensorDataV)
    requires
        s.0 < t.steps.len(),
    ensures
        ({
            let t2 = with_token(t, s, token_id);
            &&& t2.steps.len() == t.steps.len() && t2.reqs == t.reqs
            &&& line(t2.steps, s) == (StepLine { token: Some(token_id), ..line(t.steps, s) })
            &&& forall|x: StepId|
                x != s && x.0 < t.steps.len() ==> #[trigger] line(t2.steps, x) == line(t.steps, x)
        }),
{
    reveal(with_token);
}

/// What [`with_took`] changes: the known input tokens of one line.
pub proof fn lemma_with_took(t: LineageLog, s: StepId, tokens: Seq<TensorDataV>)
    requires
        s.0 < t.steps.len(),
    ensures
        ({
            let t2 = with_took(t, s, tokens);
            &&& t2.steps.len() == t.steps.len() && t2.reqs == t.reqs
            &&& line(t2.steps, s) == (StepLine { took: Some(tokens), ..line(t.steps, s) })
            &&& forall|x: StepId|
                x != s && x.0 < t.steps.len() ==> #[trigger] line(t2.steps, x) == line(t.steps, x)
        }),
{
    reveal(with_took);
}

/// A chain on another edge than the feed edge stays.
pub proof fn lemma_chain_without_edge(
    d: StepGraph,
    l: StepGraphLinks,
    s: StepId,
    e: EdgeId,
    x: StepId,
)
    requires
        l.feed != Some(e),
    ensures
        edge_chain(without_edge(d, l, s), e, x) == edge_chain(d, e, x),
    decreases x.0,
{
    let d2 = without_edge(d, l, s);
    lemma_without_edge(d, l, s);
    assert(parent(d2, x, e) == parent(d, x, e));
    match parent(d, x, e) {
        Some(p) => {
            lemma_chain_without_edge(d, l, s, e, p);
            lemma_chain_step(d, e, x, p);
            lemma_chain_step(d2, e, x, p);
        },
        None => {
            lemma_chain_first(d, e, x);
            lemma_chain_first(d2, e, x);
        },
    }
}

/// Two graphs with the same parents on edge `e` have the same chains there.
pub(in crate::lineage) proof fn lemma_chain_same(d: StepGraph, d2: StepGraph, e: EdgeId, x: StepId)
    requires
        forall|s: StepId| #[trigger] parent(d2, s, e) == parent(d, s, e),
    ensures
        edge_chain(d2, e, x) == edge_chain(d, e, x),
    decreases x.0,
{
    assert(parent(d2, x, e) == parent(d, x, e));
    match parent(d, x, e) {
        Some(p) => {
            lemma_chain_same(d, d2, e, p);
            lemma_chain_step(d, e, x, p);
            lemma_chain_step(d2, e, x, p);
        },
        None => {
            lemma_chain_first(d, e, x);
            lemma_chain_first(d2, e, x);
        },
    }
}

/// A record that is right for a graph is right for one with the same parents on the input edge.
pub proof fn lemma_requests_same(t: LineageLog, d: StepGraph, d2: StepGraph, e: EdgeId)
    requires
        requests_ok(t, d, e),
        d2.steps.len() == d.steps.len(),
        forall|s: StepId| #[trigger] parent(d2, s, e) == parent(d, s, e),
    ensures
        requests_ok(t, d2, e),
{
    reveal(requests_ok);
    assert forall|s: StepId| s.0 < d2.steps.len() implies #[trigger] line_ok(t.steps, d2, e, s) by {
        assert(line_ok(t.steps, d, e, s));
        lemma_chain_same(d, d2, e, s);
    }
}

// ---------------------------------------------------------------- 1. The token is read
/// Step `s` took its token on the GPU and nobody has read it yet, as far as the record knows: it
/// has a feed parent. The feed edge is not the input edge.
// verus-lint: allow(no-new-open-spec): what the session shows of a step whose token it has read
pub open spec fn took_unread_token(
    d: StepGraph,
    l: StepGraphLinks,
    t: LineageLog,
    s: StepId,
) -> bool {
    l.feed != Some(l.input_edge) && line(t.steps, s).token is Some && step_graph_feed_parent(
        d,
        l,
        s,
    ) is Some
}

/// **The host has read the token that step `s` took on the GPU**: the record in which `s` holds it
/// is right for the step graph in which `s` has no parent on the feed edge. `token_id` is any
/// value: the caller has to show that it is the output of the step before, and one input token in
/// the form of the input.
pub proof fn lemma_token_id_read(
    d: StepGraph,
    l: StepGraphLinks,
    t: LineageLog,
    s: StepId,
    token_id: TensorDataV,
)
    requires
        requests_ok(t, d, l.input_edge) && steps_ok(d, l, t),
        took_unread_token(d, l, t, s),
    ensures
        requests_ok(with_token(t, s, token_id), without_edge(d, l, s), l.input_edge),
        steps_ok(without_edge(d, l, s), l, with_token(t, s, token_id)),
{
    let (d2, t2) = (without_edge(d, l, s), with_token(t, s, token_id));
    lemma_without_edge(d, l, s);
    lemma_unknown(d, l, t, s);
    lemma_ok_len(t, d, l.input_edge);
    lemma_with_token(t, s, token_id);
    assert(requests_ok(t2, d2, l.input_edge)) by {
        assert forall|x: StepId| x.0 < d2.steps.len() implies #[trigger] line_ok(
            t2.steps,
            d2,
            l.input_edge,
            x,
        ) by {
            lemma_read_line(d, l, t, s, token_id, x);
        }
        reveal(requests_ok);
        assert forall|q: ReqId| #[trigger] t2.reqs.contains_key(q) implies req_ok(t2, q) by {
            assert(req_ok(t, q));
        }
    }
    assert(steps_ok(d2, l, t2)) by {
        assert forall|x: StepId| x.0 < d2.steps.len() implies #[trigger] step_ok(d2, l, t2, x) by {
            lemma_step_read(d, l, t, s, token_id, x);
        }
        reveal(steps_ok);
    }
}

/// The input tokens of the chain of a step that has a feed parent are not known.
pub proof fn lemma_unknown(d: StepGraph, l: StepGraphLinks, t: LineageLog, s: StepId)
    requires
        steps_ok(d, l, t),
        step_graph_feed_parent(d, l, s) is Some,
    ensures
        s.0 < d.steps.len() && line(t.steps, s).took is None,
{
    reveal(steps_ok);
    assert(step_ok(d, l, t, s));
    reveal(step_ok);
    reveal(known_input_tokens_ok);
}

/// Line `x` stays right: `s` is on no chain whose input tokens are known.
proof fn lemma_read_line(
    d: StepGraph,
    l: StepGraphLinks,
    t: LineageLog,
    s: StepId,
    token_id: TensorDataV,
    x: StepId,
)
    requires
        requests_ok(t, d, l.input_edge) && steps_ok(d, l, t),
        took_unread_token(d, l, t, s),
        x.0 < d.steps.len(),
    ensures
        line_ok(with_token(t, s, token_id).steps, without_edge(d, l, s), l.input_edge, x),
{
    let e = l.input_edge;
    let (d2, t2) = (without_edge(d, l, s), with_token(t, s, token_id));
    let c = edge_chain(d, e, x);
    lemma_unknown(d, l, t, s);
    reveal(requests_ok);
    lemma_with_token(t, s, token_id);
    lemma_chain_without_edge(d, l, s, e, x);
    lemma_chain_rises(d, e, x);
    assert(line_ok(t.steps, d, e, x));
    assert forall|i: int| 0 <= i < c.len() implies c[i].0 <= x.0 by {
        if i < c.len() - 1 {
            assert(c[i].0 < c[c.len() - 1].0);
        }
    }
    if line(t.steps, x).took is Some {
        assert forall|i: int| 0 <= i < c.len() implies c[i] != s by {
            lemma_known_chain(d, l, t, x, i);
        }
        assert forall|i: int| 0 <= i < c.len() implies (#[trigger] line(t2.steps, c[i])).token
            == Some(line(t.steps, x).took->0[i]) by {
            assert(line(t.steps, c[i]).token == Some(line(t.steps, x).took->0[i]));
        }
    }
    assert forall|i: int|
        0 <= i < c.len() && c[i].0 >= line(t2.steps, x).base.0 && line(
            t2.steps,
            x,
        ).is_client() implies (#[trigger] line(t2.steps, c[i])).client_of(
        line(t2.steps, x).req->0,
    ) by {
        assert(line(t.steps, c[i]).client_of(line(t.steps, x).req->0));
    }
}

/// Step `x` keeps `step_ok`.
proof fn lemma_step_read(
    d: StepGraph,
    l: StepGraphLinks,
    t: LineageLog,
    s: StepId,
    token_id: TensorDataV,
    x: StepId,
)
    requires
        t.steps.len() == d.steps.len() && steps_ok(d, l, t),
        took_unread_token(d, l, t, s),
        x.0 < d.steps.len(),
    ensures
        step_ok(without_edge(d, l, s), l, with_token(t, s, token_id), x),
{
    let (d2, t2) = (without_edge(d, l, s), with_token(t, s, token_id));
    lemma_unknown(d, l, t, s);
    lemma_without_edge(d, l, s);
    lemma_with_token(t, s, token_id);
    reveal(steps_ok);
    assert(step_ok(d, l, t, x));
    reveal(step_ok);
    lemma_fewer_parents(d, d2, l, t, t2, x);
}

/// Step `x` keeps the clauses of `step_ok` on its parents and on known input tokens when it has
/// some parents fewer but the same one on the input edge, and the lines stay of the same kind. The
/// clauses read its parents, and of the lines only what [`lines_same_shape`] says and whether the
/// input tokens of a chain are known.
proof fn lemma_fewer_parents(
    d: StepGraph,
    d2: StepGraph,
    l: StepGraphLinks,
    t: LineageLog,
    t2: LineageLog,
    x: StepId,
)
    requires
        x.0 < d.steps.len() && d2.steps.len() == d.steps.len() && t.steps.len() == d.steps.len(),
        forall|p: int|
            0 <= p < d.steps.len() ==> (#[trigger] d2.steps[p]).stage == d.steps[p].stage,
        forall|e: EdgeId|
            (#[trigger] parent(d2, x, e)) is Some ==> parent(d, x, e) == parent(d2, x, e),
        parent(d2, x, l.input_edge) == parent(d, x, l.input_edge),
        t2.steps.len() == t.steps.len() && t2.reqs == t.reqs,
        forall|p: StepId|
            p.0 < t.steps.len() ==> lines_same_shape(
                #[trigger] line(t2.steps, p),
                line(t.steps, p),
            ),
        forall|p: StepId|
            p.0 < t.steps.len() && line(t.steps, p).took is Some ==> (#[trigger] line(
                t2.steps,
                p,
            )).took is Some,
    ensures
        step_parents_ok(d, l, t, x) ==> step_parents_ok(d2, l, t2, x),
        q_parents_ok(d, l, t, line(t.steps, x).req->0, x) ==> q_parents_ok(
            d2,
            l,
            t2,
            line(t.steps, x).req->0,
            x,
        ),
        line(t.steps, x).took is Some && known_input_tokens_ok(d, l, t, x)
            ==> known_input_tokens_ok(d2, l, t2, x),
        line(t2.steps, x).took is None ==> known_input_tokens_ok(d2, l, t2, x),
{
    assert forall|p: StepId| is_load_step_in_log(d, l, t, p) implies #[trigger] is_load_step_in_log(
        d2,
        l,
        t2,
        p,
    ) by {
        assert(lines_same_shape(line(t2.steps, p), line(t.steps, p)));
    }
    if step_parents_ok(d, l, t, x) {
        reveal(step_parents_ok);
        assert forall|e: EdgeId| (#[trigger] parent(d2, x, e)) is Some implies parent(
            d2,
            x,
            l.input_edge,
        ) == parent(d2, x, e) || e == l.load_edge && is_load_step_in_log(
            d2,
            l,
            t2,
            parent(d2, x, e)->0,
        ) || holds_value_for_edge(l, t2, e, parent(d2, x, e)->0) by {
            assert(parent(d, x, e) == parent(d2, x, e));
            assert(lines_same_shape(
                line(t2.steps, parent(d, x, e)->0),
                line(t.steps, parent(d, x, e)->0),
            ));
        }
    }
    let q = line(t.steps, x).req->0;
    if q_parents_ok(d, l, t, q, x) {
        reveal(q_parents_ok);
        assert forall|e: EdgeId| (#[trigger] parent(d2, x, e)) is Some implies q_parent_ok(
            d2,
            l,
            t2,
            q,
            e,
            parent(d2, x, e)->0,
        ) by {
            let p = parent(d2, x, e)->0;
            assert(parent(d, x, e) == Some(p));
            assert(q_parent_ok(d, l, t, q, e, p));
            if nonclient_of(t, q, p) {
                assert(lines_same_shape(line(t2.steps, p), line(t.steps, p)));
            }
        }
    }
    reveal(known_input_tokens_ok);
    if line(t.steps, x).took is Some && known_input_tokens_ok(d, l, t, x) {
        if let Some(p) = parent(d, x, l.input_edge) {
            assert(line(t2.steps, p).took is Some);
        }
    }
}

/// The two lines name the same request, and either both hold an input token, given by the same side
/// (client or engine), or neither does.
// verus-lint: allow(no-new-open-spec): a flat conjunction over two lines
pub open spec fn lines_same_shape(a: StepLine, b: StepLine) -> bool {
    a.req == b.req && a.fed == b.fed && (a.token is Some) == (b.token is Some) && a.value == b.value
}

// ---------------------------------------------------------------- 2. The rows of its chain are
// known
/// The input tokens of the chain of the step before `s` are known, and `s` is a step that the host
/// fed, or counts as one: it has no feed parent.
// verus-lint: allow(no-new-open-spec): what the session shows before it tells a step's rows
pub open spec fn rows_come(
    d: StepGraph,
    l: StepGraphLinks,
    t: LineageLog,
    s: StepId,
    p: StepId,
) -> bool {
    &&& s.0 < d.steps.len() && line(t.steps, s).token is Some && line(t.steps, s).fed
        && step_graph_feed_parent(d, l, s) is None
    &&& parent(d, s, l.input_edge) == Some(p) && line(t.steps, p).took is Some
}

/// The input tokens of the chain of step `s`, whose parent is step `p`.
// verus-lint: allow(no-new-open-spec): names the rows that are known, for lemma_rows_known's statement
pub open spec fn input_tokens_from_parent(t: LineageLog, s: StepId, p: StepId) -> Seq<TensorDataV> {
    line(t.steps, p).took->0.push(line(t.steps, s).token->0)
}

/// **Once the input tokens of the chain of the step before are known, so are those of `s`**: they
/// are these, and then its own. If the record knew them already, it knew the same ones.
pub proof fn lemma_rows_known(d: StepGraph, l: StepGraphLinks, t: LineageLog, s: StepId, p: StepId)
    requires
        requests_ok(t, d, l.input_edge) && steps_ok(d, l, t),
        rows_come(d, l, t, s, p),
    ensures
        requests_ok(with_took(t, s, input_tokens_from_parent(t, s, p)), d, l.input_edge),
        steps_ok(d, l, with_took(t, s, input_tokens_from_parent(t, s, p))),
        line(t.steps, s).took matches Some(h) ==> h == input_tokens_from_parent(t, s, p),
{
    let (e, tokens) = (l.input_edge, input_tokens_from_parent(t, s, p));
    let t2 = with_took(t, s, tokens);
    lemma_ok_len(t, d, e);
    lemma_with_took(t, s, tokens);
    let (c, cp) = (edge_chain(d, e, s), edge_chain(d, e, p));
    lemma_chain_step(d, e, s, p);
    assert(line_ok(t.steps, d, e, p) && line_ok(t.steps, d, e, s)) by {
        reveal(requests_ok);
    }
    assert(held(t.steps, c, tokens)) by {
        assert forall|i: int| 0 <= i < c.len() implies (#[trigger] line(t.steps, c[i])).token
            == Some(tokens[i]) by {
            if i < cp.len() {
                assert(c[i] == cp[i] && line(t.steps, cp[i]).token == Some(tokens[i]));
            }
        }
    }
    if let Some(h) = line(t.steps, s).took {
        assert forall|i: int| 0 <= i < c.len() implies h[i] == tokens[i] by {
            assert(line(t.steps, c[i]).token == Some(h[i]) && line(t.steps, c[i]).token == Some(
                tokens[i],
            ));
        }
        assert(h =~= tokens);
    }
    assert(requests_ok(t2, d, e)) by {
        reveal(requests_ok);
        assert forall|x: StepId| x.0 < d.steps.len() implies #[trigger] line_ok(
            t2.steps,
            d,
            e,
            x,
        ) by {
            lemma_chain_rises(d, e, x);
            assert(line_ok(t.steps, d, e, x));
            lemma_line_same(t.steps, t2.steps, d, e, x);
        }
        assert forall|q: ReqId| #[trigger] t2.reqs.contains_key(q) implies req_ok(t2, q) by {
            assert(req_ok(t, q));
        }
    }
    assert(steps_ok(d, l, t2)) by {
        reveal(steps_ok);
        assert forall|x: StepId| x.0 < d.steps.len() implies #[trigger] step_ok(d, l, t2, x) by {
            assert(step_ok(d, l, t, x));
            reveal(step_ok);
            lemma_fewer_parents(d, d, l, t, t2, x);
            if x == s {
                reveal(known_input_tokens_ok);
            }
        }
    }
}

/// Line `x` stays right in a list whose lines hold the same input tokens for the same requests, if
/// its input tokens of the chain of `x` are the same as before, or are those that the chain holds.
proof fn lemma_line_same(t: Seq<StepLine>, t2: Seq<StepLine>, d: StepGraph, e: EdgeId, x: StepId)
    requires
        line_ok(t, d, e, x),
        x.0 < d.steps.len() && t.len() == d.steps.len() && t2.len() == t.len(),
        forall|p: StepId|
            p.0 < t.len() ==> {
                &&& (#[trigger] line(t2, p)).token == line(t, p).token && line(t2, p).req == line(
                    t,
                    p,
                ).req
                &&& line(t2, p).fed == line(t, p).fed && line(t2, p).base == line(t, p).base
            },
        line(t2, x).took == line(t, x).took || line(t2, x).took is Some && held(
            t,
            edge_chain(d, e, x),
            line(t2, x).took->0,
        ),
    ensures
        line_ok(t2, d, e, x),
{
    let c = edge_chain(d, e, x);
    lemma_chain_rises(d, e, x);
    assert forall|i: int| 0 <= i < c.len() implies c[i].0 <= x.0 by {
        if i < c.len() - 1 {
            assert(c[i].0 < c[c.len() - 1].0);
        }
    }
    if let Some(h) = line(t2, x).took {
        assert(held(t, c, h));
        assert forall|i: int| 0 <= i < c.len() implies (#[trigger] line(t2, c[i])).token == Some(
            h[i],
        ) by {
            assert(line(t, c[i]).token == Some(h[i]));
        }
    }
    assert forall|i: int|
        0 <= i < c.len() && c[i].0 >= line(t2, x).base.0 && line(t2, x).is_client() implies (
    #[trigger] line(t2, c[i])).client_of(line(t2, x).req->0) by {
        assert(line(t, c[i]).client_of(line(t, x).req->0));
    }
}

// ---------------------------------------------------------------- A run
/// **The premises are met by a run that a session makes, and in the order of the chain**: the load
/// step, a request's only input step, and two steps that took their tokens on the GPU
/// ([`small_run`]). Both tokens, `a` and `b`, can be read at once. Then the input tokens of the
/// first step's chain can be known and those of the second cannot. Once the first are known, the
/// second are too: the request's input token, `a` and `b`.
proof fn control_rows_are_known_in_order(
    input: ReqInput,
    filler: TensorDataV,
    a: TensorDataV,
    b: TensorDataV,
)
    requires
        input_tokens(input).len() == 1,
    ensures
        ({
            let (d, l, t) = small_run(input, filler);
            let (s1, s2, s3) = (StepId(1), StepId(2), StepId(3));
            let (d2, t2) = (without_edge(d, l, s3), with_token(t, s3, b));
            let (d3, t3) = (without_edge(d2, l, s2), with_token(t2, s2, a));
            let t4 = with_took(t3, s2, input_tokens_from_parent(t3, s2, s1));
            &&& requests_ok(t, d, l.input_edge) && steps_ok(d, l, t)
            &&& took_unread_token(d, l, t, s3) && took_unread_token(d2, l, t2, s2)
            &&& requests_ok(t3, d3, l.input_edge) && steps_ok(d3, l, t3)
            &&& rows_come(d3, l, t3, s2, s1) && !rows_come(d3, l, t3, s3, s2)
            &&& rows_come(d3, l, t4, s3, s2) && input_tokens_from_parent(t4, s3, s2) == seq![
                input_tokens(input)[0],
                a,
                b,
            ]
        }),
{
    let (d, l, t) = small_run(input, filler);
    let (s1, s2, s3) = (StepId(1), StepId(2), StepId(3));
    lemma_small_run(input, filler);
    let (d2, t2) = (without_edge(d, l, s3), with_token(t, s3, b));
    let (d3, t3) = (without_edge(d2, l, s2), with_token(t2, s2, a));
    assert(parent(d, s2, l.input_edge) == Some(s1) && parent(d, s3, l.input_edge) == Some(s2));
    lemma_token_id_read(d, l, t, s3, b);
    lemma_without_edge(d, l, s3);
    lemma_with_token(t, s3, b);
    lemma_token_id_read(d2, l, t2, s2, a);
    lemma_without_edge(d2, l, s2);
    lemma_with_token(t2, s2, a);
    assert(line(t3.steps, s1) == line(t2.steps, s1) && line(t2.steps, s1) == line(t.steps, s1));
    assert(parent(d3, s2, l.input_edge) == parent(d2, s2, l.input_edge) && parent(
        d3,
        s3,
        l.input_edge,
    ) == parent(d2, s3, l.input_edge));
    lemma_with_took(t3, s2, input_tokens_from_parent(t3, s2, s1));
    assert(input_tokens(input).push(a).push(b) =~= seq![input_tokens(input)[0], a, b]);
}

/// A small run: the load step, the only input step of request 0, and two more steps of it, each of
/// which took in the output of the step before it on the GPU.
spec fn small_run(input: ReqInput, filler: TensorDataV) -> (StepGraph, StepGraphLinks, LineageLog) {
    let (along, feed, load) = (EdgeId(0), EdgeId(1), EdgeId(2));
    let l = StepGraphLinks {
        across: along,
        within: along,
        input_edge: along,
        input_first: true,
        input_stage: StageId(0),
        first_stage: StageId(1),
        stage: StageId(2),
        fed: true,
        load_edge: load,
        load_stage: StageId(3),
        feed: Some(feed),
        values: Seq::empty(),
    };
    let from_load = IMap::<EdgeId, StepId>::empty().insert(load, StepId(0));
    let on_gpu = |p: StepId|
        Step {
            stage: StageId(2),
            parents: from_load.insert(along, p).insert(feed, p),
            last: StepId(p.0 + 1),
        };
    let d = StepGraph {
        steps: seq![
            Step { stage: StageId(3), parents: IMap::empty(), last: StepId(0) },
            Step { stage: StageId(1), parents: from_load, last: StepId(1) },
            on_gpu(StepId(1)),
            on_gpu(StepId(2)),
        ],
        group: along,
    };
    let (q, tokens) = (ReqId(0), input_tokens(input));
    let fed = |s: StepId|
        StepLine { req: Some(q), token: Some(filler), fed: true, took: None, base: s, value: None };
    let steps = seq![
        StepLine { req: None, token: None, fed: false, took: None, base: StepId(0), value: None },
        StepLine {
            req: Some(q),
            token: Some(tokens[0]),
            fed: false,
            took: Some(tokens),
            base: StepId(1),
            value: None,
        },
        fed(StepId(2)),
        fed(StepId(3)),
    ];
    (
        d,
        l,
        LineageLog {
            steps,
            reqs: Map::empty().insert(
                q,
                ReqLine {
                    input,
                    resolved_seed: 0,
                    tokens,
                    last: Some(StepId(1)),
                    aux_inputs: Map::empty(),
                    delivered: Seq::empty(),
                },
            ),
        },
    )
}

/// The small run meets both halves of the record's invariant.
proof fn lemma_small_run(input: ReqInput, filler: TensorDataV)
    requires
        input_tokens(input).len() == 1,
    ensures
        ({
            let (d, l, t) = small_run(input, filler);
            requests_ok(t, d, l.input_edge) && steps_ok(d, l, t) && d.steps.len() == 4
                && t.steps.len() == 4
        }),
{
    let (d, l, t) = small_run(input, filler);
    let (s0, s1, s2, s3) = (StepId(0), StepId(1), StepId(2), StepId(3));
    assert(parent(d, s1, l.input_edge) is None && parent(d, s2, l.input_edge) == Some(s1) && parent(
        d,
        s3,
        l.input_edge,
    ) == Some(s2));
    lemma_chain_first(d, l.input_edge, s1);
    assert(requests_ok(t, d, l.input_edge)) by {
        reveal(requests_ok);
        assert(edge_chain(d, l.input_edge, s1)[0] == s1);
        assert forall|s: StepId| s.0 < d.steps.len() implies #[trigger] line_ok(
            t.steps,
            d,
            l.input_edge,
            s,
        ) by {
            assert(s == s0 || s == s1 || s == s2 || s == s3);
        }
        reveal(input_tokens_mean_same);
    }
    assert(steps_ok(d, l, t)) by {
        reveal(steps_ok);
        assert forall|s: StepId| s.0 < d.steps.len() implies #[trigger] step_ok(d, l, t, s) by {
            assert(s == s0 || s == s1 || s == s2 || s == s3);
            reveal(step_ok);
            reveal(step_parents_ok);
            reveal(q_parents_ok);
            reveal(known_input_tokens_ok);
        }
    }
}

} // verus!
