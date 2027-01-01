//! **What the session keeps of the tokens that its steps took on the device**
//! (`learned_was_read`), and the run as the session knows it by them (`known_run`).
//!
//! The host reads such a token one record later. The session then learns it for the steps that it
//! goes on from, and for no other: a pick that is no token, such as -1, ends its request, and the
//! step that took it is on nobody's input. So the session knows less than the claim reads, in which
//! every output that came back counts (`seen_run`). What it knows is read right
//! (`lemma_known_run`), and what is left to read comes on top (`lemma_rest_read`).
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo erases what reads them"
    )
)]
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{
    keys::value_links, lemma_seen, lemma_step_graph_links, line, requests::values::held_step_input,
    schema_links, seen_step_graph, step_graph_links, Lineage,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::Deployment;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{Emission, Run};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::CodecEnv;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{parent, EdgeId, StepGraph, StepId, ValueId};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::links::LinksV;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{feed_parent, input_value, takes_input_token};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::seen::{
    fed_by, is_feed, leaf_seen, seen_run, step_seen, word_at, word_over, word_read, TokenSources,
};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::every_word;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::read_back::{lemma_seen_leaf, lemma_seen_rest, lemma_word_feed};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::seen::joins::{leaf_filled};
use vstd::prelude::*;

verus! {

/// **Whatever the session learned was read, and is that very token**: a step that learned its token
/// took it on the device, and `rd` has it among what was read. It stays so when more is read, since
/// no output is written down twice; so only learning a token has to show it.
#[verifier::opaque]
pub open spec fn learned_was_read(
    s: Lineage,
    r: Run,
    a: TokenSources,
    rd: Seq<Emission>,
    cx: CodecEnv,
) -> bool {
    forall|x: StepId|
        x.0 < r.step_graph.steps.len() && #[trigger] s.learned().contains(x) ==> word_read(
            r,
            a,
            rd,
            x,
        ) is Some && (line(s.known_requests().steps, x).token matches Some(t) && t.meaning(cx)
            == word_read(r, a, rd, x))
}

/// Control: a session that learned a token which nobody has read is refused.
proof fn lemma_unread_refused(
    s: Lineage,
    r: Run,
    a: TokenSources,
    rd: Seq<Emission>,
    cx: CodecEnv,
    x: StepId,
)
    requires
        x.0 < r.step_graph.steps.len() && s.learned().contains(x) && word_read(r, a, rd, x) is None,
    ensures
        !learned_was_read(s, r, a, rd, cx),
{
    reveal(learned_was_read);
}

/// Control: so is one that learned another token than the one read, such as that of another
/// request.
proof fn lemma_other_token_refused(
    s: Lineage,
    r: Run,
    a: TokenSources,
    rd: Seq<Emission>,
    cx: CodecEnv,
    x: StepId,
)
    requires
        x.0 < r.step_graph.steps.len() && s.learned().contains(x),
        line(s.known_requests().steps, x).token matches Some(t) ==> t.meaning(cx) != word_read(
            r,
            a,
            rd,
            x,
        ),
    ensures
        !learned_was_read(s, r, a, rd, cx),
{
    reveal(learned_was_read);
}

/// **The run as the session knows it**: a step whose token it learned has no feed edge and holds
/// the token, as in the run that the claim reads. Any other step is as it was, also if its token
/// came back.
#[verifier::opaque]
pub open spec fn known_run(s: Lineage, r: Run, a: TokenSources, rd: Seq<Emission>) -> Run {
    Run {
        step_graph: StepGraph {
            steps: Seq::new(
                r.step_graph.steps.len(),
                |i: int|
                    if s.learned().contains(StepId(i as nat)) {
                        step_seen(r, a, rd, i)
                    } else {
                        r.step_graph.steps[i]
                    },
            ),
            ..r.step_graph
        },
        ingress: IMap::new(
            |v: ValueId| r.ingress.contains_key(v),
            |v: ValueId|
                if s.learned().contains(v.step) {
                    leaf_seen(r, a, rd, v)
                } else {
                    r.ingress[v]
                },
        ),
        ..r
    }
}

/// What the known run shares with the run, and where the two differ: the feed parents and the input
/// leaves of the steps that learned their token.
pub proof fn lemma_known_parts(s: Lineage, r: Run, a: TokenSources, rd: Seq<Emission>)
    ensures
        ({
            let (z, d, y) = (
                known_run(s, r, a, rd),
                r.step_graph,
                known_run(s, r, a, rd).step_graph,
            );
            &&& z == (Run { step_graph: z.step_graph, ingress: z.ingress, ..r })
            &&& y.steps.len() == d.steps.len() && y.group == d.group
            &&& forall|i: int|
                0 <= i < d.steps.len() ==> (#[trigger] y.steps[i]).stage == d.steps[i].stage
                    && y.steps[i].last == d.steps[i].last
            &&& forall|x: StepId, e: EdgeId| #[trigger]
                parent(y, x, e) == if is_feed(a, e) && s.learned().contains(x) && word_read(
                    r,
                    a,
                    rd,
                    x,
                ) is Some {
                    None
                } else {
                    parent(d, x, e)
                }
            &&& forall|v: ValueId| #[trigger] z.ingress.contains_key(v) == r.ingress.contains_key(v)
            &&& forall|v: ValueId|
                r.ingress.contains_key(v) ==> #[trigger] z.ingress[v] == if v.node == a.leaf
                    && s.learned().contains(v.step) && word_read(r, a, rd, v.step) is Some {
                    word_read(r, a, rd, v.step)->0
                } else {
                    r.ingress[v]
                }
        }),
{
    reveal(known_run);
    let (y, d) = (known_run(s, r, a, rd).step_graph, r.step_graph);
    assert forall|x: StepId, e: EdgeId| #[trigger]
        parent(y, x, e) == if is_feed(a, e) && s.learned().contains(x) && word_read(
            r,
            a,
            rd,
            x,
        ) is Some {
            None
        } else {
            parent(d, x, e)
        } by {
        if x.0 < d.steps.len() {
            assert(StepId(x.0 as int as nat) == x);
            assert(y.steps[x.0 as int] == if s.learned().contains(x) {
                step_seen(r, a, rd, x.0 as int)
            } else {
                d.steps[x.0 as int]
            });
        }
    }
}

/// **The session knows this run** (`Lineage::knows_run`), if whatever it learned was read.
pub proof fn lemma_known_run(s: &Lineage, r: Run, d: Deployment, l: LinksV, cx: CodecEnv)
    requires
        s.inv() && schema_links(s.schema()) == step_graph_links(l) && l.feed is Some,
        r.step_graph.steps.is_prefix_of(s.step_graph().steps),
        learned_was_read(*s, r, word_at(d, l, every_word()), r.emitted, cx),
        // Where a step took its token on the device, its input leaf has a value to put the word in.
        leaf_filled(r, word_at(d, l, every_word())),
    ensures
        s.knows_run(r, known_run(*s, r, word_at(d, l, every_word()), r.emitted), l, cx),
{
    let (a, rd, n) = (word_at(d, l, every_word()), r.emitted, r.step_graph.steps.len());
    let (z, gl, e) = (known_run(*s, r, a, rd), schema_links(s.schema()), l.feed->0.edge);
    lemma_known_parts(*s, r, a, rd);
    lemma_step_graph_links(l);
    lemma_seen(s.step_graph(), gl, s.learned());
    reveal(learned_was_read);
    assert(gl.feed == Some(e) && a.feeds.len() == 1 && a.feeds[0].edge == e);
    assert forall|x: EdgeId| #[trigger] is_feed(a, x) == (x == e) by {
        reveal(is_feed);
        assert(a.feeds[0].edge == e);
    }
    assert(z.step_graph.steps.is_prefix_of(s.seen().steps)) by {
        assert forall|i: int| 0 <= i < n implies #[trigger] z.step_graph.steps[i]
            == s.seen().steps[i] by {
            let x = StepId(i as nat);
            let p = s.step_graph().steps[i];
            assert(r.step_graph.steps[i] == p) by {
                assert(r.step_graph.steps[i] == s.step_graph().steps.subrange(0, n as int)[i]);
            }
            reveal(known_run);
            reveal(seen_step_graph);
            if s.learned().contains(x) {
                assert(word_read(r, a, rd, x) is Some);
                assert(z.step_graph.steps[i] == step_seen(r, a, rd, i));
                assert(p.parents.remove_keys(ISet::new(|y: EdgeId| is_feed(a, y)))
                    =~= p.parents.remove(e));
            }
        }
        assert(z.step_graph.steps =~= s.seen().steps.subrange(0, n as int));
    }
    assert forall|x: StepId| x.0 < n implies #[trigger] s.knows_step_input(r, z, l, cx, x) by {
        let id = input_value(l, x);
        assert(id == (ValueId { step: x, node: a.leaf }));
        if s.learned().contains(x) {
            // Its line holds the token that the host read, as one that the engine fed.
            let i = lemma_word_feed(r, a, rd, x);
            assert(i == 0 && fed_by(r.step_graph, a, x, 0) is Some);
            assert(r.ingress.contains_key(id)) by {
                reveal(leaf_filled);
            }
            assert(parent(r.step_graph, x, e) is Some);
            assert(r.step_graph.steps[x.0 as int] == s.step_graph().steps.subrange(
                0,
                n as int,
            )[x.0 as int]);
            assert(feed_parent(s.step_graph(), l, x) is Some);
            s.lemma_filler(x);
            assert(held_step_input(value_links(l), line(s.known_requests().steps, x)) == line(
                s.known_requests().steps,
                x,
            ).token->0);
        }
    }
    reveal(Lineage::knows_run);
}

/// A step that learned its token takes no word in the known run, and any other one the same as in
/// the run.
proof fn lemma_known_words(
    s: Lineage,
    r: Run,
    a: TokenSources,
    rd: Seq<Emission>,
    x: StepId,
    n: nat,
)
    requires
        n <= a.feeds.len(),
    ensures
        s.learned().contains(x) && word_read(r, a, rd, x) is Some ==> word_over(
            known_run(s, r, a, rd),
            a,
            rd,
            x,
            n,
        ) is None,
        !(s.learned().contains(x) && word_read(r, a, rd, x) is Some) ==> word_over(
            known_run(s, r, a, rd),
            a,
            rd,
            x,
            n,
        ) == word_over(r, a, rd, x, n),
    decreases n,
{
    lemma_known_parts(s, r, a, rd);
    if n > 0 {
        lemma_known_words(s, r, a, rd, x, (n - 1) as nat);
        let e = a.feeds[n - 1].edge;
        assert(is_feed(a, e)) by {
            reveal(is_feed);
        }
        assert(parent(known_run(s, r, a, rd).step_graph, x, e) is None || parent(
            known_run(s, r, a, rd).step_graph,
            x,
            e,
        ) == parent(r.step_graph, x, e));
    }
}

/// **To read the rest of the known run is to read the run**: the steps that the session did not
/// learn lose their feed edge and get their word, and those that it learned have it already.
pub proof fn lemma_rest_read(s: Lineage, r: Run, a: TokenSources, rd: Seq<Emission>)
    ensures
        seen_run(known_run(s, r, a, rd), a, rd) == seen_run(r, a, rd),
{
    let (z, x, y) = (
        known_run(s, r, a, rd),
        seen_run(known_run(s, r, a, rd), a, rd),
        seen_run(r, a, rd),
    );
    lemma_known_parts(s, r, a, rd);
    lemma_seen_rest(z, a, rd);
    lemma_seen_rest(r, a, rd);
    assert forall|t: StepId| #[trigger]
        word_read(z, a, rd, t) == if s.learned().contains(t) {
            None
        } else {
            word_read(r, a, rd, t)
        } by {
        reveal(word_read);
        lemma_known_words(s, r, a, rd, t, a.feeds.len());
    }
    assert(x.step_graph.steps =~= y.step_graph.steps) by {
        assert forall|i: int|
            0 <= i < r.step_graph.steps.len() implies #[trigger] x.step_graph.steps[i]
            == y.step_graph.steps[i] by {
            let t = StepId(i as nat);
            assert(word_read(z, a, rd, t) == if s.learned().contains(t) {
                None
            } else {
                word_read(r, a, rd, t)
            });
            assert(x.step_graph.steps[i] == step_seen(z, a, rd, i));
            assert(y.step_graph.steps[i] == step_seen(r, a, rd, i));
            reveal(known_run);
        }
    }
    assert(x.ingress =~= y.ingress) by {
        assert forall|v: ValueId| #[trigger] y.ingress.contains_key(v) implies x.ingress[v]
            == y.ingress[v] by {
            lemma_seen_leaf(z, a, rd, v);
            lemma_seen_leaf(r, a, rd, v);
            assert(word_read(z, a, rd, v.step) == if s.learned().contains(v.step) {
                None
            } else {
                word_read(r, a, rd, v.step)
            });
        }
        assert forall|v: ValueId| #[trigger]
            x.ingress.contains_key(v) == y.ingress.contains_key(v) by {
            lemma_seen_leaf(z, a, rd, v);
            lemma_seen_leaf(r, a, rd, v);
        }
    }
}

} // verus!
