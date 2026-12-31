//! **One round with three proposed tokens, two of them accepted**: what `seen_run` makes of any
//! such round (`lemma_round_seen`), and one made-up run that is such a round (`lemma_made_round`),
//! so that the first says something.
//!
//! | Step | Takes in on the GPU | Holds in the seen run | Its own word |
//! |---|---|---|---|
//! | 0, before the round | | | 10; proposed tokens 11, 12, 99 |
//! | 1 | the word of step 0 | 10 | 11 |
//! | 2 | proposed token 1 | 11 | 12 |
//! | 3 | proposed token 2 | 12 | 13 |
//! | 4 | proposed token 3, which is rejected | 99 | |
//! | 5, of a second request | | | |
//!
//! Steps 1 to 3 count. Step 5 stands on step 3 and shares its page; nobody stands on step 4.
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use crate::execution::run::read_back::*;
#[cfg(verus_keep_ghost)]
use crate::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// The edges of the example: the request's history, the token of the step before, and the three
/// proposed tokens.
pub enum RoundEdge {
    /// The request's history.
    History,
    /// The word that the step before gave.
    Word,
    /// Its first proposed token.
    Proposed1,
    /// Its second proposed token.
    Proposed2,
    /// Its third proposed token.
    Proposed3,
}

/// A round of four steps on the GPU, behind step `p`: `p + 1` takes `p`'s token, `p + 2`, `p + 3`
/// and `p + 4` take its three proposed tokens. Each reads the cells of the steps before it. Two of
/// them are accepted, so `p + 1`, `p + 2` and `p + 3` count. A second request's step `q` stands on
/// `p + 3` and shares its page.
#[verifier::opaque]
pub open spec fn round_of_three(
    r: Run,
    a: TokenSources,
    rd: Seq<Emission>,
    edge: spec_fn(RoundEdge) -> EdgeId,
    p: StepId,
    q: StepId,
) -> bool {
    let at = |n: int| StepId((p.0 + n) as nat);
    &&& a.feeds.len() == 4 && a.feeds[0].edge == edge(RoundEdge::Word) && a.feeds[1].edge == edge(
        RoundEdge::Proposed1,
    ) && a.feeds[2].edge == edge(RoundEdge::Proposed2) && a.feeds[3].edge == edge(
        RoundEdge::Proposed3,
    )
    &&& one_feed(r.step_graph, a) && leaf_filled(r, a) && !is_feed(a, edge(RoundEdge::History))
    &&& forall|i: int|
        0 <= i < 4 ==> #[trigger] fed_by(r.step_graph, a, at(i + 1), i) == Some(
            ValueId { step: p, node: a.feeds[i].output },
        )
    &&& forall|i: int|
        0 <= i < 4 ==> word_out(
            rd,
            a,
            ValueId { step: p, node: (#[trigger] a.feeds[i]).output },
        ) is Some
    &&& forall|i: int|
        0 <= i < 4 ==> parent(r.step_graph, #[trigger] at(i + 1), edge(RoundEdge::History)) == Some(
            at(i),
        )
    // Two proposed tokens are the ones that the steps before them gave; the third is not.
    &&& forall|i: int|
        1 <= i < 3 ==> word_out(rd, a, ValueId { step: p, node: (#[trigger] a.feeds[i]).output })
            == word_out(rd, a, ValueId { step: at(i), node: a.feeds[0].output })
    &&& word_out(rd, a, ValueId { step: p, node: a.feeds[3].output }) != word_out(
        rd,
        a,
        ValueId { step: at(3), node: a.feeds[0].output },
    )
    &&& parent(r.step_graph, q, edge(RoundEdge::History)) == Some(at(3))
}

/// **What the claim says of the example.** No step of the round has a feed edge in the seen run,
/// and each has its word in its leaf: so a second request's prompt may hold `p + 1` to `p + 3`
/// (`took_input_tokens` asks for no parent on a feed edge). The history stands as it was; the step
/// of the rejected proposed token is there too, with the token that it took.
pub proof fn lemma_round_seen(
    r: Run,
    a: TokenSources,
    rd: Seq<Emission>,
    edge: spec_fn(RoundEdge) -> EdgeId,
    p: StepId,
    q: StepId,
)
    requires
        round_of_three(r, a, rd, edge, p, q),
    ensures
        ({
            let z = seen_run(r, a, rd);
            &&& forall|i: int, j: int|
                1 <= i <= 4 && 0 <= j < 4 ==> #[trigger] fed_by(
                    z.step_graph,
                    a,
                    StepId((p.0 + i) as nat),
                    j,
                ) is None
            &&& forall|i: int|
                0 <= i < 4 ==> z.ingress.contains_key(
                    ValueId { step: StepId((p.0 + i + 1) as nat), node: a.leaf },
                ) && z.ingress[ValueId { step: StepId((p.0 + i + 1) as nat), node: a.leaf }]
                    == word_out(rd, a, ValueId { step: p, node: (#[trigger] a.feeds[i]).output })->0
            &&& forall|i: int|
                0 <= i < 4 ==> #[trigger] parent(
                    z.step_graph,
                    StepId((p.0 + i + 1) as nat),
                    edge(RoundEdge::History),
                ) == Some(StepId((p.0 + i) as nat))
            &&& parent(z.step_graph, q, edge(RoundEdge::History)) == Some(StepId((p.0 + 3) as nat))
        }),
{
    reveal(round_of_three);
    reveal(is_feed);
    let z = seen_run(r, a, rd);
    let at = |n: int| StepId((p.0 + n) as nat);
    lemma_seen_rest(r, a, rd);
    lemma_seen_parent(r, a, rd, q, edge(RoundEdge::History));
    assert forall|i: int| 0 <= i < 4 implies {
        let s = StepId((p.0 + i + 1) as nat);
        &&& forall|j: int| 0 <= j < 4 ==> #[trigger] fed_by(z.step_graph, a, s, j) is None
        &&& z.ingress.contains_key(ValueId { step: s, node: a.leaf })
        &&& z.ingress[ValueId { step: s, node: a.leaf }] == word_out(
            rd,
            a,
            ValueId { step: p, node: (#[trigger] a.feeds[i]).output },
        )->0
        &&& parent(z.step_graph, s, edge(RoundEdge::History)) == Some(StepId((p.0 + i) as nat))
    } by {
        let s = StepId((p.0 + i + 1) as nat);
        assert(at(i + 1) == s && at(i) == StepId((p.0 + i) as nat));
        assert(fed_by(r.step_graph, a, at(i + 1), i) is Some);
        assert(fed_by(r.step_graph, a, s, i) == Some(ValueId { step: p, node: a.feeds[i].output }));
        lemma_fed_word(r, a, rd, s, i);
        lemma_seen_word(r, a, rd, s);
        lemma_seen_parent(r, a, rd, s, edge(RoundEdge::History));
    }
    assert forall|i: int| 0 <= i < 4 implies #[trigger] parent(
        z.step_graph,
        StepId((p.0 + i + 1) as nat),
        edge(RoundEdge::History),
    ) == Some(StepId((p.0 + i) as nat)) by {
        let f = a.feeds[i];
    }
    assert forall|i: int, j: int| 1 <= i <= 4 && 0 <= j < 4 implies #[trigger] fed_by(
        z.step_graph,
        a,
        StepId((p.0 + i) as nat),
        j,
    ) is None by {
        let f = a.feeds[i - 1];
        assert(StepId((p.0 + (i - 1) + 1) as nat) == StepId((p.0 + i) as nat));
    }
}

// ---------------------------------------------------------------- A made-up round
/// Node `n` of the made-up graph: 0 is the leaf, 1 the token, 2 to 4 the proposed tokens, 5 the
/// join, with a copy on each GPU.
spec fn node(n: nat) -> GraphNodeId {
    GraphNodeId { base: n, sub: 0 }
}

/// Edge 0 is the history; feed `i` is edge `i + 1`.
spec fn made_edge() -> spec_fn(RoundEdge) -> EdgeId {
    |e: RoundEdge|
        match e {
            RoundEdge::History => EdgeId(0),
            RoundEdge::Word => EdgeId(1),
            RoundEdge::Proposed1 => EdgeId(2),
            RoundEdge::Proposed2 => EdgeId(3),
            RoundEdge::Proposed3 => EdgeId(4),
        }
}

/// Four feeds, and a rule that keeps every word.
spec fn made_words() -> TokenSources {
    TokenSources {
        feeds: Seq::new(
            4,
            |i: int| WordFeed { edge: EdgeId((i + 1) as nat), output: node((i + 1) as nat) },
        ),
        leaf: node(0),
        joins: ISet::new(|n: GraphNodeId| n.base == 5),
        keeps: |t: Tensor| true,
    }
}

/// Step `s`: 1 to 4 are the round, each after the step before it and fed by step 0; 5 is the second
/// request's, after step 3.
spec fn made_step(s: int) -> Step {
    let none = IMap::<EdgeId, StepId>::empty();
    Step {
        stage: StageId(0),
        parents: if 1 <= s <= 4 {
            none.insert(EdgeId(0), StepId((s - 1) as nat)).insert(EdgeId(s as nat), StepId(0))
        } else if s == 5 {
            none.insert(EdgeId(0), StepId(3))
        } else {
            none
        },
        last: StepId(s as nat),
    }
}

/// The run: the step graph, and a placeholder in each leaf.
spec fn made_run() -> Run {
    Run {
        step_graph: StepGraph { steps: Seq::new(6, |s: int| made_step(s)), group: EdgeId(0) },
        ingress: IMap::new(|v: ValueId| v.node == node(0), |v: ValueId| seq![0real]),
        ..arbitrary()
    }
}

/// The host read the word `x` as node `n` of step `s`.
spec fn made_read(s: nat, n: nat, x: real) -> Emission {
    Emission {
        value: ValueId { step: StepId(s), node: node(n) },
        out: seq![x],
        invocation: 0,
        via: 0,
        read: arbitrary(),
    }
}

/// What the host read: the token and the proposed tokens of step 0, and the tokens of steps 1 to 3.
spec fn made_reads() -> Seq<Emission> {
    seq![
        made_read(0, 1, 10real),
        made_read(0, 2, 11real),
        made_read(0, 3, 12real),
        made_read(0, 4, 99real),
        made_read(1, 1, 11real),
        made_read(2, 1, 12real),
        made_read(3, 1, 13real),
    ]
}

/// No value was read twice, so the word of a value is the one read of it.
proof fn lemma_made_word(k: int)
    requires
        0 <= k < 7,
    ensures
        word_out(made_reads(), made_words(), made_reads()[k].value) == Some(made_reads()[k].out),
{
    let (rd, a, id) = (made_reads(), made_words(), made_reads()[k].value);
    lemma_read_is_out(rd, a, id, k);
    let x = lemma_word_out(rd, a, id);
    assert(rd[x].value == id);
    assert(x == k);
}

/// Which step takes a word over which feed.
proof fn lemma_made_feed(s: StepId, i: int)
    requires
        0 <= i < 4,
    ensures
        fed_by(made_run().step_graph, made_words(), s, i) == if s.0 == i + 1 {
            Some(ValueId { step: StepId(0), node: node((i + 1) as nat) })
        } else {
            None
        },
{
}

/// **There is such a round.** And in its seen run the four steps hold 10, 11, 12 and 99: the
/// rejected proposed token too, in a step that nobody goes on from.
pub proof fn lemma_made_round()
    ensures
        exists|
            r: Run,
            a: TokenSources,
            rd: Seq<Emission>,
            edge: spec_fn(RoundEdge) -> EdgeId,
            p: StepId,
            q: StepId,
        |
            {
                &&& #[trigger] round_of_three(r, a, rd, edge, p, q)
                &&& forall|s: int|
                    1 <= s <= 4 ==> #[trigger] seen_run(r, a, rd).ingress[ValueId {
                        step: StepId((p.0 + s) as nat),
                        node: a.leaf,
                    }] == seq![
                        if s == 4 {
                            99real
                        } else {
                            (9 + s) as real
                        },
                    ]
                &&& forall|s: StepId, e: EdgeId|
                    parent(r.step_graph, s, e) != Some(StepId((p.0 + 4) as nat))
            },
{
    let (r, a, rd, edge, p, q) = (
        made_run(),
        made_words(),
        made_reads(),
        made_edge(),
        StepId(0),
        StepId(5),
    );
    let at = |n: int| StepId((p.0 + n) as nat);
    assert(one_feed(r.step_graph, a)) by {
        reveal(one_feed);
        assert forall|s: StepId, i: int, j: int|
            0 <= i < a.feeds.len() && 0 <= j < a.feeds.len() && #[trigger] fed_by(
                r.step_graph,
                a,
                s,
                i,
            ) is Some && #[trigger] fed_by(r.step_graph, a, s, j) is Some implies i == j by {
            lemma_made_feed(s, i);
            lemma_made_feed(s, j);
        }
    }
    assert forall|i: int| 0 <= i < 4 implies #[trigger] fed_by(r.step_graph, a, at(i + 1), i)
        == Some(ValueId { step: p, node: a.feeds[i].output }) by {
        lemma_made_feed(at(i + 1), i);
    }
    assert forall|i: int| 0 <= i < 4 implies word_out(
        rd,
        a,
        ValueId { step: p, node: (#[trigger] a.feeds[i]).output },
    ) == Some(rd[i].out) by {
        lemma_made_word(i);
        assert(rd[i].value == ValueId { step: p, node: a.feeds[i].output });
    }
    assert forall|i: int| 1 <= i <= 3 implies word_out(
        rd,
        a,
        ValueId { step: #[trigger] at(i), node: a.feeds[0].output },
    ) == Some(rd[i + 3].out) by {
        lemma_made_word(i + 3);
        assert(rd[i + 3].value == ValueId { step: at(i), node: a.feeds[0].output });
    }
    assert(rd[3].out[0] != rd[6].out[0]);
    assert(leaf_filled(r, a)) by {
        reveal(leaf_filled);
    }
    assert(!is_feed(a, edge(RoundEdge::History))) by {
        reveal(is_feed);
        assert forall|i: int| 0 <= i < a.feeds.len() implies #[trigger] a.feeds[i].edge != edge(
            RoundEdge::History,
        ) by {}
    }
    assert(round_of_three(r, a, rd, edge, p, q)) by {
        reveal(round_of_three);
        assert(at(1) == StepId(1) && at(2) == StepId(2) && at(3) == StepId(3));
    }
    lemma_round_seen(r, a, rd, edge, p, q);
    assert forall|s: int| 1 <= s <= 4 implies #[trigger] seen_run(r, a, rd).ingress[ValueId {
        step: StepId((p.0 + s) as nat),
        node: a.leaf,
    }] == seq![
        if s == 4 {
            99real
        } else {
            (9 + s) as real
        },
    ] by {
        let i = s - 1;
        assert(StepId((p.0 + i + 1) as nat) == StepId((p.0 + s) as nat));
        assert(word_out(rd, a, ValueId { step: p, node: a.feeds[i].output }) == Some(rd[i].out));
    }
}

} // verus!
