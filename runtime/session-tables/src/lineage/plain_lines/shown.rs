//! The proofs of `plain_lines`: a link writes lines without a value, one after the other; and the
//! load step is of no kind's stage, where each step that holds a value is.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo erases what reads them"
    )
)]
use super::*;
#[cfg(verus_keep_ghost)]
use crate::lineage::requests::values::{holds_alone, values_linked, values_right};

verus! {

/// One link keeps the lines that were there, and the ones that it adds hold no value.
proof fn lemma_one_plain(m: Lineage, c: Lineage, l: StepsToLink, o: Seq<StepHandle>)
    requires
        m.inv(),
        c.linked(m, l, o),
    ensures
        m.requests().steps.is_prefix_of(c.requests().steps),
        forall|x: StepId|
            m.requests().steps.len() <= x.0 < c.requests().steps.len() ==> (#[trigger] line(
                c.requests().steps,
                x,
            )).value is None,
{
    let (n, t, news) = (m.known_requests().steps.len(), m.record_after(l), m.news(l));
    let (a, b) = (m.requests().steps, c.requests().steps);
    m.lemma_given();
    lemma_push_all_lines(
        m.known_requests(),
        m.step_graph_after(l),
        input_edge(m.schema())->0,
        news,
    );
    assert(b == a + t.steps.subrange(n as int, t.steps.len() as int));
    assert(a =~= b.subrange(0, a.len() as int));
    assert forall|x: StepId| a.len() <= x.0 < b.len() implies (#[trigger] line(
        b,
        x,
    )).value is None by {
        let j = x.0 - n;
        assert(b[x.0 as int] == t.steps[n + j]);
        assert(t.steps[n + j].value == news[j].value);
    }
}

/// The first `k` links.
proof fn lemma_first_plain(
    ls: Seq<Lineage>,
    a: Lineage,
    links: Seq<StepsToLink>,
    b: Lineage,
    o: Ragged<StepHandle>,
    k: int,
)
    requires
        linked_through(ls, a, links, b, o),
        0 <= k <= links.len(),
    ensures
        a.requests().steps.len() <= ls[k].requests().steps.len(),
        forall|x: StepId|
            a.requests().steps.len() <= x.0 < ls[k].requests().steps.len() ==> (#[trigger] line(
                ls[k].requests().steps,
                x,
            )).value is None,
    decreases k,
{
    reveal(linked_through);
    if k > 0 {
        lemma_first_plain(ls, a, links, b, o, k - 1);
        let (m, c) = (ls[k - 1], ls[k]);
        assert(m.inv() && ls[k - 1 + 1].linked(m, links[k - 1], o@[k - 1]));
        lemma_one_plain(m, c, links[k - 1], o@[k - 1]);
        assert forall|x: StepId|
            a.requests().steps.len() <= x.0 < c.requests().steps.len() implies (#[trigger] line(
            c.requests().steps,
            x,
        )).value is None by {
            if x.0 < m.requests().steps.len() {
                assert(line(c.requests().steps, x) == line(m.requests().steps, x));
            }
        }
    }
}

/// See `lemma_linked_plain`.
pub(super) proof fn lemma_linked_shown(
    a: Lineage,
    links: Seq<StepsToLink>,
    b: Lineage,
    o: Ragged<StepHandle>,
)
    requires
        linked_in_turn(a, links, b, o),
    ensures
        forall|x: StepId|
            a.requests().steps.len() <= x.0 < b.requests().steps.len() ==> (#[trigger] line(
                b.requests().steps,
                x,
            )).value is None,
{
    reveal(linked_in_turn);
    let ls = choose|ls: Seq<Lineage>| #[trigger] linked_through(ls, a, links, b, o);
    lemma_first_plain(ls, a, links, b, o, links.len() as int);
    reveal(linked_through);
}

/// See `lemma_load_plain`.
pub(super) proof fn lemma_load_shown(s: Lineage)
    requires
        s.inv(),
    ensures
        s.requests().steps.len() > 0 && line(s.requests().steps, StepId(0)).value is None,
{
    let (g, d, t, x) = (s.schema(), s.step_graph(), s.known_requests(), StepId(0));
    s.lemma_kept();
    s.lemma_given();
    s.lemma_load(x);
    s.lemma_values();
    if let Some(v) = line(t.steps, x).value {
        assert(holds_alone(d, schema_links(g), t, x, v)) by {
            reveal(values_right);
            reveal(values_linked);
        }
        reveal(holds_alone);
        reveal(schema_links);
        reveal(valued::value_edges_ok);
        assert(valued::kind_apart(g, g.values@[v.kind as int]));
        assert(schema_links(g).values[v.kind as int] == g.values@[v.kind as int].link());
    }
    assert(line(s.requests().steps, x).value == line(t.steps, x).value);
}

} // verus!
