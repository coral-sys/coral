//! **A step after its request's input has all of that input on its input chain**, where the first
//! output step takes in the last input token: the chain runs through the request's last input step,
//! at the place of the last input token. So a later run of a request's text goes through its own
//! first output step, and a step's place on the chain says how many tokens it has after the prompt.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo erases what reads them"
    )
)]
#[cfg(verus_keep_ghost)]
use super::step_graph::*;
#[cfg(verus_keep_ghost)]
use super::learned::lemma_chain_same;
#[cfg(verus_keep_ghost)]
use super::values::*;
use super::*;
#[cfg(verus_keep_ghost)]
use crate::lineage::seen::lemma_seen;
#[cfg(verus_keep_ghost)]
use crate::lineage::valued::*;
use crate::lineage::*;
use vstd::prelude::*;

verus! {

/// The input chain of step `s`, a step of a request that is no client step, goes through the
/// request's last input step, and up to there it has one step for each input token.
proof fn lemma_behind(d: StepGraph, l: StepGraphLinks, t: LineageLog, s: StepId)
    requires
        requests_ok(t, d, l.input_edge) && steps_ok(d, l, t),
        l.input_first && l.input_edge != l.load_edge,
        s.0 < d.steps.len() && line(t.steps, s).req is Some && !line(t.steps, s).is_client(),
    ensures
        ({
            let (q, c) = (line(t.steps, s).req->0, edge_chain(d, l.input_edge, s));
            let n = t.reqs[q].tokens.len() as int;
            &&& t.reqs.contains_key(q) && t.reqs[q].last is Some
            &&& 0 < n < c.len() && c[n - 1] == t.reqs[q].last->0
        }),
    decreases s.0,
{
    let (q, e) = (line(t.steps, s).req->0, l.input_edge);
    let c = edge_chain(d, e, s);
    assert(step_ok(d, l, t, s)) by {
        reveal(steps_ok);
    }
    reveal(step_ok);
    let p = parent(d, s, e)->0;
    assert(q_parent_ok(d, l, t, q, e, p)) by {
        reveal(q_parents_ok);
    }
    lemma_chain_step(d, e, s, p);
    let b = edge_chain(d, e, p);
    lemma_chain_rises(d, e, p);
    assert(c == b.push(s));
    if t.reqs[q].last == Some(p) {
        assert(req_ok(t, q) && line_ok(t.steps, d, e, p)) by {
            reveal(requests_ok);
        }
        reveal(line_ok);
        reveal(held);
        assert(b.len() == t.reqs[q].tokens.len());
    } else {
        lemma_behind(d, l, t, p);
        assert(c[t.reqs[q].tokens.len() - 1] == b[t.reqs[q].tokens.len() - 1]);
    }
}

impl Lineage {
    /// **The chain of a step after its request's input goes through the request's last input step,
    /// at the place of the last input token.**
    pub proof fn lemma_input_behind(&self, lk: LinksV, s: StepId)
        requires
            self.inv(),
            links_of(self.schema(), lk) && lk.input_first,
            s.0 < self.step_graph().steps.len(),
            line(self.requests().steps, s).req is Some && !line(
                self.requests().steps,
                s,
            ).is_client(),
        ensures
            ({
                let (t, c) = (self.requests(), edge_chain(self.step_graph(), lk.input_edge, s));
                let q = line(t.steps, s).req->0;
                let n = input_tokens(t.reqs[q].input).len() as int;
                &&& t.reqs.contains_key(q) && t.reqs[q].last is Some
                &&& 0 < n < c.len() && c[n - 1] == t.reqs[q].last->0
            }),
    {
        let (d, t, l) = (self.seen(), self.known_requests(), schema_links(self.schema()));
        self.lemma_known_lines();
        self.lemma_given();
        assert(line_like(
            line(self.requests().steps, s),
            line(t.steps, s),
            self.learned().contains(s),
        ));
        self.lemma_links_parts(lk);
        self.lemma_kept();
        self.lemma_seen_requests();
        lemma_seen(self.step_graph(), l, self.learned());
        lemma_step_graph_links(lk);
        lemma_behind(d, l, t, s);
        lemma_chain_same(self.step_graph(), d, l.input_edge, s);
        let q = line(t.steps, s).req->0;
        assert(reqs_keyed(self.schema().links(), t)) by {
            reveal(values_right);
            reveal(schema_links);
        }
        assert(input_tokens_keyed(
            self.schema().links(),
            t.reqs[q].input,
            t.reqs[q].tokens,
            t.reqs[q].aux_inputs,
        )) by {
            reveal(reqs_keyed);
        }
        reveal(input_tokens_mean_same);
    }
}

} // verus!
