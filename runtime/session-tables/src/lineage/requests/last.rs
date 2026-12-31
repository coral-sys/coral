//! **A request's last input step stands at the place of its last input token**: its input chain has
//! one step for each input token.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo erases what reads them"
    )
)]
#[cfg(verus_keep_ghost)]
use super::values::*;
use super::*;
#[cfg(verus_keep_ghost)]
use crate::lineage::valued::*;
use crate::lineage::*;
use vstd::prelude::*;

verus! {

impl Lineage {
    /// The chain that ends at the last input step of request `q` has one step for each token of its
    /// input.
    pub proof fn lemma_input_chain(&self, lk: LinksV, q: ReqId)
        requires
            self.inv(),
            schema_links(self.schema()) == step_graph_links(lk),
            self.requests().reqs.contains_key(q) && self.requests().reqs[q].last is Some,
        ensures
            ({
                let (t, d) = (self.requests(), self.step_graph());
                let x = t.reqs[q].last->0;
                x.0 < d.steps.len() && edge_chain(d, lk.input_edge, x).len() == input_tokens(
                    t.reqs[q].input,
                ).len()
            }),
    {
        let (d, t) = (self.step_graph(), self.known_requests());
        let x = t.reqs[q].last->0;
        self.lemma_known_lines();
        self.lemma_given();
        self.lemma_input_edge_at();
        lemma_step_graph_links(lk);
        assert(req_ok(t, q)) by {
            reveal(requests_ok);
        }
        assert(line_ok(t.steps, d, lk.input_edge, x)) by {
            reveal(requests_ok);
        }
        reveal(line_ok);
        reveal(held);
        assert(edge_chain(d, lk.input_edge, x).len() == t.reqs[q].tokens.len());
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
