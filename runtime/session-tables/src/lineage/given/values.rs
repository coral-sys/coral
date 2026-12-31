//! **What a run holds of the values, in the run cut to its first steps and by what the host knows**
//! ([`Lineage::lemma_values_below`]): which step holds which value, and whose input tokens read it,
//! is the same in both records.
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, dead_code))]
#[cfg(verus_keep_ghost)]
use super::super::requests::map::{aux_inputs_keyed, table_keyed, values_held};
#[cfg(verus_keep_ghost)]
use super::super::requests::step_graph::{step_ok, steps_ok};
use super::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::optimized_graph;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{is_pad, ValueId};
use vstd::prelude::*;

verus! {

impl Lineage {
    /// **The run `w2`, which is `w` cut to its first `n` steps, holds the values that the host
    /// knows of.** No token was learned, so what the host knows is what the steps were given.
    pub proof fn lemma_values_below(&self, w: Served, w2: Served, l: LinksV, n: nat)
        requires
            self.inv() && w.r.step_graph.steps.is_prefix_of(self.step_graph().steps) && n
                <= w.r.step_graph.steps.len(),
            self.learned() == Set::<StepId>::empty(),
            values_held(w, l, record_below(self.requests(), w.r.step_graph.steps.len())),
            w2.d == w.d && w2.sem == w.sem && w2.r.step_graph.steps == w.r.step_graph.steps.take(
                n as int,
            ),
            same_below(w.r, w2.r, n),
        ensures
            values_held(w2, l, record_below(self.known_requests(), n)),
    {
        let (m, a, b) = (
            w.r.step_graph.steps.len(),
            record_below(self.requests(), w.r.step_graph.steps.len()),
            record_below(self.known_requests(), n),
        );
        self.lemma_given();
        self.lemma_known_lines();
        reveal(values_held);
        reveal(same_below);
        assert forall|s: StepId| s.0 < n implies #[trigger] line(b.steps, s).value == line(
            a.steps,
            s,
        ).value && line(b.steps, s).token == line(a.steps, s).token && line(b.steps, s).fed == line(
            a.steps,
            s,
        ).fed && is_pad(optimized_graph(w2.d), w2.r.step_graph, s) == is_pad(
            optimized_graph(w.d),
            w.r.step_graph,
            s,
        ) by {
            assert(line_like(
                line(self.requests().steps, s),
                line(self.known_requests().steps, s),
                false,
            ));
            assert(w2.r.step_graph.steps[s.0 as int] == w.r.step_graph.steps[s.0 as int]);
        }
        assert forall|s: StepId| s.0 < b.steps.len() implies ((#[trigger] line(
            b.steps,
            s,
        )).value matches Some(v) ==> v.kind < l.aux_input_kinds.len() && v.data.shape
            == l.aux_input_kinds[v.kind as int].shape && ({
            let id = ValueId { step: s, node: l.aux_input_kinds[v.kind as int].leaf };
            w2.r.ingress.contains_key(id) && v.data.meaning(w2.sem.codecs) == Some(w2.r.ingress[id])
                && !is_pad(optimized_graph(w2.d), w2.r.step_graph, s)
        })) by {
            assert(line(b.steps, s).value == line(a.steps, s).value);
        }
        if l.aux_input_kinds.len() > 0 {
            assert forall|s: StepId|
                s.0 < b.steps.len() && (#[trigger] line(b.steps, s)).token is Some && !line(
                    b.steps,
                    s,
                ).fed implies !is_pad(optimized_graph(w2.d), w2.r.step_graph, s) by {
                assert(line(b.steps, s).value == line(a.steps, s).value);
                assert(line(a.steps, s).token is Some);
            }
        }
    }

    /// A step that holds an input token is of a stage that takes one in.
    pub proof fn lemma_row_stage(&self, s: StepId)
        requires
            self.inv() && s.0 < self.step_graph().steps.len() && line(
                self.requests().steps,
                s,
            ).token is Some,
        ensures
            chain_stage_ok(self.step_graph(), schema_links(self.schema()), s),
    {
        let l = schema_links(self.schema());
        self.lemma_kept();
        self.lemma_given();
        self.lemma_known_lines();
        reveal(steps_ok);
        assert(step_ok(self.seen(), l, self.known_requests(), s));
        reveal(step_ok);
        assert(line_like(
            line(self.requests().steps, s),
            line(self.known_requests().steps, s),
            self.learned().contains(s),
        ));
        assert(self.seen().steps[s.0 as int].stage == self.step_graph().steps[s.0 as int].stage);
    }

    /// The keys of a request's input tokens say the same in the cut record.
    pub proof fn lemma_table_below(&self, w: Served, l: LinksV, n: nat)
        requires
            self.inv(),
            forall|q: ReqId| #[trigger]
                w.m.contains_key(q) ==> self.requests().reqs.contains_key(q) && aux_inputs_keyed(
                    l,
                    self.requests().reqs[q],
                ),
        ensures
            table_keyed(w, l, record_below(self.known_requests(), n)),
    {
        self.lemma_given();
        reveal(table_keyed);
        assert forall|q: ReqId| #[trigger] w.m.contains_key(q) implies aux_inputs_keyed(
            l,
            record_below(self.known_requests(), n).reqs[q],
        ) by {
            lemma_request_below(self.known_requests(), n, q);
            lemma_keyed_line(
                l,
                self.requests().reqs[q],
                record_below(self.known_requests(), n).reqs[q],
            );
        }
    }
}

/// The keys of a request speak only of its input, its input tokens and its auxiliary inputs.
proof fn lemma_keyed_line(l: LinksV, a: ReqLine, b: ReqLine)
    requires
        aux_inputs_keyed(l, a) && b.input == a.input && b.tokens == a.tokens && b.aux_inputs
            == a.aux_inputs,
    ensures
        aux_inputs_keyed(l, b),
{
    reveal(aux_inputs_keyed);
}

} // verus!
