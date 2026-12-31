//! What was proved of an output when it was made holds of every later run
//! (`lemma_readout_proved_later`): the run's engine fields only grow.
#[cfg(verus_keep_ghost)]
use super::candidates::{readout_proved, lemma_no_value_later, step_of, Readout, SeenOutputs};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::lemma_parents_known_prefix;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::step_rule::{
    lemma_emitted_extends, records_extend, requests_kept, run_extends, same_inputs, same_request,
};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::Served;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::ValueId;
use vstd::prelude::*;

verus! {

/// **What was proved of an output when it was made stays true** when the run grows and the requests
/// keep their steps. `readout_proved` reads the step graph, the records, the inputs, the emissions
/// and the requests, never memory or the trace.
pub(crate) proof fn lemma_readout_proved_later(v: SeenOutputs, w2: Served, x: Readout)
    requires
        readout_proved(v, x),
        w2.sem == v.served.sem,
        run_extends(v.served.r, w2.r),
        requests_kept(v.served.m, w2.m),
    ensures
        readout_proved(SeenOutputs { served: w2, links: v.links, schema: v.schema }, x),
{
    let (r, r2, s) = (v.served.r, w2.r, step_of(x));
    let id = ValueId { step: s, node: v.links.input_node };
    reveal(readout_proved);
    reveal(run_extends);
    reveal(records_extend);
    reveal(same_inputs);
    {
        reveal(requests_kept);
        assert(same_request(w2.m[x.note.req], v.served.m[x.note.req]));
    }
    assert(r2.step_graph.steps[s.0 as int] == r.step_graph.steps[s.0 as int]);
    lemma_parents_known_prefix(r.step_graph, r2.step_graph, v.schema, s, x.note.parents@);
    lemma_no_value_later(r.step_graph, r2.step_graph, v.links, s);
    assert(r.ingress.contains_key(id) == r2.ingress.contains_key(id));
    assert(r.engine_fed.contains(id) == r2.engine_fed.contains(id));
    assert(r2.invocations[x.invocation.0 as int].steps
        == r.invocations[x.invocation.0 as int].steps);
    lemma_emitted_extends(v.served.sem, r, r2, x.invocation.0 as nat, s, v.links.output, x.out@);
}

} // verus!
