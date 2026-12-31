//! **Which steps hold no auxiliary input of a request**: those that a link adds, and the load step.
//! A call that makes links uses it to show that its new steps hold no values
//! (`steps_took::values_meant`).
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo erases what reads them"
    )
)]
#[cfg(verus_keep_ghost)]
use super::*;
#[cfg(verus_keep_ghost)]
use coral_collections::ragged::Ragged;
use vstd::prelude::*;

mod shown;

verus! {

/// The steps of links hold no value.
pub proof fn lemma_linked_plain(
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
    shown::lemma_linked_shown(a, links, b, o);
}

/// The load step holds no value.
pub proof fn lemma_load_plain(s: Lineage)
    requires
        s.inv(),
    ensures
        s.requests().steps.len() > 0 && line(s.requests().steps, StepId(0)).value is None,
{
    shown::lemma_load_shown(s);
}

/// **A step that holds a value is of its kind's stage**, and the kind is one of the rule's. `l`:
/// the links of the rule whose graph the lineage has.
pub proof fn lemma_value_stage(s: Lineage, l: LinksV, x: StepId)
    requires
        s.inv() && schema_links(s.schema()) == step_graph_links(l),
        x.0 < s.step_graph().steps.len(),
        line(s.requests().steps, x).value is Some,
    ensures
        ({
            let k = (line(s.requests().steps, x).value->0).kind;
            k < l.aux_input_kinds.len() && s.step_graph().steps[x.0 as int].stage
                == l.aux_input_kinds[k as int].stage
        }),
{
    s.lemma_lines();
    s.lemma_given();
    // What the step was given holds the same value as what the host knows of it.
    assert(line(s.known_requests().steps, x).value == line(s.requests().steps, x).value);
    s.lemma_values();
    lemma_step_graph_links(l);
    lemma_values_at(s.step_graph(), step_graph_links(l), s.known_requests(), x);
    reveal(holds_alone);
    let k = (line(s.requests().steps, x).value->0).kind;
    assert(keys::value_links(l)[k as int].stage == l.aux_input_kinds[k as int].stage);
}

/// **A step that took in no input token of a client, and the last input step of a request, reads no
/// auxiliary input of a request**: it has no parent on the edge of any kind. This covers every step
/// that gives an output.
pub proof fn lemma_no_value_read(s: Lineage, l: LinksV, x: StepId)
    requires
        s.inv() && schema_links(s.schema()) == step_graph_links(l),
        x.0 < s.step_graph().steps.len(),
        ({
            let ln = line(s.requests().steps, x);
            ln.is_client() ==> s.requests().reqs.contains_key(ln.req->0)
                && s.requests().reqs[ln.req->0].last == Some(x)
        }),
        line(s.requests().steps, x).req is Some,
    ensures
        forall|k: int|
            0 <= k < l.aux_input_kinds.len() ==> parent(
                s.step_graph(),
                x,
                (#[trigger] l.aux_input_kinds[k]).edge,
            ) is None,
{
    s.lemma_lines();
    s.lemma_given();
    s.lemma_values();
    s.lemma_input_edge_at();
    lemma_step_graph_links(l);
    record::lemma_record_reqs_ok(s.slots@, s.known_requests(), s.step_graph(), s.schema());
    assert forall|k: int| 0 <= k < l.aux_input_kinds.len() implies parent(
        s.step_graph(),
        x,
        (#[trigger] l.aux_input_kinds[k]).edge,
    ) is None by {
        lemma_reads_no_kind(s.step_graph(), step_graph_links(l), s.known_requests(), x, k);
        assert(keys::value_links(l)[k].edge == l.aux_input_kinds[k].edge);
    }
}

} // verus!
