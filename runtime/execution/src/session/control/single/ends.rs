//! The stages at the ends of a one-request record's input and output (`ends_staged`), from the one
//! link that the record runs.
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, dead_code))]
#[cfg(verus_keep_ghost)]
use super::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::links_of;
#[cfg(verus_keep_ghost)]
use crate::session::names::staged::ends_staged;
#[cfg(verus_keep_ghost)]
use crate::session::names::SubmittedAs;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::links::LinksV;
#[cfg(verus_keep_ghost)]
use coral_plan_units::window_stages::token_stage;
use vstd::prelude::*;

verus! {

/// **`ends_staged` holds of a record that runs link `l` alone** (`runs_one`), in the session
/// `step_graph_after` that the link gives: its input ends at a step that takes in a token, its own
/// step is an output step, and so is the step before.
pub proof fn lemma_single_ends(
    d: Lineage,
    d2: Lineage,
    l: StepsToLink,
    o: Seq<StepHandle>,
    lk: LinksV,
    buffer_part: u32,
)
    requires
        d.inv() && d2.inv(),
        shape_ok(d.schema(), l),
        d.live_ok(l),
        d.inputs_continue_request(l),
        d.parents_ok(l),
        d2.linked(d, l, o),
        links_of(d.schema(), lk),
        lk.input_stage == StageId(d.schema().rule.input_stage as nat),
        runs_one(d, l),
    ensures
        ends_staged(
            d2.step_graph(),
            lk,
            SubmittedAs::OneRequest { last_step: last_step_of_link(d, l), buffer_part },
        ),
{
    reveal(ends_staged);
    let x = last_step_of_link(d, l);
    let n = d.step_graph().steps.len();
    Lineage::lemma_linked_grows(d, d2, l, o);
    d.lemma_fits(l);
    if let LinkInputs::Input { root, lo, hi } = l.take {
        Lineage::lemma_input_steps(d, d2, l, o, lk);
        assert(x.input.last() == StepId((n + (hi - 1)) as nat));
        assert(token_stage(lk, d2.step_graph().steps[n + (hi - 1)].stage));
    } else {
        let u = l.parent(d.input_parent_index(l));
        d.lemma_live_parent(l, d.input_parent_index(l));
        d.lemma_chain_parents(u);
        d.lemma_step_in_run(u);
        let p = d.fact_of(u).step->Some_0;
        assert(d2.step_graph().steps[p.0 as int] == d.step_graph().steps[p.0 as int]);
        assert(d.ends_in_output(l));
        Lineage::lemma_output_end(d, d2, l, o, lk);
        d.lemma_output_before(l, lk, u);
        if let Some(s) = x.back {
            assert(d2.step_graph().steps[s.0 as int] == d.step_graph().steps[s.0 as int]);
        }
    }
}

} // verus!
