//! **What the step of a value changes in the lineage**, for callers outside it
//! ([`Lineage::lemma_value_linked`]): one more step, of no request, which reads the load step
//! alone, and one unit that holds the value.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo erases what reads them"
    )
)]
use super::*;

verus! {

impl Lineage {
    /// **`new` is `old` with one more step, which holds `v` and leaves it in unit `unit`**
    /// (`value_linked`), field by field. No request gets another step or input token by it.
    pub proof fn lemma_value_linked(new: Lineage, old: Lineage, v: HeldValue, unit: nat)
        requires
            new.value_linked(old, v, unit),
        ensures
            new.name() == old.name() && new.number() == old.number() && new.schema()
                == old.schema(),
            new.next_req() == old.next_req() && new.learned() == old.learned() && new.names()
                == old.names() && new.ledger() == old.ledger(),
            // The step. The edge that the groups follow, and all else of the step graph, is as it
            // was.
            new.step_graph() == (StepGraph {
                steps: old.step_graph().steps.push(
                    Step {
                        stage: StageId(old.schema().values@[v.kind as int].stage as nat),
                        parents: IMap::empty().insert(
                            EdgeId(old.schema().load_edge as nat),
                            StepId(0),
                        ),
                        last: StepId(old.step_graph().steps.len()),
                    },
                ),
                ..old.step_graph()
            }),
            old.step_graph().steps.is_prefix_of(new.step_graph().steps),
            // The line of the step. The lines of the requests are as they were.
            new.requests().steps == old.requests().steps.push(old.value_line(v))
                && old.requests().steps.is_prefix_of(new.requests().steps),
            new.requests().reqs == old.requests().reqs,
            new.known_requests().steps == old.known_requests().steps.push(old.value_line(v))
                && new.known_requests().reqs == old.known_requests().reqs,
            new.all_steps_unchanged(old) && new.no_old_step_unclaimed(old),
            // The units.
            new.holder(v.kind, v.number) == Some(StepId(old.step_graph().steps.len())),
            new.step_in_unit() == old.step_in_unit().insert(
                (v.kind, unit),
                StepId(old.step_graph().steps.len()),
            ),
    {
        let (d, t) = (old.step_graph().steps, old.requests().steps);
        assert(d =~= new.step_graph().steps.subrange(0, d.len() as int));
        assert(t =~= new.requests().steps.subrange(0, t.len() as int));
    }
}

} // verus!
