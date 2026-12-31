//! **What `outputs_in_writes` says of a unit that runs** (`lemma_unit_outputs_in_writes`): the
//! memories of the statement are those of the run, each event's own start and the memory after the
//! last event. That no index word of an output changes on the way is no new condition: the core
//! asks it of every unit that runs (`words_stable`).
#[cfg(verus_keep_ghost)]
use {
    super::{
        output_bytes_covered_by_writes, output_words_kept, outputs_in_writes, start_facts_hold,
    },
    coral_theorems::execution::kernel_contract::{
        chain_safe, lemma_agree_trans, lemma_chain_agree, outside_writes,
    },
    coral_spec::execution::plan_verifier::{args_ok, contract_of, Deployment},
    coral_spec::execution::kernel_contract::*,
    coral_spec::execution::memory::*,
};
use vstd::prelude::*;

verus! {

/// The memory that each event of a run starts in.
// verus-lint: allow(no-new-open-spec): one field of each event, for the statement below
pub open spec fn starts_of(ev: UnitEvent) -> Seq<Mem> {
    Seq::new(ev.events.len(), |j: int| ev.events[j].m0)
}

/// What no event writes is at each event's start what it is at the end.
proof fn lemma_start_end_agree(k: KernelContract, ev: UnitEvent, s: ISet<Addr>, j: int)
    requires
        chain_safe(k, ev) && outside_writes(k, ev, s) && 0 <= j < ev.events.len(),
    ensures
        agree_on(ev.events[j].m0, exit(ev), s),
{
    let m = ev.events[j].m0;
    assert(agree_on(entry(ev), m, s)) by {
        if j > 0 {
            lemma_chain_agree(k, ev, s, j - 1);
            assert(ev.events[j - 1].m1 == ev.events[j].m0);
        }
    }
    assert(agree_on(m, entry(ev), s)) by {
        assert forall|x: Addr| #[trigger] s.contains(x) implies (m.bytes.contains_key(x) <==> entry(
            ev,
        ).bytes.contains_key(x)) && (m.bytes.contains_key(x) ==> m.bytes[x] == entry(
            ev,
        ).bytes[x]) by {}
    }
    lemma_chain_agree(k, ev, s, ev.events.len() - 1);
    lemma_agree_trans(m, entry(ev), exit(ev), s);
}

/// The run keeps every index word of every output.
proof fn lemma_words_kept(k: KernelContract, b: Binding, ev: UnitEvent)
    requires
        chain_safe(k, ev) && words_stable(k, b, ev),
    ensures
        output_words_kept(k, ev.args, starts_of(ev), exit(ev)),
{
    reveal(output_words_kept);
    let at = starts_of(ev);
    assert forall|j: int, o: int|
        #![trigger at[j], k.outputs[o]]
        0 <= j < at.len() && 0 <= o < k.outputs.len() implies agree_on(
        at[j],
        exit(ev),
        view_index_words(ev.args, k.outputs[o].view),
    ) by {
        let s = view_index_words(ev.args, k.outputs[o].view);
        assert(outside_writes(k, ev, s)) by {
            assert forall|i: int| 0 <= i < k.events.len() implies s.disjoint(
                views_write_bytes(ev.events[i].m0, ev.args, (#[trigger] k.events[i]).writes),
            ) by {
                assert(ints_hold(k.events[i].int_pre, ev.events[i].m0, ev.args));
                assert(view_words(ev.args, k.outputs[o].view, b.outputs[o]).disjoint(
                    views_write_bytes(ev.events[i].m0, ev.args, k.events[i].writes),
                ));
                assert forall|x: Addr| #[trigger] s.contains(x) implies view_words(
                    ev.args,
                    k.outputs[o].view,
                    b.outputs[o],
                ).contains(x) by {}
            }
        }
        lemma_start_end_agree(k, ev, s, j);
    }
}

/// **Each byte of each output of a unit that runs is one that some event of the run may write**,
/// from the memory that the event starts in. The run's events follow each other and each starts
/// where its facts hold (`chain_safe`), and none writes an index word (`words_stable`).
pub proof fn lemma_unit_outputs_in_writes(d: Deployment, q: nat, u: int, b: Binding, ev: UnitEvent)
    requires
        outputs_in_writes(d) && q < d.plans.len() && 0 <= u < d.plans[q as int].units.len()
            && args_ok(d, q, ev.args),
        chain_safe(contract_of(d, q, u), ev) && words_stable(contract_of(d, q, u), b, ev),
    ensures
        output_bytes_covered_by_writes(contract_of(d, q, u), ev.args, starts_of(ev), exit(ev)),
{
    let k = contract_of(d, q, u);
    let at = starts_of(ev);
    lemma_words_kept(k, b, ev);
    assert(start_facts_hold(k, ev.args, at)) by {
        reveal(start_facts_hold);
        assert forall|j: int| 0 <= j < k.events.len() implies ints_hold(
            #[trigger] k.events[j].int_pre,
            at[j],
            ev.args,
        ) by {
            assert(at[j] == ev.events[j].m0);
        }
    }
    reveal(outputs_in_writes);
}

} // verus!
