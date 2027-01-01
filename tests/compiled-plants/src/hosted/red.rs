//! **Without the weight in the first memory the run does not meet the assumption about the host's
//! memory** (`a_run_without_its_weight_is_refused`). All that the assumption asks first holds, so
//! it is not refused for want of a condition: the unit that fills the slot was given the weight,
//! and at its start the memory does not have it. This is the run that a history writes down which
//! begins with the device's bytes alone.
#[cfg(verus_keep_ghost)]
use crate::bytes::*;
#[cfg(verus_keep_ghost)]
use crate::hosted::duties::*;
#[cfg(verus_keep_ghost)]
use crate::hosted::plan::*;
#[cfg(verus_keep_ghost)]
use crate::hosted::run::*;
#[cfg(verus_keep_ghost)]
use crate::small::lemma_one_array;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::history::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::laid::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::host_static::host_buffers_have_one_use;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::past_run::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// All that the assumptions about the host ask of a run before they say anything holds of this one,
/// with the weight or without.
pub(crate) proof fn lemma_asked(given: bool)
    ensures
        ({
            let (d, r) = (hosted_plan(), run(given));
            &&& engine_duties(d, r) && host_buffers_have_one_use(d) && host_entries_own(d, r)
            &&& host_works_in_views(d, r, host_ran())
            &&& r.trace.ops.len() == 4 && entry_facts_hold_below(d, past_run(d, r), 4)
                && unordered_ops_apart_before(d, past_run(d, r), 4)
        }),
{
    lemma_duties(given);
    lemma_host_buffers();
    lemma_host_notes(given);
    lemma_asked_of_all(given);
    lemma_names(given);
}

/// **A run that begins without the host's bytes is refused.**
pub(crate) proof fn a_run_without_its_weight_is_refused()
    ensures
        !host_memory_truthful(hosted_plan(), run(false), host_ran()),
{
    let (d, r) = (hosted_plan(), run(false));
    let p = past_run(d, r);
    lemma_asked(false);
    lemma_names(false);
    lemma_source(false);
    if host_memory_truthful(d, r, host_ran()) {
        reveal(host_memory_truthful);
        lemma_stands(false, 0);
        assert(op_ref(r.trace.ops[0]) == at(0) && is_event(d, r, at(0)));
        assert(part_before(d, r, 0, host(), 4));
        assert(logged(r.logs, host(), 0, op_ref(r.trace.ops[0])));
        assert(host_ran().contains_key((host(), 0int)) && host_ran()[(host(), 0int)]
            == fill_note());
        assert(host_work_did(fill_note(), p.trace.ops[0], true));
        assert(p.trace.ops[0] == past_op(d, r, 0));
        assert(past_mem(d, r, 0) == r.trace.mem0);
        assert(moved_on(false).acts[0] == call(false, 0));
        assert(holds_at(r.trace.mem0, range_of(0), weight())) by {
            reveal(host_work_did);
        }
        reveal(holds_at);
        let (x, k) = (place(0), 0int);
        let y = Addr { device: range_of(0).device(), offset: range_of(0).base() + k };
        assert(r.trace.mem0.bytes[y] == weight()[k] && r.trace.mem0.bytes.contains_key(y));
        assert(y == x);
        lemma_one_array(zeros(), x);
        assert(false);
    }
}

} // verus!
