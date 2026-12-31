//! **While a session has sent no page back from the host's memory, nothing is asked of its kept
//! slots** (`lemma_none_back`): condition (c) of `values::theorem_values_covered` speaks of what
//! came back from them. Its plans may send one back later on.
use super::build::*;
#[cfg(verus_keep_ghost)]
use super::can::none_sent_back;
use super::rows::*;
use super::scene::*;
use super::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::session_run::lemma_records_are;
use coral_runtime_plugin::plugin::backend::*;
use coral_spec::execution::run::submit::kept::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::host_static::kept_source;
use coral_spec::execution::run::written::*;

verus! {

/// **None of these records is of a plan that sends a kept slot back to a GPU**: so no page has come
/// back yet.
#[verifier::opaque]
pub open spec fn none_back_yet(d: Deployment, l: Seq<SubmittedInvocation>) -> bool {
    forall|k: int, b: BufferId| 0 <= k < l.len() ==> !#[trigger] kept_source(d, l[k].plan, b)
}

/// Where no plan can send one, none has.
pub proof fn lemma_never_back(d: Deployment, l: Seq<SubmittedInvocation>)
    requires
        none_sent_back(d),
    ensures
        none_back_yet(d, l),
{
    reveal(none_sent_back);
    reveal(none_back_yet);
}

/// Then (c) asks nothing, of every run over the job.
pub proof fn lemma_none_back(c: SerialRunInputs, mem0: Mem, l: Seq<SubmittedInvocation>)
    requires
        none_back_yet(c.d, l) && records_are(l, c.r),
    ensures
        kept_slots_match_run(c, mem0),
{
    lemma_records_are(l, c.r);
    assert forall|w: Run| #[trigger] over(c, w, mem0) implies kept_left(c.d, w) by {
        assert(alike(c.r, w)) by {
            reveal(over);
        }
        assert forall|dev: DeviceId, k: int, e: EventRef|
            !#[trigger] kept_upload(c.d, w, dev, k, e) by {
            if kept_upload(c.d, w, dev, k, e) {
                reveal(kept_upload);
                let q = w.invocations[e.step as int].plan;
                let b = choose|b: BufferId| #[trigger]
                    kept_source(c.d, q, b) && event_touches(event_of(c.d, w, e), b);
                assert(q == l[e.step as int].plan);
                assert(!kept_source(c.d, l[e.step as int].plan, b)) by {
                    reveal(none_back_yet);
                }
            }
        }
        reveal(kept_left);
    }
    reveal(kept_slots_match_run);
}

} // verus!
