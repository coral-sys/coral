//! **The open lines that the submission rules rest on, of a session's parts**
//! (`ExecutionParts::lemma_open_rules`). The path's own invariant gives what is needed of the
//! staging slots, of the records' arguments and of where the buffers are. A proof shows the rest of
//! its run: each entry is its plan's call (`submitted_launches_ok`, `entries_checked`), and each
//! read waited for its plan's readback (`log_order_facts`). With them `producer::lemma_duties_met`
//! shows the conditions that the trust assumptions about what ran ask first.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_imports, dead_code, reason = "proofs: plain cargo strips them")
)]
use super::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::{
    staging_order_facts::staging_order_facts,
    path::restored_from_slot::{lemma_restored_slot_users_write, lemma_restored_slots_whole},
    session_record_facts::record_physical_facts,
    log_order_facts::log_order_facts,
    path::groups::{lemma_path, lemma_state, path_state},
    path::run_half::lemma_path_args,
    producer::open_rules,
    upload_checks::entries_checked,
};
#[cfg(verus_keep_ghost)]
use crate::{
    execution_state::proved::host::lemma_sources_named,
    execution_state::proved::path::lemma_path_of_run,
    execution_state::proved::slots::{lemma_path_kept, lemma_path_slots, plan_facts},
};
#[cfg(verus_keep_ghost)]
use coral_plan_devices::copy::copies_ok;
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::verify::readout_facts;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::{names_honest, sources_apart};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::events_touch_own_devices;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::submitted_launches_ok;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::Served;

verus! {

impl<O: OpList, R: StepRule<O>, P: PageReusePolicy, B: Backend, K: HostKernel<B>, W> ExecutionParts<
    O,
    R,
    P,
    B,
    K,
    W,
> {
    /// **The open lines of the rules**, of a run of these parts: the path's lines follow from its
    /// own invariant, and those of the entries' calls and of the reads are given.
    pub proof fn lemma_open_rules(self, w: Served)
        requires
            path_state(self.path, w.d) && self.is_run(w),
            self.path.opened.1.raw.den() == w.d && readout_facts(self.path.opened.1.raw)
                && copies_ok(self.path.opened.1.raw),
            events_touch_own_devices(w.d),
            submitted_launches_ok(w.d, w.r) && entries_checked(w.d, w.r),
            log_order_facts(self.producer_session_parts(), w.r),
        ensures
            open_rules(self.producer_session_parts(), w.d, w.r),
    {
        let (p, d, r) = (self.path, w.d, w.r);
        let t = touch_of(p.lists);
        lemma_path_of_run(p, d, r);
        assert(plan_facts(p, d));
        lemma_path_slots(p, d, r, t);
        lemma_path_kept(p, d, r, t);
        lemma_restored_slot_users_write(p, d, r);
        lemma_restored_slots_whole(p, d, r);
        lemma_path(p, d, r);
        lemma_state(p, d);
        lemma_path_args(p, d, r);
        assert(record_physical_facts(self.producer_session_parts(), d, r)) by {
            reveal(record_physical_facts);
        }
        assert(staging_order_facts(self.producer_session_parts(), d, r)) by {
            reveal(staging_order_facts);
        }
        reveal(open_rules);
    }

    /// **What the trust assumptions about the host read is honest**: every name has one content,
    /// and no staging slot or outbox lies over a name.
    pub proof fn lemma_sources(self, w: Served)
        requires
            path_state(self.path, w.d) && self.is_run(w),
        ensures
            names_honest(self.path.sides.ran()) && sources_apart(self.path.sides.ran()),
    {
        lemma_path_of_run(self.path, w.d, w.r);
        lemma_sources_named(self.path, w.d, w.r);
    }
}

} // verus!
