//! **In every record that the session collected, each decision that several devices made is the
//! same on all of them** (`lemma_decided_alike`). By what the session saw, all that the record's
//! plan compares was found alike (`readouts_backed::count_read`). What the plan compares is every
//! decision that could differ (`lists_compared::plan_compared`). And the kernels kept to their
//! bytes. So the devices' numbers are the same (`lists_same::lemma_counts_say_match`).
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
use super::super::clauses::*;
use super::super::steps::lines::*;
use super::super::*;
#[cfg(verus_keep_ghost)]
use super::lines::lemma_session_lines;
#[cfg(verus_keep_ghost)]
use super::readouts_backed::{all_alike, found_alike, lemma_alike_lines, made_zero};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::producer::ran_physical;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::serves::{accepted, lemma_accepted_lines, opened_with};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::startup::counts::{
    lemma_named, library_right, numbers_only, sure_of, whole_number,
};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::bounds::input_bounds_ok;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::DeploymentData;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::library::decodes_word;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::lists_compared::{ListCount, LibrarySaid};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::lists_same::{
    counts_are_zero, lemma_counts_say_match, numbers_alone, said_rightly, units_meet_frame,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::{checkpoint::served::Checkpoint, host::host_works_did};
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::unfinished_run::{
    lemma_cut_parts, lemma_cut_physical, lemma_finished_invocations,
};
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::invocation_physical;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::emissions_explained::loads_agree::lemma_loads_agree;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::emissions_explained::pre::lemma_reachable_meets;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{
    seal_physical, invocation_framed, SemanticsEnv, PlanInvocation,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::decisions::{leaves_nothing_open, invocation_decisions_match};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::{CodecEnv, CodecId, Sem};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::OpId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{decode_word, WordKind};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::Served;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::unfinished_run::{cut, unfinished_physical};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{device_ok, reachable};
use vstd::prelude::*;

verus! {

/// Four bytes in the format of a 32-bit whole number decode to a number.
proof fn lemma_numbers_alone(cx: CodecEnv, c: CodecId)
    requires
        whole_number(cx, c),
    ensures
        numbers_alone(cx, c),
{
    reveal(decodes_word);
    reveal(numbers_alone);
    assert forall|bs: Seq<Seq<u8>>| bs.len() == 1 && bs[0].len() == 4 implies #[trigger] (
    cx.decode)(c, 0, bs) is Finite by {
        assert(bs =~= seq![bs[0]]);
    }
}

/// **What the libraries said of formats and operators holds in the run's own meaning**, which is
/// the opened policy environment's.
proof fn lemma_said(pe: SemanticsEnv, sem: Sem, said: LibrarySaid)
    requires
        library_right(pe, said),
        sem.policy == pe.policy && sem.codecs == pe.codecs,
    ensures
        said_rightly(sem, said),
{
    reveal(numbers_only);
    reveal(sure_of);
    reveal(said_rightly);
    assert forall|c: int|
        0 <= c < said.whole@.len() && #[trigger] said.whole@[c] implies numbers_alone(
        sem.codecs,
        CodecId(c as nat),
    ) by {
        lemma_numbers_alone(sem.codecs, CodecId(c as nat));
    }
    assert forall|o: int|
        0 <= o < said.sure@.len() && #[trigger] said.sure@[o] implies leaves_nothing_open(
        sem,
        OpId(o as nat),
    ) by {
        assert(coral_runtime_execution::session::startup::counts::one_answer(
            pe.policy,
            OpId(o as nat),
        ));
        reveal(coral_runtime_execution::session::startup::counts::one_answer);
        reveal(leaves_nothing_open);
    }
}

/// The decisions of one record are the same: its comparisons were found alike, and its units kept
/// to their bytes.
proof fn lemma_record_decided(raw: DeploymentData, pe: SemanticsEnv, sem: Sem, st: PlanInvocation)
    requires
        found_alike(raw, pe, st),
        sem.policy == pe.policy && sem.codecs == pe.codecs,
        input_bounds_ok(raw) && st.plan < raw.plans@.len(),
        invocation_physical(raw.den(), st) && invocation_framed(sem, raw.den(), st),
    ensures
        invocation_decisions_match(sem, raw.den(), st),
{
    let (said, cs) = choose|said: LibrarySaid, cs: Seq<ListCount>| #[trigger]
        all_alike(raw, pe, st, said, cs);
    reveal(all_alike);
    lemma_said(pe, sem, said);
    lemma_named(raw, st.plan as int);
    reveal(invocation_physical);
    assert(units_meet_frame(sem, raw.den(), st)) by {
        reveal(units_meet_frame);
        reveal(invocation_framed);
    }
    assert(counts_are_zero(st, cs)) by {
        reveal(counts_are_zero);
        assert forall|i: int| 0 <= i < cs.len() implies made_zero(st, #[trigger] cs[i]) by {}
    }
    lemma_counts_say_match(sem, raw, st, said, cs);
}

/// **Each decision of the records `0..=k` is the same on every device that made it.** `k`: the last
/// record that was collected.
pub(in crate::execution_state) proof fn lemma_decided_alike<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served, k: nat, ck: Checkpoint<F>)
    requires
        read_at(s, w, k),
        startup_facts(s, ck),
        unfinished_physical(w.d, w.r, k),
        host_works_did(w.d, w.r, s.session().sides.ran()),
        ran_physical(s.session(), w.d, w.r),
        device_ok(w.sem, w.d, w.r),
        reachable(w.sem, w.d, cut(w.r, k)),
    ensures
        forall|j: int|
            0 <= j <= k ==> invocation_decisions_match(w.sem, w.d, #[trigger] w.r.invocations[j]),
{
    let (raw, pe, c) = (s.path.view().opened.1.raw, s.path.view().opened.1.policy_env, cut(w.r, k));
    let (o, v) = (s.path.startup(), s.path.startup().served());
    lemma_session_lines(s, w, k, ck);
    s.path.lemma_view_opened();
    assert(raw == v.raw() && pe == v.pe()) by {
        reveal(opened_with);
    }
    assert(accepted::<L, R>(v, o.step_rule())) by {
        reveal(startup_facts);
    }
    lemma_accepted_lines::<L, R>(v, o.step_rule());
    assert(seal_physical(w.d) && raw.den() == w.d && w.sem.policy == pe.policy && w.sem.codecs
        == pe.codecs) by {
        s.lemma_verified();
        s.lemma_raw_is_deployment();
        reveal(ExecutionState::is_run);
    }
    lemma_alike_lines(s, w, k, ck);
    lemma_cut_physical(w.d, w.r, k);
    lemma_cut_parts(w.r, k);
    lemma_finished_invocations(w.d, w.r, k);
    lemma_loads_agree(w.d, c);
    lemma_reachable_meets(w.sem, w.d, c);
    assert forall|j: int| 0 <= j <= k implies invocation_decisions_match(
        w.sem,
        w.d,
        #[trigger] w.r.invocations[j],
    ) by {
        assert(c.invocations[j] == w.r.invocations[j]);
        assert(invocation_framed(w.sem, w.d, c.invocations[j]));
        assert(found_alike(raw, pe, w.r.invocations[j]));
        assert(invocation_physical(w.d, w.r.invocations[j]));
        assert(w.r.invocations[j].plan < raw.plans@.len()) by {
            reveal(invocation_physical);
            reveal(DeploymentData::den);
        }
        lemma_record_decided(raw, pe, w.sem, w.r.invocations[j]);
    }
}

} // verus!
