//! **The premises of `theorem_e2e` that are fixed when a session opens**, from the
//! `VerifiedStartup` it holds (`VerifiedStartup::premises`).
//!
//! The session keeps the `VerifiedStartup` itself. Its fields are private, and after
//! `VerifiedStartup::open` only two functions change one: `take_rule`, which hands the rule to the
//! engine, and `give_units`, which hands the host kernel's units to the path. Both keep what the
//! proofs read of it. So what its type invariant says holds after any number of records, and no
//! caller has to pass a fact on. Four equations about the run are required: the deployment, the
//! semantics, the weights and record 0's plan are the opened ones. The session's state says these
//! of its run (`lemma_session_keeps`).
//!
//! | Rows | From | | --- | --- | | `seal_data`, `seal_physical`, `policy_env_ok` | the plan
//! verifier (`verified`) | | `exact_lens_all`, `pad_slices_all`, and the conclusion they are
//! conditions of | the plan verifier (`lens_ok`) | | `rule_checked` | verified startup's rule is a
//! row of the decode table | | `files_pinned`, `operator_graph_matches`, `weights_ok` | `check_startup`, and
//! the plan verifier's match with the model | | `env_matches`, `weights_from_checkpoint` | the
//! same, for a run at the opened semantics and with the opened weights | | `weights_within`, which
//! is no premise of the theorem: what an op with a limit reads | `check_weight_limits` | |
//! `startup_ints_ok` | `check_startup`, for a run whose record 0 runs the checked load plan, which
//! the session shows when it submits it |
#[cfg(verus_keep_ghost)]
use super::checkpoint::{lemma_serves_checkpoint, lemma_weights_loaded, weights_loaded};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::checkpoint::served::Checkpoint;
#[cfg(verus_keep_ghost)]
use super::opened::weight_limits::weights_within;
#[cfg(verus_keep_ghost)]
use super::opened::{leaf_shapes, lemma_startup_ints, CheckedLoadPlan};
#[cfg(verus_keep_ghost)]
use super::opened_plans::lemma_limits_opened;
use super::startup::VerifiedStartup;
#[cfg(verus_keep_ghost)]
use super::startup_gives::{lemma_startup_checkpoint, lemma_startup_env, lemma_startup_weights, sem_of};
#[cfg(verus_keep_ghost)]
use super::premises::rule_checked;
#[cfg(verus_keep_ghost)]
use super::serves::opened_with;
#[cfg(verus_keep_ghost)]
use super::session_run::{
    lemma_meaning_stays, lemma_session_runs, meaning_stays, session_runs, SessionParts,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::loader::{checkpoint_weights, weights_from_checkpoint};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::checkpoint::served::{files_pinned, serves_checkpoint};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::{
    open::{devices_opened, each_new, opened_new},
    serving::seal::{startup_says, pins_of, StartupFound},
    step_rule::rule_of_row,
};
use coral_runtime_plugin::plugin::checkpoint::file::CheckpointFile;
use coral_runtime_plugin::plugin::open::OpenedParts;
use coral_runtime_plugin::plugin::serving::seal::OpenSeal;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::session::{PinnedFiles, PinnedStartup};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::DeploymentData;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::model::{operator_graph_matches, model_matches, weights_ok};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::codec::CodecList;
use coral_runtime_table_checks::session_library::SessionLibrary;
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::verify::{lens_ok, verified, VerifiedDeployment};
use coral_runtime_plugin::plugin::backend::{Backend, HostKernel};
use coral_runtime_plugin::plugin::checkpoint::CheckpointFormat;
use coral_spec::serving::request::Served;
use coral_runtime_plugin::plugin::StepRule;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{
    env_matches, policy_env_ok, seal_data, seal_physical, Deployment, SemanticsEnv,
};
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::{exact_lens_all, pad_slices_all};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{startup_ints_ok, Run};
use vstd::prelude::*;

verus! {

/// **The premises about the deployment alone**, from the plan verifier. No run is named.
proof fn lemma_startup_seal_rows(d: Deployment, pe: SemanticsEnv)
    requires
        verified(d, pe),
    ensures
        seal_data(d, pe),
        seal_physical(d),
        policy_env_ok(pe),
        exact_lens_all(pe.policy, d.reference_graph),
        pad_slices_all(pe.policy, d.reference_graph, d.cert),
{
    reveal(lens_ok);
    reveal(exact_lens_all);
    reveal(pad_slices_all);
}

/// **The premises about a run that has what startup fixed**: its semantics, its weights and its
/// first record.
proof fn lemma_startup_run_rows<F: CheckpointFormat, C: CodecList>(
    o: CheckedLoadPlan,
    dd: DeploymentData,
    load: int,
    k: Checkpoint<F>,
    pe: SemanticsEnv,
    w: Served,
)
    requires
        model_matches(k.model, dd),
        o.checked::<F, C>(k.model, dd, load, k.files, k.pins),
        w.d == dd.den(),
        w.sem == sem_of(pe),
        w.r.weights == o.weights(),
        w.r.invocations.len() > 0 ==> w.r.invocations[0].plan == o.plan(),
    ensures
        env_matches(pe, w.sem),
        weights_loaded::<F, C>(w.d, w.r, k),
        weights_from_checkpoint::<F, C>(k.model, k.files, w.r.weights),
        startup_ints_ok(w.d, w.r),
{
    lemma_startup_env(pe);
    lemma_startup_checkpoint::<F, C>(o, k.model, dd, load, k);
    lemma_startup_weights::<F, C>(o, k.model, dd, load, k, w.r);
    lemma_startup_ints::<F, C>(o, k.model, dd, load, k.files, k.pins, w.r);
    reveal(weights_loaded);
}

/// **A session's run has what startup fixed.** The session was opened with `startup`, over
/// deployment `v` with step rule `rule`. Its run is what it submitted (`session_runs`), with its
/// weights and semantics (`meaning_stays`), at the semantics at which it states its claim. These
/// are premises of `lemma_session_serves` too, so a session owes nothing more for
/// `VerifiedStartup::premises`.
pub proof fn lemma_session_keeps<
    'a,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    B: Backend,
    K: HostKernel<B>,
    F: CheckpointFormat,
>(
    v: VerifiedDeployment<'a, L>,
    rule: R,
    h: SessionParts<'a, B, K>,
    startup: (CheckedLoadPlan, int, Checkpoint<F>),
    w: Served,
)
    requires
        opened_with::<L, R, B, K, F>(v, rule, h, startup),
        session_runs(h, v.pe(), w.d, w.r),
        meaning_stays(h, v.pe(), w.r),
        h.fixed_at_startup.sem == w.sem,
    ensures
        w.sem == sem_of(v.pe()),
        w.r.weights == startup.0.weights(),
        w.r.invocations.len() > 0 ==> w.r.invocations[0].plan == startup.0.plan(),
{
    reveal(opened_with);
    lemma_session_runs(h, v.pe(), w.d, w.r);
    lemma_meaning_stays(h, v.pe(), w.r);
}

/// **What the seal of a session with startup `o` must say**, whatever files it names: the
/// deployment, the meaning of its operators and formats, the weights and the one rule are those of
/// this startup.
// verus-lint: allow(no-new-open-spec): one equation, the duty of the seal's one maker, which a reader has to see
pub open spec fn seal_right<
    'a,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
>(s: PinnedStartup, o: VerifiedStartup<'a, L, R, F, B, K>) -> bool {
    s == o.says(s.pins)
}

/// `s` is the seal of the session that opens with `o` on the handles `devs`.
#[verifier::opaque]
pub open spec fn seal_for<
    'a,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
>(s: OpenSeal, o: VerifiedStartup<'a, L, R, F, B, K>, devs: Seq<B>) -> bool {
    seal_right(OpenSeal::says(&s), o) && forall|i: int|
        0 <= i < devs.len() ==> (#[trigger] devs[i]).view().sid == OpenSeal::session(&s)
}

/// **Makes the one seal of a session** from this startup: from the devices' own right, which is
/// used up, the verified deployment, the checkpoint's files with which the session starts, and what
/// verified startup found. This is the only caller of the seal's maker (`OpenSeal::of`), so whoever
/// opens a session gets its seal here.
pub fn seal_of<
    'a,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
>(
    o: &VerifiedStartup<'a, L, R, F, B, K>,
    files: &[CheckpointFile<F>],
    devices: &mut OpenedParts<B>,
) -> (s: Tracked<OpenSeal>)
    requires
        old(devices).right(o.served().d()) && old(devices).seal@ is Some,
        files@ == o.opened_from().files,
    ensures
        seal_for::<L, R, F, B, K>(s@, *o, final(devices).devs@),
        OpenSeal::says(&s@).pins == pins_of(o.served().model(), o.opened_from().pins),
        final(devices).right(o.served().d()) && final(devices).devs == old(devices).devs,
{
    o.serves_files();
    let v = o.deployment();
    let tracked seal;
    proof {
        reveal(OpenedParts::right);
        reveal(devices_opened);
        reveal(each_new);
        reveal(opened_new);
        reveal(seal_for);
        let x = StartupFound {
            rule: (o.spec_rule_index(), o.step_rule()),
            weights: o.spec_opened_plans().spec_checked_checkpoint().weights(),
            pins: o.opened_from().pins,
        };
        let tracked right = devices.seal.borrow_mut().tracked_take();
        seal = OpenSeal::of::<L, R, F>(right, v, files, x);
    }
    Tracked(seal)
}

impl<
    'a,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
> VerifiedStartup<'a, L, R, F, B, K> {
    /// The checkpoint with which the session was opened: the model that the plan verifier matched,
    /// and the files and pins that were checked.
    // verus-lint: allow(no-new-open-spec): verified startup's own model, files and pins, which the premises are read of
    pub open spec fn checkpoint(&self) -> Checkpoint<F> {
        Checkpoint {
            model: self.served().model(),
            files: self.opened_from().files,
            pins: self.opened_from().pins,
        }
    }

    /// **What a session with this startup was opened from**, in the claim's words; `pins` says
    /// which files.
    // verus-lint: allow(no-new-open-spec): verified startup's own deployment, rule and weights, which the gate's caller compares with the trace
    pub open spec fn says(&self, pins: PinnedFiles) -> PinnedStartup {
        startup_says::<L, R>(
            self.served(),
            (self.spec_rule_index(), self.step_rule()),
            self.spec_opened_plans().spec_checked_checkpoint().weights(),
            pins,
        )
    }

    /// **The weights that this startup loads are those of its files** (no runtime effect), which
    /// the seal's maker requires.
    pub fn serves_files(&self)
        ensures
            serves_checkpoint::<F, L::Codecs>(
                self.served().d(),
                self.spec_opened_plans().spec_checked_checkpoint().weights(),
                self.checkpoint(),
            ),
            rule_of_row::<L::Ops, R>(self.served().raw(), self.step_rule(), self.spec_rule_index()),
            self.spec_opened_plans().spec_checked_checkpoint().weights() == checkpoint_weights::<
                F,
                L::Codecs,
            >(self.served().model(), self.opened_from().files),
    {
        self.facts();
        proof {
            let (o, k, d) = (
                self.spec_opened_plans().spec_checked_checkpoint(),
                self.checkpoint(),
                self.served().d(),
            );
            let r = Run { weights: o.weights(), ..arbitrary() };
            reveal(CheckedLoadPlan::checked);
            lemma_startup_checkpoint::<F, L::Codecs>(
                o,
                k.model,
                self.served().raw(),
                self.opened_from().load_plan,
                k,
            );
            lemma_weights_loaded::<F, L::Codecs>(d, r, k, o.places());
            lemma_serves_checkpoint::<F, L::Codecs>(d, r, k);
        }
    }

    /// **Every premise of `theorem_e2e` that is fixed at startup, and the limits on the weights
    /// that some ops read** (no runtime effect), for a run `w` of this startup's session: with this
    /// startup's deployment, policy environment, rule and checkpoint. The run may have any number
    /// of records.
    pub fn premises(&self, w: Ghost<Served>)
        requires
    // The run has what startup fixed (`lemma_session_keeps`).

            w@.d == self.served().d(),
            w@.sem == sem_of(self.served().pe()),
            w@.r.weights == self.spec_opened_plans().spec_checked_checkpoint().weights(),
            w@.r.invocations.len() > 0 ==> w@.r.invocations[0].plan
                == self.spec_opened_plans().spec_checked_checkpoint().plan(),
        ensures
    // The deployment, sealed.

            seal_data(w@.d, self.served().pe()),
            seal_physical(w@.d),
            policy_env_ok(self.served().pe()),
            // The rule, and the claim's semantics.
            rule_checked::<L::Ops, R>(w@.d, self.served().pe(), self.step_rule()),
            env_matches(self.served().pe(), w@.sem),
            // The two conditions of the reference link.
            exact_lens_all(self.served().pe().policy, w@.d.reference_graph),
            pad_slices_all(self.served().pe().policy, w@.d.reference_graph, w@.d.cert),
            // The checkpoint: its four parts, and the one premise of the theorem that they make up.
            files_pinned(self.checkpoint().files, self.checkpoint().pins),
            operator_graph_matches(w@.d.reference_graph, self.checkpoint().model.graph.den()),
            weights_ok(self.checkpoint().model),
            weights_from_checkpoint::<F, L::Codecs>(
                self.checkpoint().model,
                self.checkpoint().files,
                w@.r.weights,
            ),
            weights_loaded::<F, L::Codecs>(w@.d, w@.r, self.checkpoint()),
            // No op reads a weight that exceeds the op's limit.
            weights_within::<L::Ops>(self.served().raw(), w@.r.weights),
            // The first record.
            startup_ints_ok(w@.d, w@.r),
    {
        self.facts();
        proof {
            let (v, o, load) = (
                self.served(),
                self.spec_opened_plans().spec_checked_checkpoint(),
                self.opened_from().load_plan,
            );
            let leaves = (
                R::links(self.step_rule().words()),
                leaf_shapes::<L::Ops, R>(self.step_rule(), self.opened_from().row_shape),
            );
            lemma_limits_opened::<F, L, B, K>(
                self.spec_opened_plans(),
                v,
                self.host_kernel(),
                load,
                (self.opened_from().files, self.opened_from().pins),
                leaves,
            );
            lemma_startup_seal_rows(v.d(), v.pe());
            lemma_startup_checkpoint::<F, L::Codecs>(
                o,
                v.model(),
                v.raw(),
                load,
                self.checkpoint(),
            );
            lemma_startup_run_rows::<F, L::Codecs>(o, v.raw(), load, self.checkpoint(), v.pe(), w@);
        }
    }
}

} // verus!
