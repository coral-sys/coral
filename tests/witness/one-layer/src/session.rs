//! **A session of a plan with layers has a run that covers its values, until a page comes back to
//! it from the host's memory** (`check_session`), also one that has told its clients tokens. The
//! plans' data are asked whether each kernel's unit can go on well and whether each host read is of
//! a sampler's words; the session, whether something stopped it. Then a run exists in which each
//! kernel met its contract at every call, with the integer facts that the contract asks, and in
//! which the host found the words that the session has read.
//!
//! That each word read of a request was a token of the vocabulary stays a condition
//! (`tokens_told`), and that no page came back yet (`none_back_yet`). Whether one can come back at
//! all, the plans' data say too (`check_none_sent_back` of coral-backend-compiled-fit). Where some
//! host read is not known, a yes is of sessions that have read nothing yet (`Shown`).
pub use super::names::{NotShown, Shown};
use super::reads::check_reads;
use super::steps::HoldsFamilies;
use super::tables::HoldsFloats;
#[cfg(verus_keep_ghost)]
use super::told::*;
use super::units::check_units;
use coral_graph_ir::plugin::op::*;
use coral_graph_rewrites::derived::derive_expansions;
use coral_graph_verifier::certificate::check_admissible;
use coral_runtime_session::execution_state::checked_execution::CheckedExecution;
use coral_runtime_session::execution_state::serial::can::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_session::execution_state::serial::not_back::none_back_yet;
#[cfg(verus_keep_ghost)]
use coral_runtime_session::execution_state::serial::told::{reads_fit, words_can, Told};
#[cfg(verus_keep_ghost)]
use coral_runtime_session::execution_state::serial::values::values_covered;
use coral_op_dense::linear::Matmul;
use coral_op_dense::sample::Sample;
use coral_runtime_execution::session::control::{PageReusePolicy, StepRule};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::startup_gives::sem_of;
use coral_runtime_table_checks::session_library::SessionLibrary;
use coral_graph_ir::plugin::list::IdList;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::DeploymentData;
use coral_plan_ir::plugin::library::*;
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::verify::lemma_plan_rule_facts;
use coral_plan_verifier::verify::VerifiedDeployment;
use coral_runtime_plugin::plugin::backend::{Backend, HostKernel};
use coral_runtime_plugin::plugin::checkpoint::CheckpointFormat;
use coral_spec::serving::request::Served;
use vstd::prelude::*;

verus! {

/// **Each session of this deployment that nothing stopped and to which no page came back has a run
/// that covers its values, if what it has read is as `s` says**: each kernel's unit can go on well
/// from whatever the GPUs hold, and with answers, before each host read stand the units that can
/// give it the words that were read.
#[verifier::opaque]
pub open spec fn deployment_shown<L: SessionLibrary>(
    v: VerifiedDeployment<'_, L>,
    s: Shown,
) -> bool {
    &&& every_unit_can(sem_of(v.pe()), v.d())
    &&& s is WithAnswers ==> words_can(
        sem_of(v.pe()),
        v.d(),
        read_of(v.d()),
        aims_of(v.d()),
        tokens_told(v.d()),
    )
}

/// **`deployment_shown`**, asked of an accepted deployment's data. No session is needed: a server's
/// plans can be asked before any card opens.
pub fn check_deployment<L, J, I, M, S>(v: &VerifiedDeployment<'_, L>) -> (r: Result<
    Shown,
    NotShown,
>) where
    L: SessionLibrary,
    L::Codecs: HoldsFloats<J>,
    L::Ops: HoldsFamilies<I> + At<Matmul, M> + At<Sample, S>,

    ensures
        r matches Ok(s) ==> deployment_shown::<L>(*v, s),
{
    let d = v.data();
    v.rule_facts();
    proof {
        lemma_plan_rule_facts::<L>(*d, v.keys());
    }
    if L::check(d).is_err() || L::Codecs::len_exec().is_none() {
        return Err(NotShown::Library);
    }
    let mut steps: u64 = 0;
    let (g, c) = (&d.reference_graph, &d.cert);
    if check_admissible(g, c.as_slice(), &mut steps).is_err() {
        return Err(NotShown::Graph);
    }
    let Ok((ns, t)) = derive_expansions(g, c, &mut steps) else {
        return Err(NotShown::Graph);
    };
    if let Err((q, u)) = check_units::<L::Ops, L::Codecs, J, I>(d, &ns, &t) {
        return Err(NotShown::Unit(q, u));
    }
    assert(d.den().plans.len() == d.plans@.len()) by {
        reveal(DeploymentData::den);
    }
    let reads = check_reads::<L::Ops, L::Codecs, J, I, M, S>(d);
    let shown = match reads {
        Ok(()) => Shown::WithAnswers,
        Err((q, u)) => Shown::BeforeAnswers(q, u),
    };
    proof {
        if reads is Ok {
            lemma_words_can(
                super::tables::meaning::<L::Ops, L::Codecs>(d.policy.ops@, d.policy.codecs@),
                *d,
                ns,
                t,
            );
        }
        assert(sem_of(v.pe()) == super::tables::meaning::<L::Ops, L::Codecs>(
            d.policy.ops@,
            d.policy.codecs@,
        ));
        reveal(deployment_shown);
    }
    Ok(shown)
}

/// **No page came back to the session, and what it has read is as `shown` says.** With answers:
/// tokens, of each host read one word a row of its step, a token for each row with a request. A
/// condition on the session, which a caller has to hold against the words that it got.
#[verifier::opaque]
pub open spec fn told_so<P, L, R, F, B, K, W>(
    x: &CheckedExecution<'_, P, L, R, F, B, K, W>,
    shown: Shown,
) -> bool where
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
 {
    let s = x.execution_state();
    none_back_yet(s.startup().served().d(), s.session().lists.2) && match shown {
        Shown::WithAnswers => reads_fit(s.session(), tokens_told(s.startup().served().d())),
        Shown::BeforeAnswers(..) => s.session().lists.1.len() == 0,
    }
}

/// **Such a session has that run.** In it each kernel met its contract at every call. `None`:
/// something stopped the session.
pub fn covered<P, L, R, F, B, K, W>(
    x: &CheckedExecution<'_, P, L, R, F, B, K, W>,
    Ghost(shown): Ghost<Shown>,
) -> (r: Option<()>) where
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,

    ensures
        r is Some && deployment_shown::<L>(x.execution_state().startup().served(), shown)
            && told_so(x, shown) ==> exists|w: Served| #[trigger]
            values_covered(x.execution_state(), w),
{
    if x.broken().is_some() {
        return None;
    }
    proof {
        reveal(deployment_shown);
        reveal(told_so);
        reveal(reads_fit);
        reveal(words_can);
    }
    let ghost d = x.execution_state().startup().served().d();
    // Before answers no bytes have to fit: there are none.
    let ghost fits = if shown is WithAnswers {
        tokens_told(d)
    } else {
        |t: Told| false
    };
    x.covered_where_words_can(Ghost(read_of(d)), Ghost(aims_of(d)), Ghost(fits));
    Some(())
}

/// Both, asked of a session: a yes says that it has the run, if what it has read is as the yes says
/// and no page came back to it (`told_so`).
pub fn check_session<P, L, R, F, B, K, W, J, I, M, S>(
    x: &CheckedExecution<'_, P, L, R, F, B, K, W>,
) -> (r: Result<Shown, NotShown>) where
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    L::Codecs: HoldsFloats<J>,
    L::Ops: HoldsFamilies<I> + At<Matmul, M> + At<Sample, S>,

    ensures
        r matches Ok(s) ==> told_so(x, s) ==> exists|w: Served| #[trigger]
            values_covered(x.execution_state(), w),
{
    let shown = check_deployment::<L, J, I, M, S>(x.deployment())?;
    match covered(x, Ghost(shown)) {
        Some(()) => Ok(shown),
        None => Err(NotShown::Stopped),
    }
}

} // verus!
