//! What a user of the engine has, proved from the public contracts of Coral's entry points alone.
//!
//! - [`lemma_runs_a_checked_plan`]: an engine that `crate::start` gave runs a plan that Coral's
//!   plan verifier accepted with this engine's library.
//! - [`answer_alone`]: a whole engine loop for one request, from its question to its last token,
//!   and what its client read is vouched for ([`vouched_for`]). Every premise of that is proved in
//!   the loop.
//! - [`vouch_behind`]: the same for a session that Coral's standard engine drives with somebody's
//!   controller.
//! - [`ask`] and [`vouch`] are its first and its last step, for a loop in plain Rust with a
//!   scheduler between them. No scheduler is asked for anything, and all of it holds with any
//!   prefix cache `P`. That the session between the two calls is one and the same is then plain
//!   Rust's word: each call of the session promises it, and nobody proves it of the loop.
use crate::Running;
use coral_runtime_execution::session::control::PageReusePolicy;
use coral_runtime_table_checks::session_library::SessionLibrary;
#[cfg(verus_keep_ghost)]
use coral_runtime_executor::Engine;
use coral_runtime_executor::{BatchExecutor, Controller, Runtime};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::model::model_matches;
#[cfg(verus_keep_ghost)]
use coral_plan_devices::declared::all_declared;
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::model_wire::same_model;
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::verify::{verified, VerifiedDeployment};
#[cfg(verus_keep_ghost)]
use coral_plan_schema::open::OpenConfig;
#[cfg(verus_keep_ghost)]
use coral_runtime_serving::opened::{read_as, read_from};
#[cfg(verus_keep_ghost)]
use coral_runtime_serving::{item_of_wire, lemma_engine_says, request_of, ItemV, RunningSession};
use coral_runtime_serving::{RequestStream, ServedActiveRequests, DeviceRecordsSeen};
use coral_runtime_plugin::plugin::backend::HostKernel;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::checkpoint::file::CheckpointFile;
use coral_runtime_plugin::plugin::checkpoint::CheckpointFormat;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::serving::gate::Gate;
use coral_runtime_plugin::plugin::target::ServedTarget;
use coral_runtime_plugin::plugin::StepRule;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::Deployment;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::client_may_have_read;
#[cfg(verus_keep_ghost)]
use coral_spec::claim::release_claim;
use coral_runtime_requests::{
    AdmittedWire, RequestWire, StoreIdWire, StreamItemWire, SubmitErrorWire, WaitingClient,
};
use vstd::prelude::*;

verus! {

/// `d` is the deployment `v`: one for the model that `c` names, which the plan verifier's check
/// passes under library `L`, and in which each kernel of a device is one that `L` declares.
pub open spec fn is_checked<L: SessionLibrary>(
    d: Deployment,
    c: OpenConfig,
    v: VerifiedDeployment<'static, L>,
) -> bool {
    &&& d == v.d() && same_model(c.model, v.model()) && model_matches(v.model(), v.raw())
    &&& verified(v.d(), v.pe()) && v.pe() == L::env(v.raw()) && all_declared::<L>(v.raw())
}

/// There is such a deployment.
pub open spec fn checked_for<L: SessionLibrary>(d: Deployment, c: OpenConfig) -> bool {
    exists|v: VerifiedDeployment<'static, L>| #[trigger] is_checked::<L>(d, c, v)
}

/// **An engine that was opened for `c` runs a plan that passed the check.** `crate::start` gives
/// the premise.
pub proof fn lemma_runs_a_checked_plan<
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    T: ServedTarget,
    K: HostKernel<T::B>,
    P: PageReusePolicy,
>(s: Running<L, R, F, T, K, P>, c: OpenConfig) -> (v: VerifiedDeployment<'static, L>)
    requires
        s.opened_for(c),
    ensures
        is_checked::<L>(Gate::opened(&s.ghost_gate()).d, c, v),
{
    let _devices = s.lemma_opened_from(c);
    let o = Gate::opened(&s.ghost_gate());
    let at = (
        s.execution_state().startup().spec_rule_index(),
        s.execution_state().startup().step_rule(),
    );
    reveal(read_from);
    reveal(read_as);
    let (v, _files) = choose|
        v: VerifiedDeployment<'static, L>,
        files: (Seq<CheckpointFile<F>>, Seq<[u8; 32]>),
    | #[trigger]
        read_as::<L, R, F>(o, c, v, at, files);
    v
}

/// **Coral's release claim holds of all that the engine did, and that is of its own plan**:
/// whatever `c` it was opened for, the deployment that the claim speaks of passed the check for `c`
/// with this engine's library.
pub open spec fn claimed<
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    T: ServedTarget,
    K: HostKernel<T::B>,
    P: PageReusePolicy,
>(s: Running<L, R, F, T, K, P>) -> bool {
    &&& release_claim(s.trace())
    &&& forall|c: OpenConfig| #[trigger] s.opened_for(c) ==> checked_for::<L>(s.trace().opened.d, c)
}

/// **What the client of `x` read is what that claim says of it**: the engine's trace has the
/// question that this client asked, under its own number, and what it read are the first items that
/// the trace tells for it.
pub open spec fn vouched_for<
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    T: ServedTarget,
    K: HostKernel<T::B>,
    P: PageReusePolicy,
>(s: Running<L, R, F, T, K, P>, x: RequestStream) -> bool {
    let t = s.trace();
    &&& claimed(s)
    &&& t.asked.contains_key(x.req()) && t.asked[x.req()] == x.request()
    &&& client_may_have_read(t, x.req(), x.read())
}

/// The items `got`, as the claim says them.
pub open spec fn as_read(got: Seq<StreamItemWire>) -> Seq<ItemV> {
    got.map_values(|w: StreamItemWire| item_of_wire(w))
}

/// **Asks for `asked` and has the session let in who waits.** The answer, if there is one, and who
/// was let in. A stream that comes back is of this very engine and for this very question, which is
/// what [`vouch`] needs of it.
pub fn ask<
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    T: ServedTarget,
    K: HostKernel<T::B>,
    P: PageReusePolicy,
>(s: &mut Running<L, R, F, T, K, P>, asked: RequestWire) -> (r: (
    Option<Result<RequestStream, SubmitErrorWire>>,
    AdmittedWire,
))
    ensures
        final(s).whole() == old(s).whole(),
        forall|c: OpenConfig| #[trigger] final(s).opened_for(c) == old(s).opened_for(c),
        old(s).whole() ==> final(s).gate() == old(s).gate(),
        r.0 matches Some(Ok(x)) ==> final(s).whole() && x.gate() == final(s).gate() && x.request()
            == request_of(asked) && x.read() == Seq::<ItemV>::empty(),
{
    proof {
        reveal(RunningSession::intake_says);
        reveal(RunningSession::admit_waiting_says);
    }
    let Some(queue) = s.intake() else {
        return (None, AdmittedWire { requests: Vec::new(), wake: Vec::new() });
    };
    let mut answer = queue.ask(asked);
    let let_in = s.admit_waiting();
    let got = answer.take();
    if got.is_none() {
        answer.give_up();
    }
    (got, let_in)
}

/// **Vouches for what the client of `x` read so far.** The claim itself holds whoever made `x`;
/// what this client read is covered if `x` is a stream of this engine, as those of [`ask`] are.
/// `None`: the engine's state is lost.
pub fn vouch<
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    T: ServedTarget,
    K: HostKernel<T::B>,
    P: PageReusePolicy,
>(s: &Running<L, R, F, T, K, P>, x: &RequestStream) -> (seen: Option<Tracked<DeviceRecordsSeen>>)
    ensures
        seen is Some == s.whole(),
        seen is Some ==> claimed(*s),
        seen matches Some(w) ==> DeviceRecordsSeen::says(&w@) == s.trace().world,
        seen is Some && x.gate() == s.gate() ==> vouched_for(*s, *x),
{
    proof {
        reveal(RunningSession::stream_read_and_claimed);
    }
    let seen = s.claim_for_stream(x)?;
    proof {
        s.lemma_client_tokens_claimed(*x);
        assert forall|c: OpenConfig| #[trigger] s.opened_for(c) implies checked_for::<L>(
            s.trace().opened.d,
            c,
        ) by {
            let v = lemma_runs_a_checked_plan::<L, R, F, T, K, P>(*s, c);
            assert(is_checked::<L>(s.trace().opened.d, c, v));
        }
    }
    Some(seen)
}

/// **Vouches for what the client of `x` read, though a controller has the session**: Coral's
/// standard engine holds it, and has run as many iterations as it liked, with a controller of which
/// nothing is known. The engine is taken as it is found. What is said is of the session that it
/// holds now; if a controller put another one in its place, the stream is of the gate of the first
/// one, and nothing is said of it.
pub fn vouch_behind<
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    T: ServedTarget,
    K: HostKernel<T::B>,
    P: PageReusePolicy,
    C: Controller<Running<L, R, F, T, K, P>>,
>(e: &Runtime<Running<L, R, F, T, K, P>, C>, x: &RequestStream) -> (seen: Option<
    Tracked<DeviceRecordsSeen>,
>)
    ensures
        e.whole() ==> seen is Some,
        seen is Some ==> claimed(e.executor()),
        seen is Some && x.gate() == e.executor().gate() ==> vouched_for(e.executor(), *x),
{
    proof {
        lemma_engine_says(*e);
    }
    vouch(e.executor_ref(), x)
}

/// Reads what lies there for the client of `x`, up to `most` items, behind `got`.
fn read_on(x: &mut RequestStream, got: &mut Vec<StreamItemWire>, most: usize)
    requires
        old(x).read() == as_read(old(got)@),
    ensures
        final(x).read() == as_read(final(got)@),
        final(x).gate() == old(x).gate() && final(x).request() == old(x).request(),
{
    let mut left = most;
    while left > 0
        invariant
            x.read() == as_read(got@),
            x.gate() == old(x).gate() && x.request() == old(x).request(),
        decreases left,
    {
        let ghost before = got@;
        let Some(w) = x.try_next() else {
            return;
        };
        got.push(w);
        assert(as_read(got@) =~= as_read(before).push(item_of_wire(w)));
        left -= 1;
    }
}

/// **The engine answers one request, alone**: it asks, gets the free request slot of `active`, and
/// makes one step in each record of plan `plan`, `records` of them at the most, until it is over.
/// What comes back is its stream with every item that it gave, and **the engine vouches for them,
/// with no premise left to the caller**: that the session's state is there, that the stream is this
/// engine's own, and which plan ran, are proved in here.
///
/// `None`: the request was refused, or the session refused a call. Nothing is promised of how far
/// it comes: how many tokens there are is tested, not proved.
#[allow(clippy::vec_init_then_push, reason = "Verus has a specification for push")]
pub fn answer_alone<
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    T: ServedTarget,
    K: HostKernel<T::B>,
    P: PageReusePolicy,
>(
    s: &mut Running<L, R, F, T, K, P>,
    active: &mut ServedActiveRequests<WaitingClient>,
    asked: RequestWire,
    plan: u32,
    records: usize,
) -> (r: Option<(RequestStream, Vec<StreamItemWire>)>)
    ensures
        forall|c: OpenConfig| #[trigger] final(s).opened_for(c) == old(s).opened_for(c),
        r matches Some((x, got)) ==> vouched_for(*final(s), x) && x.request() == request_of(asked)
            && x.read() == as_read(got@),
{
    proof {
        reveal(RunningSession::only_step_names_released);
        reveal(RunningSession::deliver_tokens_says);
        reveal(RunningSession::drop_step_says);
    }
    let (answer, let_in) = ask(s, asked);
    let Some(Ok(mut x)) = answer else {
        return None;
    };
    if let_in.requests.is_empty() {
        return None;
    }
    let root = let_in.requests[0].root;
    let slot = BatchExecutor::try_admit_request(s, active, root, 1)?;
    let stores: Vec<StoreIdWire> = Vec::new();
    // Without a store of pages this gives the request the place of its state.
    if BatchExecutor::try_allocate_pages(s, active, slot, stores.as_slice(), (1, 1)).is_none() {
        return None;
    }
    let mut takes: Vec<u32> = Vec::new();
    takes.push(1);
    let mut got: Vec<StreamItemWire> = Vec::new();
    assert(as_read(got@) =~= Seq::<ItemV>::empty());
    let mut ended = false;
    let mut left = records;
    let mut ends = Vec::new();
    while left > 0 && !ended
        invariant
            s.whole() && x.gate() == s.gate(),
            forall|c: OpenConfig| #[trigger] s.opened_for(c) == old(s).opened_for(c),
            x.request() == request_of(asked) && x.read() == as_read(got@),
        decreases left,
    {
        proof {
            reveal(RunningSession::submit_batch_says);
            reveal(RunningSession::wait_and_maybe_submit_says);
            reveal(RunningSession::deliver_completed_tokens_says);
            reveal(RunningSession::deliver_tokens_says);
        }
        active.has_room(slot.0, 1);
        if BatchExecutor::submit_batch(s, active, plan, takes.as_slice(), &mut ends).is_err() {
            return None;
        }
        if BatchExecutor::wait_and_maybe_submit(s, active, None, false, &mut ends).is_err() {
            return None;
        }
        let mut rows = Vec::new();
        if BatchExecutor::deliver_completed_tokens(s, active, &mut rows).is_err() {
            return None;
        }
        ended = !rows.is_empty() && rows[0].ended.is_some();
        let mut wake = Vec::new();
        let _all = s.deliver_tokens(&mut wake);
        read_on(&mut x, &mut got, 2);
        left -= 1;
    }
    // What a client had to wait for.
    let mut wake = Vec::new();
    let _all = s.deliver_tokens(&mut wake);
    read_on(&mut x, &mut got, 2);
    let _dropped = s.drop_step(root);
    let _seen = vouch(&*s, &x)?;
    Some((x, got))
}

} // verus!
