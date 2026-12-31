//! **What a client got is covered by the release claim, as a caller of `coral-runtime-serving` can
//! say it.** The caller knows its own `OpenConfig`, its own two requests and the items that were
//! returned to it. It sees that crate from outside, its closed names shut. It asks for both, lets
//! the session work, reads what lies there for each, and proves with nothing assumed: the session's
//! own trace, whose world somebody saw, was read from the files that the caller gave, has the
//! caller's own question under each request's number, and tells exactly the items that the caller
//! holds.
//!
//! The session is lent with `&mut`, and a record that goes and comes back stands between the asking
//! and the reading: a version in which no item can have been read proves little.
use coral_runtime_execution::session::control::{PageReusePolicy};
use coral_runtime_table_checks::session_library::SessionLibrary;
use coral_runtime_executor::BatchExecutor;
use coral_plan_schema::open::OpenConfig;
#[cfg(verus_keep_ghost)]
use coral_plan_devices::declared::all_declared;
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::{model_wire::same_model, verify::VerifiedDeployment};
#[cfg(verus_keep_ghost)]
use coral_runtime_serving::opened::{read_as, read_from};
#[cfg(verus_keep_ghost)]
use coral_runtime_serving::{request_of, item_of_wire};
#[cfg(verus_keep_ghost)]
use coral_runtime_serving::claim::claimed;
use coral_runtime_serving::{RequestStream, RunningSession};
use coral_runtime_plugin::plugin::backend::HostKernel;
use coral_runtime_plugin::plugin::checkpoint::CheckpointFormat;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::checkpoint::file::CheckpointFile;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::serving::seal::declared_of;
use coral_runtime_plugin::plugin::serving::seen::DeviceRecordsSeen;
use coral_runtime_plugin::plugin::target::ServedTarget;
use coral_runtime_plugin::plugin::StepRule;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::session::{calls_ok, kernel_assumption, run_of, execution_assumptions};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::{read_run, reads_own, client_may_have_read, ItemV};
#[cfg(verus_keep_ghost)]
use coral_spec::claim::{release_claim, run_serves};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::Served;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{contracts_declared, physical_safety_holds};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::emissions_explained::serve_holds::serve_holds;
use coral_runtime_serving::ServedActiveRequests;
use coral_runtime_requests::{RequestWire, StreamItemWire, WaitingClient};
use vstd::prelude::*;

verus! {

/// The items that a caller holds, as the claim says them.
pub open spec fn as_claimed(got: Seq<StreamItemWire>) -> Seq<ItemV> {
    got.map_values(|w: StreamItemWire| item_of_wire(w))
}

/// **Each call that a GPU was sent is a launch of the plan, sent once, and each unit of the plan is
/// the host's work, a checked copy or an instance of a declaration of the library's own kernels**,
/// on no condition: the two sentences are lines of the claim (`calls_ok`, `contracts_declared`),
/// and which contracts the second means is what verified startup found (`all_declared`). That a
/// kernel does what its declaration says is not said here: that is trusted
/// (`docs/guarantee/50-trust.md`).
pub proof fn lemma_each_call_is_declared<
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    T: ServedTarget,
    K: HostKernel<T::B>,
    P: PageReusePolicy,
>(s: RunningSession<L, R, F, T, K, P>, c: OpenConfig, w: Served) -> (v: VerifiedDeployment<
    'static,
    L,
>)
    requires
        claimed(s, c),
        run_of(s.trace(), w),
    ensures
        same_model(c.model, v.model()) && s.trace().opened.d == v.raw().den(),
        all_declared::<L>(v.raw()) && (s.trace().opened.declared, s.trace().opened.placing)
            == declared_of::<L>(v.raw()),
        contracts_declared(s.trace().opened.d, s.trace().opened.declared),
        calls_ok(s.trace().opened.d, w.r),
{
    reveal(claimed);
    let (o, at) = (
        s.trace().opened,
        (
            s.execution_state().startup().spec_rule_index(),
            s.execution_state().startup().step_rule(),
        ),
    );
    reveal(read_from);
    reveal(read_as);
    let (v, files) = choose|
        v: VerifiedDeployment<'static, L>,
        files: (Seq<CheckpointFile<F>>, Seq<[u8; 32]>),
    | #[trigger]
        read_as::<L, R, F>(o, c, v, at, files);
    reveal(release_claim);
    reveal(run_serves);
    v
}

/// **What the claim still takes for true, by name.** For any run `w` that the trace of `s` can be:
/// - if the execution assumptions hold (`execution_assumptions`: each has an entry in
///   `core/spec/premises`), the run was physically safe;
/// - if the kernel assumption holds too (`kernel_assumption`), the values are the reference's
///   (`serve_holds`).
///
/// The claim has no other condition: that by the graph of steps each request reads its own values
/// alone (`reads_own`), and whose words were delivered to each client (`covered`), rest on none.
/// The caller itself asks one thing, that `s` was opened for `c`, which verified startup ensures.
/// That the drivers write their records down truthfully, and that Verus is right, are trusted
/// beside it (`docs/guarantee/50-trust.md`).
pub proof fn lemma_what_is_still_assumed<
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    T: ServedTarget,
    K: HostKernel<T::B>,
    P: PageReusePolicy,
>(s: RunningSession<L, R, F, T, K, P>, c: OpenConfig, w: Served)
    requires
        claimed(s, c),
        run_of(s.trace(), w),
    ensures
        ({
            let (t, o, r) = (s.trace(), s.trace().opened, read_run(s.trace(), w).r);
            &&& forall|k: int| o.rules.contains_key(k) ==> #[trigger] reads_own(t, w, k)
            &&& execution_assumptions(t, w.r) ==> physical_safety_holds(o.d, r)
            &&& execution_assumptions(t, w.r) && kernel_assumption(t, w.r) ==> serve_holds(
                o.sem,
                o.d,
                r,
            )
        }),
{
    reveal(claimed);
    reveal(release_claim);
    reveal(run_serves);
}

/// **What the client who asked `asked` and holds `got` was told**: that trace has its question
/// under its request's number, and `got` is what the trace tells for it, from the first item on,
/// none left out. If the last of them is an end, the trace holds no more (`client_may_have_read`).
/// A client that holds nothing yet has its question there too.
pub open spec fn covered<
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    T: ServedTarget,
    K: HostKernel<T::B>,
    P: PageReusePolicy,
>(
    s: RunningSession<L, R, F, T, K, P>,
    x: RequestStream,
    asked: RequestWire,
    got: Seq<StreamItemWire>,
) -> bool {
    let t = s.trace();
    t.asked.contains_key(x.req()) && t.asked[x.req()] == request_of(asked) && client_may_have_read(
        t,
        x.req(),
        as_claimed(got),
    )
}

/// **One client**: its stream, all that it read from it, and what it asked.
pub struct OneClient {
    /// Its stream.
    pub stream: RequestStream,
    /// Every item that it read, in order.
    pub got: Vec<StreamItemWire>,
    /// What it asked.
    pub asked: Ghost<RequestWire>,
}

impl OneClient {
    /// It holds all that was read from its stream, which answers what it asked.
    pub open spec fn right(&self) -> bool {
        self.stream.read() == as_claimed(self.got@) && self.stream.request() == request_of(
            self.asked@,
        )
    }

    /// The client that asked `asked` and was given `stream`, from which nothing was read.
    pub fn new(stream: RequestStream, asked: Ghost<RequestWire>) -> (r: Self)
        requires
            stream.read() == Seq::<ItemV>::empty() && stream.request() == request_of(asked@),
        ensures
            r.right() && r.stream == stream && r.asked == asked && r.got@.len() == 0,
    {
        let got: Vec<StreamItemWire> = Vec::new();
        assert(as_claimed(got@) =~= Seq::<ItemV>::empty());
        OneClient { stream, got, asked }
    }

    /// Reads on: `most` items, or what lies there now if that is less.
    pub fn hear(&mut self, most: usize)
        requires
            old(self).right(),
        ensures
            final(self).right() && final(self).asked == old(self).asked,
            final(self).stream.gate() == old(self).stream.gate() && final(self).stream.req() == old(
                self,
            ).stream.req(),
    {
        let mut left = most;
        while left > 0
            invariant
                self.right() && self.asked == old(self).asked,
                self.stream.gate() == old(self).stream.gate() && self.stream.req() == old(
                    self,
                ).stream.req(),
            decreases left,
        {
            let ghost before = self.got@;
            let Some(w) = self.stream.try_next() else {
                return;
            };
            self.got.push(w);
            assert(as_claimed(self.got@) =~= as_claimed(before).push(item_of_wire(w)));
            left -= 1;
        }
    }

    /// **What it holds now is covered**, whatever was done with the session `s` since it asked, if
    /// its stream is of the gate of `s`. None: the state of `s` is lost.
    #[allow(clippy::type_complexity, reason = "the session with each of its plugins")]
    pub fn claims<
        L: SessionLibrary,
        R: StepRule<L::Ops>,
        F: CheckpointFormat,
        T: ServedTarget,
        K: HostKernel<T::B>,
        P: PageReusePolicy,
    >(&self, s: &RunningSession<L, R, F, T, K, P>, Ghost(c): Ghost<OpenConfig>) -> (seen: Option<
        Tracked<DeviceRecordsSeen>,
    >)
        requires
            self.right() && s.opened_for(c) && self.stream.gate() == s.gate(),
        ensures
            seen is Some == s.whole(),
            seen matches Some(w) ==> claimed(*s, c) && covered(
                *s,
                self.stream,
                self.asked@,
                self.got@,
            ) && DeviceRecordsSeen::says(&w@) == s.trace().world,
    {
        proof {
            reveal(claimed);
            reveal(RunningSession::stream_read_and_claimed);
        }
        let seen = s.claim_for_stream(&self.stream)?;
        proof {
            s.lemma_client_tokens_claimed(self.stream);
            let _of = s.lemma_opened_from(c);
        }
        Some(seen)
    }
}

/// **The caller.** Two clients ask; the session lets them in, and a record of their request slots
/// goes and comes back; each reads what lies there; what each holds is covered; and the two were
/// served as two requests. None: the session's state is lost, or one of the two was not let in.
#[allow(clippy::type_complexity, reason = "what the caller holds of each client, and the witness")]
pub fn reach<
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    T: ServedTarget,
    K: HostKernel<T::B>,
    P: PageReusePolicy,
>(
    s: &mut RunningSession<L, R, F, T, K, P>,
    Ghost(c): Ghost<OpenConfig>,
    asked: (RequestWire, RequestWire),
    active_requests: &mut ServedActiveRequests<WaitingClient>,
    plan: u32,
    takes: &[u32],
) -> (r: Option<(OneClient, OneClient, Tracked<DeviceRecordsSeen>)>)
    requires
        old(s).opened_for(c),
    ensures
        r matches Some((a, b, w)) ==> {
            &&& claimed(*final(s), c)
            &&& covered(*final(s), a.stream, asked.0, a.got@) && covered(
                *final(s),
                b.stream,
                asked.1,
                b.got@,
            )
            &&& a.stream.req() != b.stream.req()
            &&& DeviceRecordsSeen::says(&w@) == final(s).trace().world
        },
{
    proof {
        reveal(RunningSession::intake_says);
        reveal(RunningSession::admit_waiting_says);
        reveal(RunningSession::submit_batch_says);
        reveal(RunningSession::wait_and_maybe_submit_says);
        reveal(RunningSession::deliver_completed_tokens_says);
    }
    let ghost (r0, r1) = asked;
    let front = s.intake()?;
    let mut one = front.ask(asked.0);
    let mut two = front.ask(asked.1);
    let _let_in = s.admit_waiting();
    let (Some(Ok(mut x)), Some(Ok(y))) = (one.take(), two.take()) else {
        return None;
    };
    x.apart(&y);
    let (mut a, mut b) = (OneClient::new(x, Ghost(r0)), OneClient::new(y, Ghost(r1)));
    let mut ends = Vec::new();
    let _went = BatchExecutor::submit_batch(s, active_requests, plan, takes, &mut ends);
    let _back = BatchExecutor::wait_and_maybe_submit(s, active_requests, None, false, &mut ends);
    let mut js = Vec::new();
    let _told = BatchExecutor::deliver_completed_tokens(s, active_requests, &mut js);
    a.hear(1000);
    b.hear(1000);
    let seen = a.claims(&*s, Ghost(c))?;
    let _same = b.claims(&*s, Ghost(c));
    Some((a, b, seen))
}

} // verus!
