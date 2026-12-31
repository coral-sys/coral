//! **A tiny model ([`Tiny`]) through the start that a server uses** ([`start`]):
//! `coral-runtime-serving` opens and checks everything from plain bytes and starts the session, and
//! the server's own scheduler says what runs next. The config has no store of pages, and the
//! longest request is the model's context.
//!
//! What a server has beside it is not here: no root of its own that Verus has checked, no boot, no
//! HTTP. Its kernels are declared by the test.
use crate::{plans_for, table, Host};
use coral_simulated_backend::backend::{CpuBackend, CpuComm, CpuOpener, CpuRanges};
use coral_server_scheduling_policy::Knobs;
use coral_simulated_driver::device::CpuKernel;
use coral_runtime_execution::NoReuse;
use coral_runtime_table_checks::session_library::SessionLibrary;
use coral_format_tensor::safetensors::Safetensors;
use coral_kernel_host::fill::FillKernel;
use coral_kernel_host::kernel::HostSliceKernel;
use coral_planner_lm::plan::PlanRole;
use coral_plan_ir::data::{DeploymentData, LaunchData};
use coral_plan_ir::plugin::decode::DecodeAt;
use coral_plan_ir::plugin::Library;
use coral_plan_verifier::model_wire::model_of;
use coral_plan_schema::data::{AffineWire, AssertWire, DeploymentWire, LinearWire, SrcWire, VarWire};
use coral_plan_schema::ids::ParamIxWire;
use coral_plan_schema::kernel::{KernelCatalogWire, BatchBucketWire};
use coral_plan_schema::open::{OpenConfig, SessionConfig, WeightBytes};
use coral_plan_schema::token_step::{PromptForm, TokenModel};
use coral_server_worker::wire::tensor::{of_u32s, words};
use coral_server_worker::wire::{
    EndWire, NamedTensorWire, PlanLimits, ReqIdWire, RequestWire, ServerEndReason, StreamItemWire,
    SubmitErrorWire,
};
use coral_server_worker::{SchedulerMetrics, Executor, Clients, Scheduler, BatchScheduler};
use coral_runtime_serving::{NotStarted, PendingAnswer, RequestStream, RunningSession, ServingSession};
use coral_runtime_plugin::plugin::backend::HostKernelIn;
use coral_runtime_plugin::plugin::StepRule;
use coral_runtime_plugin::plugin::target::{NamedDigest, NamedGroup, ServedTarget, TargetRefused};
use coral_runtime_plugin::plugin::checkpoint::pieces::file_digest;
use coral_test_plans::{checkpoint, made_up, read};
use std::collections::BTreeMap;
use std::marker::PhantomData;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

/// The operators of what `M` links.
type Ops<M> = <<M as Tiny>::Library as Library>::Ops;

/// A tiny model as [`start`] takes it. It keeps states and no pages.
pub trait Tiny: Sized + 'static {
    /// What a deployment of it links.
    type Library: SessionLibrary;
    /// Its step rule.
    type Rule: StepRule<<Self::Library as Library>::Ops>;
    /// The name that the session has.
    const NAME: &'static str;

    /// The model as a server takes it.
    ///
    /// # Errors
    /// What the model's reader refuses.
    fn model() -> Result<TokenModel, String>;

    /// The `n` numbers of the tensor `name`.
    fn numbers(name: &str, n: u64) -> Vec<f32>;

    /// Coral's kernels and its own, for plans of the sizes `classes`.
    fn catalog(classes: &[BatchBucketWire]) -> KernelCatalogWire;

    /// Its own kernels, by code digest, as the test wants them ([`crate::watch`]).
    fn kernels() -> Vec<([u8; 32], CpuKernel)>;
}

/// One simulated CPU device, which needs no file, with the kernels of `M`.
pub struct Cpu<M>(PhantomData<M>);

impl<M: Tiny> ServedTarget for Cpu<M> {
    type B = CpuBackend;
    type Comm = CpuComm;
    type Opener = CpuOpener;
    type Join = ();
    type Files = ();

    fn check(
        &self,
        given: Vec<NamedGroup>,
        at: &[u32],
    ) -> Result<((), Vec<NamedDigest>), TargetRefused> {
        if given.is_empty() && at == [0] {
            Ok(((), vec![]))
        } else {
            Err(TargetRefused::Device {
                why: "one simulated device, and no file".into(),
                held: None,
            })
        }
    }

    fn openers(
        &self,
        (): (),
        _: &DeploymentData,
        _: &[u32],
        _: u32,
    ) -> Result<Vec<CpuOpener>, TargetRefused> {
        static HANDLES: AtomicU64 = AtomicU64::new(0);
        let ranges = CpuRanges {
            host_first: 1 << 32,
            host_size: 1 << 28,
            dev_first: 1 << 34,
            dev_size: 1 << 28,
        };
        Ok(vec![CpuOpener {
            number: HANDLES.fetch_add(1, Ordering::Relaxed),
            table: table(M::kernels()),
            ranges,
        }])
    }

    fn has_code(_: &CpuBackend, l: &LaunchData) -> bool {
        <[u8; 32]>::try_from(l.digest.as_slice())
            .is_ok_and(|d| table(M::kernels()).get(&d).is_some())
    }
}

type Running<M> =
    RunningSession<<M as Tiny>::Library, <M as Tiny>::Rule, Safetensors, Cpu<M>, Host, NoReuse>;

/// A request that was not refused: the session has let it in, or will.
pub struct Client {
    /// Its name, if it was let in at once.
    name: Option<ReqIdWire>,
    answer: PendingAnswer,
    stream: Option<RequestStream>,
    tokens: Vec<u32>,
    end: Option<EndWire>,
}

impl Client {
    /// Whether the session has not let it in yet. One that is in may still wait for a request slot.
    pub fn waits(&self) -> bool {
        self.stream.is_none()
    }

    /// Takes what came since the last look.
    ///
    /// # Panics
    /// Where the session refused it after it waited.
    pub fn read(&mut self) {
        if self.stream.is_none() {
            self.stream = self
                .answer
                .take()
                .map(|a| a.unwrap_or_else(|e| panic!("refused after it waited: {e:?}")));
        }
        while let Some(item) = self.stream.as_mut().and_then(RequestStream::try_next) {
            match item {
                StreamItemWire::Chunk(x) => {
                    self.tokens.extend(
                        words(&x.data)
                            .expect("words")
                            .map(|w| u32::try_from(w).expect("a word")),
                    );
                }
                StreamItemWire::End(e) => self.end = Some(e),
            }
        }
    }

    /// What its client got, and whether its stream ended as it should.
    pub fn heard(&self) -> (Vec<u32>, bool) {
        (self.tokens.clone(), self.end == Some(EndWire::Done))
    }
}

/// A session that serves, with the server's own scheduler.
pub struct Server<M: Tiny> {
    session: Running<M>,
    scheduler: BatchScheduler<Running<M>>,
    nobody_sleeps: Clients,
    served: Vec<ReqIdWire>,
}

impl<M: Tiny> Server<M> {
    /// The most tokens of one request, as the session tells its clients.
    pub fn longest(&self) -> u64 {
        self.session
            .model_info()
            .expect("a session")
            .max_request_tokens
    }

    /// Asks for `most` tokens after `prompt`, the likeliest each time, and runs one iteration.
    ///
    /// # Errors
    /// What the session refuses it for. One that waits is not refused.
    pub fn ask(&mut self, prompt: &[u32], most: u32) -> Result<Client, SubmitErrorWire> {
        let named = |name: &str, w: &[u32]| NamedTensorWire {
            name: name.into(),
            data: of_u32s(w),
        };
        let params = vec![
            named("max_new", &[most]),
            named("sampling", &[0, 0, 1f32.to_bits(), 0]),
        ];
        let queue = self.session.intake().expect("a queue");
        let before = self.served.clone();
        let mut answer = queue.ask(RequestWire {
            inputs: vec![named("prompt", prompt)],
            params,
            rule: 0,
            label: 0,
        });
        self.schedule();
        let stream = answer.take().transpose()?;
        let new = self.served.iter().find(|q| !before.contains(q)).copied();
        Ok(Client {
            name: new.filter(|_| stream.is_some()),
            answer,
            stream,
            tokens: vec![],
            end: None,
        })
    }

    /// [`Self::ask`] by a client who asks again while the session has as many live requests as it
    /// may. Each time runs one iteration.
    ///
    /// # Panics
    /// Where the session refuses it for anything else, or has no room for it after 2,000
    /// iterations.
    pub fn ask_until_let_in(&mut self, prompt: &[u32], most: u32) -> Client {
        for _ in 0..2_000 {
            match self.ask(prompt, most) {
                Ok(client) => return client,
                Err(SubmitErrorWire::Busy) => {}
                Err(e) => panic!("refused: {e:?}"),
            }
        }
        panic!("no room for it");
    }

    /// The client of `c`, which was let in at once, leaves in the middle.
    ///
    /// # Panics
    /// Where it waits, or has ended.
    pub fn leave(&mut self, c: Client) {
        let name = c.name.expect("it was let in");
        assert!(self.session.is_live(name), "it has not ended");
        self.session.end_request(name, ServerEndReason::Cancelled);
        self.schedule();
    }

    /// One iteration, as the server's loop gives it: the session lets in whom it has room for, and
    /// the scheduler says what runs next.
    pub fn schedule(&mut self) {
        let (on, gone): (Vec<_>, Vec<_>) = self
            .served
            .drain(..)
            .partition(|q| self.session.is_live(*q));
        self.served = on;
        let new = self.session.admit_waiting().roots();
        self.served.extend(
            new.iter()
                .map(|root| self.session.request_of(*root).expect("the root's request")),
        );
        self.scheduler
            .schedule(&mut self.session, &self.nobody_sleeps, new, &gone)
            .expect("the session goes on");
    }

    /// Iterations until each of `cs` has ended.
    pub fn whole(&mut self, cs: &mut [Client]) {
        for _ in 0..2_000 {
            cs.iter_mut().for_each(Client::read);
            self.schedule();
            if cs.iter().all(|c| c.end.is_some()) {
                return;
            }
        }
        panic!("some request has no end");
    }

    /// What the scheduler counted for the server.
    pub fn counts(&self) -> Arc<SchedulerMetrics> {
        self.scheduler.counts().expect("it counts")
    }

    /// Ends the session.
    pub fn close(mut self) {
        self.session.shutdown(ServerEndReason::Stopped);
        assert!(self.session.close().is_ok(), "the close");
    }
}

/// Adds to the contract of each kernel of `d` that runs on the device the range of each of its
/// launch's parameters, over all the plans that run it. The planner leaves these ranges to the
/// kernels, and the CPU's kernels leave them to whoever builds the plan. It does what
/// `tiny::paged::state_ranges` of coral-test-plans does, on the plan's wire form.
fn state_ranges(d: &mut DeploymentWire) {
    let mut ranges: BTreeMap<u64, Vec<(i64, i64)>> = BTreeMap::new();
    for plan in &d.plans {
        for u in &plan.units {
            let all = ranges
                .entry(u.contract.0)
                .or_insert_with(|| plan.frame.params.clone());
            for (a, b) in all.iter_mut().zip(&plan.frame.params) {
                *a = (a.0.min(b.0), a.1.max(b.1));
            }
        }
    }
    let at_least_0 = |constant: i64, times: i64, p: u64| AssertWire::AllHold {
        rank: 0,
        bounds: vec![],
        guards: vec![],
        conclusion: AffineWire {
            linear: LinearWire {
                constant,
                terms: vec![(times, VarWire::Param(ParamIxWire(p)))],
                stride_terms: vec![],
            },
            words: vec![],
        },
    };
    for (c, of) in ranges {
        let event = &mut d.contracts[c as usize].events[0];
        if !event
            .launches
            .iter()
            .any(|l| l.peer.is_none() && l.device == 1)
        {
            continue;
        }
        let said: Vec<_> = (0..)
            .zip(of)
            .flat_map(|(p, (lo, hi))| [at_least_0(hi, -1, p), at_least_0(-lo, 1, p)])
            .collect();
        for u in d
            .plans
            .iter_mut()
            .flat_map(|p| &mut p.units)
            .filter(|u| u.contract.0 == c)
        {
            u.int_srcs[0]
                .srcs
                .extend(said.iter().map(|_| SrcWire::Args));
        }
        event.int_pre.extend(said);
    }
}

/// The rows of a page, as the scheduler counts them. The session has no store of pages, so any
/// number does.
const PAGE: u32 = 4;

/// The session of the tiny model `M`.
pub type SessionOf<M> =
    RunningSession<<M as Tiny>::Library, <M as Tiny>::Rule, Safetensors, Cpu<M>, Host, NoReuse>;

/// The session alone, as `edit` leaves its config, with units for `slots` requests, and the size of
/// each plan that serves. A prompt goes in one token a record.
///
/// # Errors
/// What Coral's start refuses.
///
/// # Panics
/// Where the model or its plans are wrong.
pub fn session_of<M: Tiny, I, J: 'static>(
    slots: u32,
    edit: impl FnOnce(&mut SessionConfig),
) -> Result<(SessionOf<M>, Vec<Option<PlanLimits>>), NotStarted>
where
    <M::Library as Library>::Decodes: DecodeAt<Ops<M>, M::Rule, I>,
    Host: HostKernelIn<CpuBackend, Ops<M>, <M::Library as Library>::Codecs, J>,
{
    session_for::<M, I, J>(slots, PromptForm::OneToken, edit)
}

/// [`session_of`], where prompts go in as `prompt` says.
fn session_for<M: Tiny, I, J: 'static>(
    slots: u32,
    prompt: PromptForm,
    edit: impl FnOnce(&mut SessionConfig),
) -> Result<(SessionOf<M>, Vec<Option<PlanLimits>>), NotStarted>
where
    <M::Library as Library>::Decodes: DecodeAt<Ops<M>, M::Rule, I>,
    Host: HostKernelIn<CpuBackend, Ops<M>, <M::Library as Library>::Codecs, J>,
{
    let m = M::model().unwrap_or_else(|e| panic!("the model: {e}"));
    let built = plans_for(&m, M::catalog, slots.into(), prompt)
        .unwrap_or_else(|e| panic!("the plans: {e}"))
        .built;
    assert!(built.stores.is_empty(), "no store of pages");
    let mut plan = built.deployment;
    state_ranges(&mut plan);
    let origins = made_up::origins(&read::checked(&plan))
        .unwrap_or_else(|e| panic!("the made-up kernels: {e}"));
    let load = built
        .plans
        .iter()
        .position(|p| p.role == PlanRole::Load)
        .expect("a load plan") as u64;
    let sizes = built.plans.iter().map(|p| match &p.role {
        PlanRole::Serving(c) => Some(PlanLimits {
            max_requests: c.requests,
            max_steps: c.tokens,
            takes_silent_steps: p.has_pick_table,
            max_proposed_tokens: p.draft_tokens,
            takes_prompts: p.takes_prompts,
            takes_answers: true,
        }),
        _ => None,
    });
    let sizes = sizes.collect();
    let mut session = SessionConfig {
        name: M::NAME.as_bytes().to_vec(),
        stores: vec![],
        max_request_tokens: m.max_context_tokens,
        store_by_cache: vec![],
        max_live_requests: 8,
        max_unread_outputs: 64,
        max_submissions_in_flight: 1,
        side_by_side_tokens: 0,
        max_pinned_host_bytes: 1 << 30,
        max_remembered_aux_inputs: 16,
        salt: 3,
        // The request slots have the units of its states between them.
        request_slots: slots.into(),
        host_cache_sizes: Default::default(),
    };
    edit(&mut session);
    let sources = model_of(m.reference.data.clone()).weights;
    let long = |name: &str| -> u64 {
        let mut tensors = sources.iter().flat_map(|w| &w.tensors);
        tensors
            .find(|t| t.name == name)
            .expect("a tensor")
            .shape
            .iter()
            .product()
    };
    let (header, data) = checkpoint::file(&sources, |name| M::numbers(name, long(name)));
    let pin = file_digest(&[&header[..], &data[..]].concat());
    let open = OpenConfig {
        model: m.reference.data,
        plan,
        declaration_origins: origins,
        weights: vec![WeightBytes {
            name: "model.safetensors".into(),
            header,
            data,
            digest: pin,
        }],
        files: vec![],
        load_plan: load,
        input_token_shape: vec![],
        argument_places: vec![],
        devices: vec![0],
        host_memory_bytes: 1 << 30,
        step_limit_secs: 60,
        checkpoint_check_threads: 1,
    };
    let kernel = Host {
        first: HostSliceKernel,
        second: FillKernel,
    };
    let opened: ServingSession<M::Library, M::Rule, Safetensors, Cpu<M>, Host> =
        ServingSession::open::<I, J>(open, Cpu(PhantomData), kernel)
            .unwrap_or_else(|e| panic!("it did not open: {e:?}"));
    Ok((opened.running_on_one::<NoReuse>(session, ())?, sizes))
}

/// **Starts the tiny model for at most `slots` requests at once**, as `edit` leaves its config.
/// Without an edit the longest request is the model's context. A prompt goes in one token a record.
///
/// # Errors
/// What the checked start refuses.
#[allow(
    clippy::result_large_err,
    reason = "a refusal is built once, when the session starts, and ends it"
)]
pub fn start<M: Tiny, I, J: 'static>(
    slots: u32,
    edit: impl FnOnce(&mut SessionConfig),
) -> Result<Server<M>, NotStarted>
where
    <M::Library as Library>::Decodes: DecodeAt<Ops<M>, M::Rule, I>,
    Host: HostKernelIn<CpuBackend, Ops<M>, <M::Library as Library>::Codecs, J>,
{
    start_with::<M, I, J>(slots, 1, edit)
}

/// [`start`], where one request takes at most `piece` tokens of its prompt a record. With 1 the
/// plans are those of one token a request.
///
/// # Errors
/// What the checked start refuses.
#[allow(
    clippy::result_large_err,
    reason = "a refusal is built once, when the session starts, and ends it"
)]
pub fn start_with<M: Tiny, I, J: 'static>(
    slots: u32,
    piece: u32,
    edit: impl FnOnce(&mut SessionConfig),
) -> Result<Server<M>, NotStarted>
where
    <M::Library as Library>::Decodes: DecodeAt<Ops<M>, M::Rule, I>,
    Host: HostKernelIn<CpuBackend, Ops<M>, <M::Library as Library>::Codecs, J>,
{
    let prompt = if piece > 1 {
        PromptForm::Pieces
    } else {
        PromptForm::OneToken
    };
    let (mut session, sizes) = session_for::<M, I, J>(slots, prompt, edit)?;
    let places = u32::try_from(session.model_info().expect("a session").max_request_tokens)
        .expect("a small context");
    let knobs = Knobs {
        chunk: piece,
        page: PAGE,
        grain: 1,
        steps_per_batch: 1,
        pages_at_once: 8,
        token_from_host: true,
        token_from_gpu: false,
        depth: 1,
        places,
        // What the server's boot counts without a store of pages (`pages_for_scheduler`,
        // server/startup/src/live.rs, not public): each request slot has the pages of the longest
        // request.
        pages: slots * places.div_ceil(PAGE),
        window: None,
    };
    let request_slots = u16::try_from(slots).expect("few requests");
    let scheduler = BatchScheduler::new(sizes, knobs, request_slots)
        .and_then(|scheduler| scheduler.opened(&mut session));
    let scheduler = scheduler.unwrap_or_else(|e| panic!("the scheduler: {e}"));
    Ok(Server {
        session,
        scheduler,
        nobody_sleeps: Clients::default(),
        served: vec![],
    })
}
