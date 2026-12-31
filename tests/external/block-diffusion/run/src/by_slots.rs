//! **The calls of a server for this model.** Coral's server sends steps by request slots
//! (`BatchExecutor`), and no such call names a step: whom a round follows the slots know. The same
//! model, plans and kernels go through the start that a server uses ([`open`]), and a scheduler's
//! calls are in [`Slots`].
use crate::model::{numbers, planned, reference, table, Words};
use crate::{carried, device, words as words_of, Library};
use coral_simulated_backend::backend::{CpuBackend, CpuComm, CpuOpener};
use coral_simulated_driver::device::KernelTable;
use coral_format_tensor::safetensors::Safetensors;
use coral_kernel_host::fill::FillKernel;
use coral_planner_block_diffusion::plan::{INPUT_PLAN, LOAD_PLAN, ROUND_PLAN};
use coral_plan_ir::data::{DeploymentData, LaunchData};
use coral_plan_verifier::from_wire::deployment_of;
use coral_plan_verifier::model_wire::model_of;
use coral_plan_schema::data::DeploymentWire;
use coral_plan_schema::model::ModelWire;
use coral_plan_schema::open::{OpenConfig, OpenRefusedWire, SessionConfig, WeightBytes};
use coral_policy_prefix_cache::{RadixCache, RadixConfig};
use coral_server_worker::wire::{
    WaitingClient, EndWire, InvocationIdWire, IntKind, NamedTensorWire, BatchRefusedWire,
    PageEndWire, ReqIdWire, RequestSlot, StoreIdWire, RequestWire, BatchedRequestResultWire,
    ServerEndReason, StepIdWire, StreamItemWire, TensorCodecWire, TensorDataWire,
};
use coral_server_worker::{BatchExecutor, FollowingSubmission};
use coral_runtime_serving::{
    file_digest, RequestStream, RunningSession, ServedActiveRequests, ServingSession,
    MultiGpuLimits, TensorCodec, WordKindData,
};
use coral_runtime_plugin::plugin::target::{NamedDigest, NamedGroup, ServedTarget, TargetRefused};
use coral_test_plans::block::REQUESTS;
use coral_test_plans::{checkpoint, made_up};
use external_block_library::Rounds;

/// One simulated CPU device with these kernels, which needs no file.
pub struct OneCpu(pub fn() -> KernelTable);

impl ServedTarget for OneCpu {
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
        Ok(vec![device((self.0)())])
    }

    fn has_code(_: &CpuBackend, l: &LaunchData) -> bool {
        // The kernels of either form of the model.
        let tables = [table(), crate::several::table()];
        let has = |d: [u8; 32]| tables.iter().any(|t| t.get(&d).is_some());
        <[u8; 32]>::try_from(l.digest.as_slice()).is_ok_and(has)
    }
}

/// A model with its plans, as a server's start takes them.
pub struct Model {
    /// How wide the words of a prompt are.
    pub words: Words,
    /// The model.
    pub data: ModelWire,
    /// Its plans.
    pub plan: DeploymentWire,
    /// The plan that loads the weights.
    pub load_plan: u64,
    /// The tensors of its checkpoint, by name.
    pub numbers: Vec<(String, Vec<f32>)>,
}

/// The session as a server has it.
pub type Session = RunningSession<Library, Rounds, Safetensors, OneCpu, FillKernel, RadixCache>;

/// A request that was let in.
pub struct LetIn {
    /// Its name.
    pub name: ReqIdWire,
    /// Its root.
    pub root: StepIdWire,
    /// Its answer, as its client holds it.
    pub stream: RequestStream,
}

/// Opens the model, for prompts of `words`, through the start that a server uses.
///
/// # Panics
/// Where the start refuses it.
pub fn open(words: Words) -> Session {
    try_open(words, |_| ()).unwrap_or_else(|why| panic!("no session: {why:?}"))
}

/// The same with a session config that `change` changed.
///
/// # Errors
/// Why no session started.
///
/// # Panics
/// Where the target itself does not open.
pub fn try_open(
    words: Words,
    change: impl FnOnce(&mut SessionConfig),
) -> Result<Session, Box<OpenRefusedWire>> {
    try_open_on(OneCpu(table), words, change)
}

/// The same on `device`.
///
/// # Errors
/// Why no session started.
///
/// # Panics
/// Where the target itself does not open.
pub fn try_open_on(
    device: OneCpu,
    words: Words,
    change: impl FnOnce(&mut SessionConfig),
) -> Result<Session, Box<OpenRefusedWire>> {
    let model = Model {
        words,
        data: reference(words).data,
        plan: planned(words).data,
        load_plan: LOAD_PLAN as u64,
        numbers: vec![],
    };
    try_open_model(device, model, change)
}

/// The same of the model `model`. A tensor that it does not list has Coral's numbers ([`numbers`]).
///
/// # Errors
/// Why no session started.
///
/// # Panics
/// Where the target itself does not open.
pub fn try_open_model(
    device: OneCpu,
    model: Model,
    change: impl FnOnce(&mut SessionConfig),
) -> Result<Session, Box<OpenRefusedWire>> {
    let Model {
        words,
        data: model,
        plan,
        load_plan,
        numbers: own,
    } = model;
    let numbers = |name: &str| {
        let of = own.iter().find(|(n, _)| n == name);
        of.map_or_else(|| numbers(name), |(_, values)| values.clone())
    };
    let origins = made_up::origins(&deployment_of(plan.clone()))
        .unwrap_or_else(|e| panic!("the kernels: {e}"));
    let (header, data) = checkpoint::file(&model_of(model.clone()).weights, numbers);
    let pin = file_digest(&[&header[..], &data[..]].concat());
    let c = OpenConfig {
        model,
        plan,
        declaration_origins: origins,
        weights: vec![WeightBytes {
            name: "model.safetensors".into(),
            header,
            data,
            digest: pin,
        }],
        files: vec![],
        load_plan,
        input_token_shape: vec![],
        argument_places: vec![],
        devices: vec![0],
        host_memory_bytes: 1 << 30,
        step_limit_secs: 60,
        checkpoint_check_threads: 1,
    };
    let mut session = SessionConfig {
        name: b"block-tiny".to_vec(),
        stores: vec![],
        max_request_tokens: 64,
        store_by_cache: vec![],
        max_live_requests: 8,
        max_unread_outputs: 8,
        max_submissions_in_flight: 1,
        side_by_side_tokens: 0,
        max_pinned_host_bytes: 1 << 30,
        max_remembered_aux_inputs: 16,
        salt: 3,
        request_slots: REQUESTS,
        host_cache_sizes: Default::default(),
    };
    change(&mut session);
    let opened = ServingSession::<Library, Rounds, Safetensors, OneCpu, FillKernel>::open::<_, ()>(
        c, device, FillKernel,
    );
    let opened = opened.unwrap_or_else(|e| panic!("it did not open: {e:?}"));
    let one = MultiGpuLimits {
        depth: 1,
        feed: false,
    };
    let cache = RadixConfig::try_new(16, 4).ok();
    let running =
        opened.running::<RadixCache>(session, TensorCodec::Int(carried(&[], words).0), cache, one);
    running.map_err(|n| Box::new(n.why))
}

/// A request for the block behind `prompt`, whose words are `words`, is let in.
///
/// # Panics
/// Where it is refused.
pub fn ask(session: &mut Session, prompt: &[i64], words: Words) -> LetIn {
    let (kind, bytes) = carried(prompt, words);
    let kind = if matches!(kind, WordKindData::U32) {
        IntKind::U32
    } else {
        IntKind::I64
    };
    let data = TensorDataWire {
        codec: TensorCodecWire::Int(kind),
        shape: vec![prompt.len() as u64],
        bytes,
    };
    let input = NamedTensorWire {
        name: "prompt".into(),
        data,
    };
    let queue = session.intake().expect("a queue");
    let mut answer = queue.ask(RequestWire {
        inputs: vec![input],
        params: vec![],
        rule: 0,
        label: 0,
    });
    let root = *session.admit_waiting().roots().first().expect("a root");
    let stream = answer
        .take()
        .expect("an answer")
        .unwrap_or_else(|e| panic!("the request is refused: {e:?}"));
    LetIn {
        name: session.request_of(root).expect("the root's request"),
        root,
        stream,
    }
}

/// **The request slots of a server that serves several requests**, as its scheduler has them. It
/// names a slot and how many steps it makes, and never a step: whom a step follows the slots know.
pub struct Slots {
    active: ServedActiveRequests<WaitingClient>,
    /// The steps that the last record gave out as the ends of pages.
    pub ends: Vec<PageEndWire>,
}

impl Slots {
    /// `count` slots, all free, for `depth` records on their way. A page is said to have `cells`
    /// rows, though the model keeps none.
    ///
    /// # Panics
    /// Where the session gives no request slots at all.
    pub fn new(session: &Session, count: u16, depth: usize, cells: u32) -> Self {
        Slots {
            active: session
                .new_active_requests(depth, 1, count, cells)
                .expect("request slots"),
            ends: vec![],
        }
    }

    /// `asked` gets a slot, or `None`.
    pub fn admit(&mut self, session: &mut Session, asked: &LetIn) -> Option<RequestSlot> {
        let slot = session.try_admit_request(&mut self.active, asked.root, 1)?;
        session
            .try_allocate_pages(&mut self.active, slot, &[], (1, 1))
            .map(|_| slot)
    }

    /// What a record of `steps` steps of `slot` alone asks of each row, in the rows' order.
    fn takes(&self, slot: RequestSlot, steps: u32) -> Vec<u32> {
        Session::order(&self.active)
            .iter()
            .map(|s| if *s == slot { steps } else { 0 })
            .collect()
    }

    /// The prompt of `slot`, of `words` words, goes in.
    ///
    /// # Errors
    /// What the session refuses.
    pub fn prompt(
        &mut self,
        session: &mut Session,
        slot: RequestSlot,
        words: usize,
    ) -> Result<InvocationIdWire, BatchRefusedWire> {
        let takes = self.takes(slot, words as u32);
        session.submit_batch(&mut self.active, INPUT_PLAN as u32, &takes, &mut self.ends)
    }

    /// `asked` gets a slot with `pages` pages of store `store`, or `None`: no slot, or not so many
    /// pages, are free.
    pub fn admit_with_pages(
        &mut self,
        session: &mut Session,
        asked: &LetIn,
        (store, pages): (StoreIdWire, u32),
    ) -> Option<RequestSlot> {
        let slot = session.try_admit_request(&mut self.active, asked.root, 1)?;
        session
            .try_allocate_pages(&mut self.active, slot, &[store], (pages, pages))
            .map(|_| slot)
    }

    /// **One record for several requests**, by plan `plan`: each slot of `steps` with how many
    /// steps it makes. Each client has room for one output. A slot that is not named makes none.
    ///
    /// # Errors
    /// What the session refuses.
    pub fn record(
        &mut self,
        session: &mut Session,
        plan: u32,
        steps: &[(RequestSlot, u32)],
    ) -> Result<InvocationIdWire, BatchRefusedWire> {
        for (slot, _) in steps {
            Session::set_output_capacity(&mut self.active, *slot, 1);
        }
        let of = |s: &RequestSlot| steps.iter().find(|(x, _)| x == s).map_or(0, |(_, n)| *n);
        let takes: Vec<u32> = Session::order(&self.active).iter().map(of).collect();
        session.submit_batch(&mut self.active, plan, &takes, &mut self.ends)
    }

    /// The next round of `slot`, whose client has room for one output. The record's number.
    ///
    /// # Errors
    /// What the session refuses.
    pub fn round(
        &mut self,
        session: &mut Session,
        slot: RequestSlot,
    ) -> Result<InvocationIdWire, BatchRefusedWire> {
        Session::set_output_capacity(&mut self.active, slot, 1);
        let takes = self.takes(slot, 1);
        session.submit_batch(&mut self.active, ROUND_PLAN as u32, &takes, &mut self.ends)
    }

    /// The oldest record is waited for, and right behind its reading the next round of `slot` goes,
    /// before anybody is told what was read.
    ///
    /// # Panics
    /// Where the wait fails.
    pub fn read_and_round(
        &mut self,
        session: &mut Session,
        slot: RequestSlot,
    ) -> FollowingSubmission {
        Session::set_output_capacity(&mut self.active, slot, 1);
        let takes = self.takes(slot, 1);
        let next = Some((ROUND_PLAN as u32, takes.as_slice()));
        let went = session.wait_and_maybe_submit(&mut self.active, next, false, &mut self.ends);
        went.unwrap_or_else(|e| panic!("a wait: {e:?}"))
    }

    /// What was read is told to its clients, and what became of each row.
    ///
    /// # Panics
    /// Where the session cannot go on.
    pub fn told(&mut self, session: &mut Session) -> Vec<BatchedRequestResultWire> {
        let mut back = vec![];
        session
            .deliver_completed_tokens(&mut self.active, &mut back)
            .unwrap_or_else(|e| panic!("the rows: {e:?}"));
        back
    }

    /// The oldest record is waited for and told, and nothing goes meanwhile.
    ///
    /// # Panics
    /// Where the wait fails.
    pub fn back(&mut self, session: &mut Session) -> Vec<BatchedRequestResultWire> {
        let waited = session.wait_and_maybe_submit(&mut self.active, None, false, &mut vec![]);
        waited.unwrap_or_else(|e| panic!("a wait: {e:?}"));
        self.told(session)
    }

    /// The scheduler takes the request out of `slot`. Whether one was there.
    pub fn take_out(&mut self, session: &mut Session, slot: RequestSlot) -> bool {
        session.remove_request(&mut self.active, slot)
    }
}

/// What the client of `asked` got since the last look, and how its stream ended.
///
/// # Panics
/// Where its list is not to be had.
pub fn heard(session: &mut Session, asked: &mut LetIn) -> (Vec<i64>, Option<EndWire>) {
    assert!(
        session.deliver_tokens(&mut vec![]),
        "every client gets what waits for it"
    );
    let mut got = vec![];
    while let Some(item) = asked.stream.try_next() {
        match item {
            StreamItemWire::Chunk(c) => got.extend(words_of(&c.data.bytes)),
            StreamItemWire::End(e) => return (got, Some(e)),
        }
    }
    (got, None)
}

/// Ends the session.
///
/// # Panics
/// Where a device does not come to rest.
pub fn close(mut session: Session) {
    session.shutdown(ServerEndReason::Stopped);
    assert!(session.close().is_ok(), "the close");
}
