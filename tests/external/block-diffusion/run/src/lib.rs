//! **A block-diffusion model served from outside Coral**, by a loop that names the steps itself.
//! Such a model answers with one block of places, and fills them over a few rounds. **A round
//! follows two earlier steps**: the round before it, whose block it goes on from, and the last step
//! of its request's prompt, which it reads whole. From the second round on these are two different
//! steps.
//!
//! The loop here is over `CheckedExecution`, the engine's own session. [`by_slots`] has the calls
//! of a server, which name no step. **A test run, not verified**: the device is Coral's simulated
//! CPU, and what its kernels are declared to be is made up.
#![forbid(unsafe_code)]
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "a test's own library fails the test loudly"
)]
pub mod answers;
pub mod application;
pub mod by_slots;
pub mod model;
pub mod served;
pub mod several;

use coral_simulated_backend::backend::{CpuBackend, CpuOpener, CpuRanges};
use coral_simulated_driver::device::KernelTable;
use coral_runtime_execution::session::control::intake::SubmissionSender;
use coral_runtime_execution::session::control::{CallErr, SessionNumber, StoreShape, Stream};
use coral_runtime_execution::session::path::open::{PathSizes, TableSizes};
use coral_runtime_execution::session::path::place::place_allocation_ranges;
use coral_runtime_execution::session::startup::{Sources, VerifiedStartup};
use coral_runtime_execution::session::startup_rows::seal_of;
use coral_format_tensor::safetensors::Safetensors;
use coral_runtime_session::execution_state::calls::SessionOptions;
use coral_runtime_session::execution_state::names::{
    InvocationId, NamedBatchedRequest, InputSource, RequestEndReason, HostOutputName, ReqName,
    SentInvocation, StepName,
};
use coral_runtime_session::execution_state::checked_execution::active_requests::{
    follows, ServedActiveRequests,
};
use coral_runtime_session::execution_state::checked_execution::CheckedExecution;
use coral_runtime_session::execution_state::request_slots::RequestSlotUpdate;
use coral_runtime_session::execution_state::several::MultiGpuLimits;
use coral_kernel_host::fill::FillKernel;
use coral_model_diffusion::graph::{EDGE_PROMPT, EDGE_ROUND};
use coral_planner_block_diffusion::plan::{INPUT_PLAN, LOAD_PLAN, ROUND_PLAN};
use coral_plan_ir::data::{DeploymentData, DeviceKindData};
use coral_plan_ir::model::ModelData;
use coral_plan_schema::open::StoreConfigWire;
use coral_plan_verifier::from_wire::deployment_of;
use coral_plan_verifier::model_wire::model_of;
use coral_policy_prefix_cache::{RadixCache, RadixConfig};
use coral_runtime_plugin::plugin::checkpoint::pieces::file_digest;
use coral_runtime_plugin::plugin::checkpoint::file::CheckpointFile;
use coral_runtime_plugin::plugin::open::{AtDevice, OpenedDevices};
use coral_runtime_plugin::plugin::tensor::TensorData;
use coral_runtime_plugin::plugin::{End, NamedTensor, Request, StreamItem};
use coral_test_plans::block::{REQUESTS, SCHEDULE};
use coral_test_plans::{checkpoint, made_up};
use coral_spec::model::value::{RuleIx, TensorCodec, WordKindData};
use external_block_library::Rounds;
use model::{numbers, planned, reference as model_reference, table, Words};
use serde_json::Value;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use vstd::prelude::Ghost;

/// This example's library, on made-up kernels.
pub type Library = external_block_library::Library<made_up::Kernels>;
type Execution<'a> =
    CheckedExecution<'a, RadixCache, Library, Rounds, Safetensors, CpuBackend, FillKernel, u64>;

/// A prompt, and the block after each round by the reference (`reference/tiny_block.py`).
#[derive(Clone, Debug)]
pub struct Case {
    /// The prompt.
    pub prompt: Vec<i64>,
    /// The blocks. The last one is the answer.
    pub blocks: Vec<Vec<i64>>,
}

/// What the reference said.
pub fn reference() -> Value {
    serde_json::from_str(include_str!("../../reference/tiny_block.json")).expect("json")
}

/// Its prompts and blocks.
pub fn cases() -> Vec<Case> {
    let ids = |v: &Value| {
        v.as_array()
            .expect("ids")
            .iter()
            .map(|x| x.as_i64().expect("an id"))
            .collect()
    };
    let of = |c: &Value| Case {
        prompt: ids(&c["prompt"]),
        blocks: c["blocks"]
            .as_array()
            .expect("blocks")
            .iter()
            .map(ids)
            .collect(),
    };
    reference()["cases"]
        .as_array()
        .expect("cases")
        .iter()
        .map(of)
        .collect()
}

/// The next handle's number, its own in this process.
pub(crate) fn handle() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

/// One simulated device with the kernels `table`.
pub(crate) fn device(table: KernelTable) -> CpuOpener {
    let ranges = CpuRanges {
        host_first: 1 << 32,
        host_size: 1 << 28,
        dev_first: 1 << 34,
        dev_size: 1 << 28,
    };
    CpuOpener {
        number: handle(),
        table,
        ranges,
    }
}

/// A session that runs, and the requests' way in.
pub struct Live<'a> {
    owner: Option<Execution<'a>>,
    front: SubmissionSender<u64>,
    words: Words,
    /// The records that nobody has waited for yet, the oldest first.
    on_way: VecDeque<InvocationId>,
    /// The plan of prompts and the plan of rounds.
    plans: [usize; 2],
    /// The request slots with the pages of each request, where the model keeps its prompts.
    paged: Option<(ServedActiveRequests<u64>, u32)>,
}

/// A request under way, with the names of its steps.
pub struct Client {
    /// Its name.
    pub name: ReqName,
    /// Its root: it stands for no step.
    pub root: StepName,
    /// Its request slot.
    pub slot: u16,
    /// The last step of its prompt, once that is in.
    pub input: Option<StepName>,
    /// Its rounds.
    pub rounds: Vec<StepName>,
    /// The edges on which its steps follow others, in the graph's order.
    edges: Vec<u64>,
    words: u32,
    /// The rounds that went, those too that were not handed on.
    went: usize,
    stream: Stream<u64>,
}

/// A row that the session refused, in words: its plan, each parent by its edge and the place of its
/// step, and what it takes in.
fn said_row(plan: usize, parents: &[(u64, StepName)], take: InputSource, edges: &[u64]) -> String {
    let on: Vec<_> = parents
        .iter()
        .map(|(e, s)| format!("edge {e}: step {}.{}", s.slot, s.generation))
        .collect();
    let takes = match take {
        InputSource::Input { lo, hi, .. } => format!("the prompt's words {lo}..{hi}"),
        InputSource::Parent => "nothing".into(),
        _ => "a token".into(),
    };
    format!(
        "a row of plan {plan} behind {on:?} that takes in {takes}; the graph's edges are {edges:?}"
    )
}

impl Client {
    /// What the next round follows: the last step of the prompt, and the round before it, for which
    /// the root stands before the first.
    pub fn follows(&self) -> Vec<(u64, StepName)> {
        let before = self.rounds.last().copied().unwrap_or(self.root);
        self.on(before, self.input.expect("the prompt is in"))
    }

    /// The parents `before` on the rounds' edge and `input` on the prompt's, in the order of the
    /// graph's edges, which the session asks for.
    pub fn on(&self, before: StepName, input: StepName) -> Vec<(u64, StepName)> {
        let on = |e: &u64| match *e {
            EDGE_ROUND => (*e, before),
            EDGE_PROMPT => (*e, input),
            other => panic!("edge {other}"),
        };
        self.edges.iter().map(on).collect()
    }

    /// What its client got since the last look, and whether its stream ended as it should.
    pub fn heard(&mut self) -> (Vec<i64>, bool) {
        let mut got = vec![];
        while let Some(x) = self.stream.try_read_token().map(|w| w.open().1) {
            match x {
                StreamItem::Chunk(c) => got.extend(words(c.data.as_ref().bytes)),
                StreamItem::End(e) => return (got, matches!(e, End::Done)),
            }
        }
        (got, false)
    }
}

/// A block that a round brought back, before anybody was given it.
pub struct Back {
    /// Its words.
    pub block: Vec<i64>,
    out: HostOutputName,
}

/// The 64-bit words of a block.
pub fn words(bytes: &[u8]) -> Vec<i64> {
    bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|w| i64::from_le_bytes(*w))
        .collect()
}

/// A prompt as a request carries it: the kind of its words, and its bytes.
pub(crate) fn carried(prompt: &[i64], words: Words) -> (WordKindData, Vec<u8>) {
    match words {
        Words::Narrow => (
            WordKindData::U32,
            prompt
                .iter()
                .flat_map(|w| (*w as u32).to_le_bytes())
                .collect(),
        ),
        Words::Wide => (
            WordKindData::I64,
            prompt.iter().flat_map(|w| w.to_le_bytes()).collect(),
        ),
    }
}

impl<'a> Live<'a> {
    fn call<T>(&mut self, f: impl FnOnce(Execution<'a>) -> (Execution<'a>, T)) -> T {
        let (o, r) = f(self.owner.take().expect("the session is there"));
        self.owner = Some(o);
        r
    }

    /// The parent edges of the graph's steps, and the place among them of the one on which a step
    /// follows the one before it.
    pub fn edges(&self) -> (Vec<u64>, u64) {
        let shape = self
            .owner
            .as_ref()
            .and_then(Execution::shape)
            .expect("a session that runs");
        (shape.edges, shape.chain)
    }

    /// A request asks for the block behind `prompt`, is let in, gets `slot`, and its prompt goes
    /// in.
    pub fn begin(&mut self, prompt: &[i64], slot: u16) -> Client {
        let c = self.enter(prompt, slot);
        self.wait();
        c
    }

    /// Waits for the oldest record on its way.
    pub fn wait(&mut self) {
        let record = self.on_way.pop_front().expect("a record on its way");
        self.call(|o| o.wait_for(record))
            .unwrap_or_else(|e| panic!("a wait: {e:?}"));
    }

    /// The same as [`Live::begin`], and nobody waits for the prompt: it is on its way.
    pub fn enter(&mut self, prompt: &[i64], slot: u16) -> Client {
        let (kind, bytes) = carried(prompt, self.words);
        let data = TensorData {
            codec: TensorCodec::Int(kind),
            shape: vec![prompt.len() as u64],
            bytes,
        };
        let input = NamedTensor {
            name: "prompt".into(),
            data,
        };
        let mut answer = self.front.ask(
            Request {
                inputs: vec![input],
                params: vec![],
                rule: RuleIx(0),
            },
            0,
        );
        let let_in = self.call(CheckedExecution::admit_waiting);
        let stream = answer
            .take()
            .expect("an answer")
            .unwrap_or_else(|_| panic!("the request was refused"));
        let root = let_in.requests.first().expect("a root").root;
        let name = self
            .owner
            .as_ref()
            .and_then(|o| o.request_of(root))
            .expect("the root's request");
        let slot = self.take_slot(root, slot);
        let words = prompt.len() as u32;
        let mut c = Client {
            name,
            root,
            slot,
            input: None,
            rounds: vec![],
            edges: self.edges().0,
            words,
            went: 0,
            stream,
        };
        let take = InputSource::Input {
            root,
            lo: 0,
            hi: words,
        };
        let sent = self.submit(self.plans[0], slot, c.on(root, root), take);
        let sent = sent.unwrap_or_else(|e| panic!("the prompt: {e:?}"));
        c.input = sent.steps[0].steps.last().copied();
        c
    }

    /// The request behind `root` gets `slot`. With pages it gets its pages too, and any slot that
    /// is free.
    fn take_slot(&mut self, root: StepName, slot: u16) -> u16 {
        let Some((mut slots, pages)) = self.paged.take() else {
            assert!(
                self.call(|o| o.update_request_slot(slot.into(), RequestSlotUpdate::Claim)),
                "slot {slot} is free"
            );
            return slot;
        };
        let got = self
            .owner
            .as_ref()
            .and_then(|o| o.try_admit_request(&mut slots, root, 1));
        let slot = got.expect("a slot is free");
        let given = self.call(|o| o.try_allocate_pages(&mut slots, slot, &[0], (pages, pages)));
        assert_eq!(given, Some(pages), "the pages of slot {slot}");
        self.paged = Some((slots, pages));
        slot
    }

    fn submit(
        &mut self,
        plan: usize,
        slot: u16,
        parents: Vec<(u64, StepName)>,
        take: InputSource,
    ) -> Result<SentInvocation, CallErr> {
        let said = said_row(plan, &parents, take, &self.edges().0);
        let request = NamedBatchedRequest {
            batch_index: 0,
            parents,
            take,
            proposed_tokens: vec![],
            marks: vec![],
        };
        let sent = self.call(|o| o.submit_plan(plan as u32, &[request], &[slot]));
        match &sent {
            Ok(sent) => self.on_way.push_back(sent.invocation),
            Err(e) => println!("{e:?}: {said}"),
        }
        sent
    }

    /// The slot of `c` is told that its next row goes on from the prompt: behind the prompt that
    /// all its steps count, and behind a round that none of it stays. Once behind each record.
    pub fn ready(&mut self, c: &Client) {
        let said = if c.went == 0 {
            RequestSlotUpdate::Judged(c.words as usize)
        } else {
            RequestSlotUpdate::Stays(0)
        };
        assert!(
            self.call(|o| o.update_request_slot(c.slot.into(), said)),
            "the slot takes what is said behind record {}",
            c.went
        );
    }

    /// The slot of `c` is told that all steps of the prompt count, whatever is on its way behind
    /// them. Whether it took that.
    pub fn prompt_counts(&mut self, c: &Client) -> bool {
        self.call(|o| {
            o.update_request_slot(c.slot.into(), RequestSlotUpdate::Judged(c.words as usize))
        })
    }

    /// The session knows this step.
    pub fn knows(&self, s: StepName) -> bool {
        self.owner
            .as_ref()
            .is_some_and(|o| o.request_of(s).is_some())
    }

    /// Lets a step go.
    ///
    /// # Errors
    /// What the session refuses.
    pub fn let_go(&mut self, s: StepName) -> Result<(), CallErr> {
        self.call(|o| o.drop_step(s))
    }

    /// The block of `sent` was one that the rule can use, though its request was over by then. To
    /// be asked right behind the wait.
    pub fn was_good(&self, sent: &SentInvocation) -> bool {
        let read = *sent.steps[0]
            .reads
            .first()
            .expect("a round gives an output");
        self.owner.as_ref().is_some_and(|o| o.was_good(read))
    }

    /// The slot of `c`, whose request is over, is given back. Whether it was.
    pub fn leave_slot(&mut self, c: &Client) -> bool {
        self.call(|o| o.update_request_slot(c.slot.into(), RequestSlotUpdate::Leave))
    }

    /// A round of `c` that follows `parents`, which may be wrong. It takes in no word.
    ///
    /// # Errors
    /// What the session refuses.
    pub fn round(
        &mut self,
        c: &mut Client,
        parents: &[(u64, StepName)],
    ) -> Result<SentInvocation, CallErr> {
        let sent = self.submit(self.plans[1], c.slot, parents.to_vec(), InputSource::Parent)?;
        c.went += 1;
        Ok(sent)
    }

    /// Waits for the round `sent` and looks at its block.
    pub fn block(&mut self, sent: &SentInvocation) -> Back {
        self.wait();
        let read = *sent.steps[0]
            .reads
            .first()
            .expect("a round gives an output");
        let out = self
            .call(|o| o.readback(read))
            .unwrap_or_else(|e| panic!("an output: {e:?}"));
        let (_, value) = self
            .owner
            .as_ref()
            .and_then(|o| o.look_output(out))
            .expect("the output waits");
        Back {
            block: words(&value.bytes),
            out,
        }
    }

    /// Hands the block on to the client of `c`. Whether its request is over by it.
    ///
    /// # Errors
    /// What the session refuses.
    pub fn deliver(&mut self, c: &Client, back: &Back) -> Result<bool, CallErr> {
        Ok(self
            .call(|o| o.deliver(c.name, &[back.out]))?
            .ended
            .is_some())
    }

    /// The next round of `c`, from its launch to its delivery: its block, and whether the request
    /// is over.
    pub fn next(&mut self, c: &mut Client) -> (Vec<i64>, bool) {
        self.ready(c);
        let parents = c.follows();
        let sent = self
            .round(c, &parents)
            .unwrap_or_else(|e| panic!("round {}: {e:?}", c.rounds.len()));
        self.took(c, &sent)
    }

    /// The same of a round that went already.
    pub fn took(&mut self, c: &mut Client, sent: &SentInvocation) -> (Vec<i64>, bool) {
        c.rounds.extend(sent.steps[0].steps.last());
        let back = self.block(sent);
        let over = self
            .deliver(c, &back)
            .unwrap_or_else(|e| panic!("a delivery: {e:?}"));
        (back.block, over)
    }

    /// The client of `c` leaves in the middle.
    pub fn leave(&mut self, c: &Client) {
        let _wake = self.call(|o| o.end_request(c.name, RequestEndReason::Cancelled));
    }

    /// The slot of `c`, whose request is over, is given back, and its steps go.
    pub fn free(&mut self, c: &mut Client) {
        assert!(self.leave_slot(c), "slot {} is left", c.slot);
        for s in c.rounds.drain(..).chain(c.input.take()).chain([c.root]) {
            // Refused: the session let go of it before.
            let _gone = self.let_go(s);
        }
    }

    /// Ends the session.
    pub fn close(mut self) {
        assert!(
            self.owner.take().expect("the session").close().0.is_ok(),
            "the close"
        );
    }
}

/// **Opens the tiny model for prompts of `words` and gives `run` the session**, with a request slot
/// for each request that the plans have room for. Every check of the engine at the start runs.
pub fn with_session(words: Words, run: impl FnOnce(Live<'_>)) {
    with_records(words, 1, run);
}

/// The same, where as many as `depth` records may be on their way at once.
pub fn with_records(words: Words, depth: usize, run: impl FnOnce(Live<'_>)) {
    let opened = Opened {
        words,
        model: model_of(model_reference(words).data),
        plan: deployment_of(planned(words).data),
        load_plan: LOAD_PLAN,
        plans: [INPUT_PLAN, ROUND_PLAN],
        numbers: vec![],
        table: table(),
        // No store of pages, so no block table and no cache.
        stores: vec![],
        store_by_cache: vec![],
        request_slots: REQUESTS as usize,
        pages: 0,
    };
    with_opened(opened, depth, run);
}

/// **The same for the model that keeps its prompts in pages** ([`several`]), with answers of
/// `places` places and `pages` pages for each request.
///
/// # Panics
/// Where the model has no such plans or the session does not open.
pub fn with_pages(places: u64, pages: u32, run: impl FnOnce(Live<'_>)) {
    let of = several::planned(places, true, u64::from(pages) * several::TOGETHER)
        .unwrap_or_else(|e| panic!("the plans: {e}"));
    let opened = Opened {
        words: of.model.words,
        model: model_of(of.model.data),
        plan: deployment_of(of.model.plan),
        load_plan: of.model.load_plan as usize,
        plans: [of.prompts as usize, of.rounds as usize],
        numbers: of.model.numbers,
        table: several::table(),
        stores: of.stores,
        store_by_cache: of.store_by_cache,
        request_slots: several::TABLE_ROWS as usize,
        pages,
    };
    with_opened(opened, 1, run);
}

/// A model with its plans, and what its session is opened with.
struct Opened {
    words: Words,
    model: ModelData,
    plan: DeploymentData,
    load_plan: usize,
    plans: [usize; 2],
    /// The numbers of the tensors that do not have Coral's.
    numbers: Vec<(String, Vec<f32>)>,
    table: KernelTable,
    stores: Vec<StoreConfigWire>,
    store_by_cache: Vec<u64>,
    request_slots: usize,
    /// The pages of a request.
    pages: u32,
}

fn with_opened(of: Opened, depth: usize, run: impl FnOnce(Live<'_>)) {
    let (m, d) = (of.model, of.plan);
    let verified = made_up::verified::<Library>(&m, &d).unwrap_or_else(|e| panic!("{e}"));
    let numbers = |name: &str| {
        let own = of.numbers.iter().find(|(n, _)| n == name);
        own.map_or_else(|| numbers(name), |(_, values)| values.clone())
    };
    let (header, data) = checkpoint::file(&m.weights, numbers);
    let pins = [file_digest(&[&header[..], &data[..]].concat())];
    let Ok(file) = CheckpointFile::<Safetensors>::check(header, data, &pins[0]) else {
        panic!("the file does not read")
    };
    let files = vec![file];
    let from = Sources {
        load_plan: of.load_plan,
        files: &files,
        pins: &pins,
        row_shape: &[],
        arguments: &[],
    };
    let row = |host: bool| {
        (0..d.devices.len())
            .find(|x| matches!(d.devices[*x].kind, DeviceKindData::Host) == host)
            .expect("a row") as u64
    };
    let openers = vec![AtDevice {
        device_id: row(false),
        home: row(true),
        opener: device(of.table),
    }];
    let devices =
        OpenedDevices::open(&verified, openers).unwrap_or_else(|e| panic!("the device: {e:?}"));
    let startup = VerifiedStartup::open::<_, ()>(verified, FillKernel, &from)
        .unwrap_or_else(|e| panic!("verified startup: {e:?}"));
    let (homes, places) =
        place_allocation_ranges(&d).unwrap_or_else(|e| panic!("the homes: {e:?}"));
    let size = |s: &StoreConfigWire| {
        let t = s.table.as_ref().expect("a store has its block table");
        (t.requests as usize, t.max_units_per_request as usize)
    };
    let table = |s: &StoreConfigWire| TableSizes {
        plans: (s.table.iter().flat_map(|t| &t.update_plans))
            .map(|q| *q as usize)
            .collect(),
        page_count: s.units as u32,
        size: size(s),
    };
    let shape = |(at, s): (usize, &StoreConfigWire)| StoreShape {
        units: s.units as u32,
        reserved_pages: s.reserved_pages as u32,
        parts: 1,
        rows: size(s).0,
        width: size(s).1,
        cells: s.cells_per_unit as usize,
        table: Some(at),
        pass_rows: s.pass_rows,
    };
    let sizes = PathSizes {
        side_by_side_tokens: 0,
        homes,
        allocation_homes: places,
        limit: 1 << 30,
        tables: of.stores.iter().map(table).collect(),
        stores: (
            of.stores.iter().enumerate().map(shape).collect(),
            of.store_by_cache.iter().map(|s| *s as usize).collect(),
        ),
        depth,
        host_cache: None,
    };
    let options = SessionOptions {
        remembered_aux_inputs: 16,
        session: SessionNumber::next().expect("a session number"),
        codec: TensorCodec::Int(carried(&[], of.words).0),
        max_request_tokens: 64,
        live: 8,
        queue: 8,
        sizes,
        salt: 3,
        request_slots: of.request_slots,
        multi_gpu_limits: MultiGpuLimits {
            depth: 1,
            feed: false,
        },
        retained_steps_by_store: of
            .stores
            .iter()
            .map(|s| s.steps_read.map(|n| n as u32))
            .collect(),
    };
    // The cache keeps equal beginnings by pages. It is opened, and has nothing to keep.
    let Ok(cache) = RadixConfig::try_new(16, 4) else {
        panic!("the cache's sizes")
    };
    let mut parts = devices.into_parts();
    let seal = seal_of(&startup, &files, &mut parts);
    let devices = parts.whole(Ghost::assume_new());
    let opened: Result<(Execution<'_>, _, _), _> =
        Execution::open(startup, files, devices, cache, options, seal);
    let (owner, front, _asked) = opened.unwrap_or_else(|_| panic!("the session is refused"));
    let shape = owner.shape().expect("a session that runs");
    let paged = of.stores.first().map(|s| {
        let slots = ServedActiveRequests::new(
            1,
            of.request_slots,
            of.request_slots as u16,
            follows(&shape.edges, owner.links()),
            owner.links(),
            s.cells_per_unit as u32,
            (u32::MAX, owner.max_request_tokens() as usize),
        );
        (slots.expect("request slots"), of.pages)
    });
    run(Live {
        owner: Some(owner),
        front,
        words: of.words,
        on_way: VecDeque::new(),
        plans: of.plans,
        paged,
    });
}

/// The rounds of an answer.
pub fn rounds() -> usize {
    SCHEDULE.len()
}
