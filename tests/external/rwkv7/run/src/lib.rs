//! A tiny RWKV-7 with made-up weights in Coral's own session on the simulated CPU device: its plans
//! ([`plans`]), and a session that a test drives record by record ([`with_session`]). **A test run,
//! not verified**: its kernels are declared by the test, and nobody tested one.
//!
//! [`served`] is a tiny model through the start that a server uses, with the server's scheduler:
//! this one, or another that says what [`served::Tiny`] asks.
#![forbid(unsafe_code)]
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "a test's own library fails the test loudly"
)]
pub mod pieces;
pub mod pieces_own;
pub mod served;
pub mod watch;

use coral_simulated_backend::backend::{CpuBackend, CpuOpener, CpuRanges};
use coral_simulated_driver::device::{CpuKernel, KernelTable};
use coral_runtime_execution::session::control::intake::{AnswerReader, SubmissionSender};
use coral_runtime_execution::session::control::{CallErr, SessionNumber, Stream};
use coral_runtime_execution::session::startup::{VerifiedStartup, Sources};
use coral_runtime_execution::session::startup_rows::seal_of;
use coral_runtime_execution::session::path::open::PathSizes;
use coral_runtime_execution::session::path::place::place_allocation_ranges;
use coral_format_tensor::safetensors::Safetensors;
use coral_runtime_session::execution_state::calls::{SessionOptions, SessionRefused};
use coral_runtime_session::execution_state::names::{
    NamedBatchedRequest, InputSource, RequestEndReason, HostOutputName, ReqName, StepName,
};
use coral_runtime_session::execution_state::checked_execution::CheckedExecution;
use coral_runtime_session::execution_state::several::MultiGpuLimits;
use coral_runtime_session::execution_state::request_slots::RequestSlotUpdate;
use coral_kernel_host::either::HostKernels;
use coral_kernel_host::fill::FillKernel;
use coral_kernel_host::kernel::HostSliceKernel;
use coral_planner_lm::plan::halves::{plans_on_gpus, Parallelism};
use coral_plan_schema::planned::Placement;
use coral_planner_lm::plan::PlanRole;
use coral_plan_ir::data::DeviceKindData;
use coral_plan_verifier::model_wire::model_of;
use coral_plan_verifier::verify::verify_deployment;
use coral_plan_schema::kernel::{KernelCatalogWire, BatchBucketWire};
use coral_plan_schema::token_step::{PromptForm, TokenFamily, TokenModel};
use coral_policy_prefix_cache::{RadixCache, RadixConfig};
use coral_runtime_plugin::plugin::checkpoint::file::CheckpointFile;
use coral_runtime_plugin::plugin::open::{AtDevice, OpenedDevices};
use coral_runtime_plugin::plugin::tensor::TensorData;
use coral_runtime_plugin::plugin::{End, NamedTensor, Request, StreamItem};
use coral_runtime_plugin::plugin::checkpoint::pieces::file_digest;
use coral_test_plans::read::ReadPlans;
use coral_test_plans::tiny::copy::{COPY_DIGEST, HOST_COPY_DIGEST, HOST_READ_DIGEST};
use coral_test_plans::tiny::paged::state_ranges;
use coral_test_plans::{checkpoint, made_up};
use coral_spec::model::value::{RuleIx, TensorCodec, WordKindData};
use rwkv7_library::Rule;
use rwkv7_model::Rwkv7;
use serde_json::Value;
use vstd::prelude::Ghost;

/// What the reference said (`reference/tiny_rwkv7.py`): the sizes, the digest of the weights, and
/// for six prompts the tokens and two rows of logits.
pub fn reference() -> Value {
    serde_json::from_str(include_str!("../../reference/tiny_rwkv7.json")).expect("json")
}

/// The model as a server takes it, from the reference's sizes under the names of a `config.json`.
///
/// # Errors
/// What the model's reader refuses.
pub fn model() -> Result<TokenModel, String> {
    let names = [
        ("num_hidden_layers", "n_layer"),
        ("hidden_size", "n_embd"),
        ("head_dim", "head_size"),
        ("intermediate_size", "dim_ffn"),
        ("vocab_size", "vocab_size"),
        ("decay_low_rank_dim", "decay_rank"),
        ("a_low_rank_dim", "a_rank"),
        ("v_low_rank_dim", "v_rank"),
        ("gate_low_rank_dim", "gate_rank"),
        ("max_position_embeddings", "ctx_len"),
    ];
    let all = reference();
    let of = &all["config"];
    let sizes = names.map(|(ours, theirs)| format!(r#""{ours}":{}"#, of[theirs]));
    let config = format!(r#"{{"model_type":"rwkv7",{}}}"#, sizes.join(","));
    Rwkv7
        .read(coral_test_plans::config(&config)?)
        .map_err(|e| format!("{e:?}"))
}

/// The numbers of the tensor `name`, as the reference makes them.
pub fn numbers(name: &str, n: u64) -> Vec<f32> {
    let leaf = name.rsplit('.').next().unwrap_or(name);
    let norm = name.contains(".ln") || name.starts_with("ln_");
    let number = |y: f64| {
        (match (norm, leaf) {
            (true, "weight") => 1.0 + y,
            (true, _) => y,
            (false, leaf) if leaf.starts_with("x_") => y + 0.5,
            _ => y * 3.0,
        }) as f32
    };
    hashed(name, n).map(number).collect()
}

/// `n` numbers in `[-0.5, 0.5)`, each a hash of `name` and its place.
pub fn hashed(name: &str, n: u64) -> impl Iterator<Item = f64> {
    let hash = |h: u64, b: u8| (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3);
    let seed = name.bytes().fold(0xcbf2_9ce4_8422_2325, hash);
    (0..n).map(move |i| {
        let mut x = seed ^ i.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        x ^= x >> 33;
        x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
        x ^= x >> 33;
        (x % 1_000_000) as f64 / 1_000_000.0 - 0.5
    })
}

/// The token rows of the plans for pieces, beside the plan with one row a request.
pub const PIECE_ROWS: [u64; 2] = [24, 64];

/// The classes for at most `slots` requests at once. No record holds more requests than there are
/// places for their states, which the session refuses. One token a record: two requests in a
/// record, and all of them, with one row each. In pieces: all requests, with one row each and with
/// [`PIECE_ROWS`] between them.
fn classes(slots: u64, prompt: PromptForm) -> Vec<BatchBucketWire> {
    let mut sizes = match prompt {
        PromptForm::OneToken => vec![(slots.min(2), slots.min(2)), (slots, slots)],
        PromptForm::Pieces => [slots]
            .into_iter()
            .chain(PIECE_ROWS)
            .map(|tokens| (slots, tokens))
            .collect(),
    };
    sizes.dedup();
    sizes
        .into_iter()
        .map(|(requests, tokens)| BatchBucketWire { requests, tokens })
        .collect()
}

/// The plans of `m` for at most `slots` requests at once.
///
/// # Errors
/// What the plan builder refuses.
pub fn plans(m: &TokenModel, slots: u64) -> Result<ReadPlans, String> {
    plans_with(m, rwkv7_kernels::catalog, slots)
}

/// The plans of `m` over the kernels of `catalog`, which it gives for the plans' sizes, for at most
/// `slots` requests at once. A prompt goes in one token a record.
///
/// # Errors
/// What the plan builder refuses.
pub fn plans_with(
    m: &TokenModel,
    catalog: fn(&[BatchBucketWire]) -> KernelCatalogWire,
    slots: u64,
) -> Result<ReadPlans, String> {
    plans_for(m, catalog, slots, PromptForm::OneToken)
}

/// The same, where prompts go in as `prompt` says.
///
/// # Errors
/// What the plan builder refuses.
pub fn plans_for(
    m: &TokenModel,
    catalog: fn(&[BatchBucketWire]) -> KernelCatalogWire,
    slots: u64,
    prompt: PromptForm,
) -> Result<ReadPlans, String> {
    let m = &TokenModel {
        prompt,
        ..m.clone()
    };
    let at = Placement {
        device_kind: coral_cpu_kernels::TARGET.to_string(),
        backend: coral_cpu_kernels::TARGET.to_string(),
        devices: vec![1],
        rows_per_page: 4,
        pages: vec![],
        slots,
        recurrent_states: None,
        copy_digest: COPY_DIGEST.to_vec(),
        host_copy_digest: HOST_COPY_DIGEST.to_vec(),
        host_read_digest: HOST_READ_DIGEST.to_vec(),
        host_slice_digest: vec![6; 32],
    };
    let built = plans_on_gpus(m, &Parallelism::ONE, &catalog(&classes(slots, prompt)), &at)
        .map_err(|e| format!("{e:?}"))?;
    let mut plans: ReadPlans = built.into();
    // A made-up kernel is declared for the range of each parameter.
    state_ranges(&mut plans.deployment);
    Ok(plans)
}

type Host = HostKernels<HostSliceKernel, FillKernel>;
/// The model's library with kernels made up for the test.
type Library = rwkv7_library::Library<made_up::Kernels>;

type Execution<'a> =
    CheckedExecution<'a, RadixCache, Library, Rule, Safetensors, CpuBackend, Host, u64>;

/// A session that a test drives.
pub struct Live<'a> {
    owner: Option<Execution<'a>>,
    front: SubmissionSender<u64>,
    edges: Vec<u64>,
    /// Each serving plan with what it takes.
    plans: Vec<(u32, BatchBucketWire)>,
    /// Of each request slot whether somebody has it. A request slot has the unit of its request's
    /// state.
    request_slots: Vec<bool>,
}

/// A request that asked.
pub struct Asked {
    answer: AnswerReader<u64>,
}

/// A request under way.
pub struct Client {
    name: ReqName,
    root: StepName,
    request_slot: u16,
    /// Its steps so far.
    place: u32,
    last: Option<StepName>,
    next: Option<HostOutputName>,
    /// It has all its tokens.
    pub over: bool,
    stream: Stream<u64>,
}

impl Client {
    /// What its client got since the last look, and whether its stream ended as it should.
    pub fn heard(&mut self) -> (Vec<u32>, bool) {
        let mut got = vec![];
        while let Some(x) = self.stream.try_read_token().map(|w| w.open().1) {
            match x {
                StreamItem::Chunk(c) => {
                    got.extend(
                        c.data
                            .as_ref()
                            .bytes
                            .chunks_exact(4)
                            .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]])),
                    );
                }
                StreamItem::End(e) => return (got, matches!(e, End::Done)),
            }
        }
        (got, false)
    }
}

fn why<T>(r: Result<T, CallErr>) -> Result<T, String> {
    r.map_err(|e| format!("{e:?}"))
}

impl<'a> Live<'a> {
    fn call<T>(&mut self, f: impl FnOnce(Execution<'a>) -> (Execution<'a>, T)) -> T {
        let (o, r) = f(self.owner.take().expect("the session is there"));
        self.owner = Some(o);
        r
    }

    /// A greedy request asks for `most` tokens after `prompt`.
    pub fn ask(&mut self, prompt: &[u32], most: u32) -> Asked {
        let named = |name: &str, w: &[u32]| {
            let bytes = w.iter().flat_map(|w| w.to_le_bytes()).collect();
            let data = TensorData {
                codec: TensorCodec::Int(WordKindData::U32),
                shape: vec![w.len() as u64],
                bytes,
            };
            NamedTensor {
                name: name.into(),
                data,
            }
        };
        let params = vec![
            named("max_new", &[most]),
            named("sampling", &[0, 0, 1f32.to_bits(), 0]),
        ];
        let answer = self.front.ask(
            Request {
                inputs: vec![named("prompt", prompt)],
                params,
                rule: RuleIx(0),
            },
            0,
        );
        Asked { answer }
    }

    /// Who waits, and that is `asked` alone, is let in and gets a request slot. `None`: no request
    /// slot is free, and it waits on.
    pub fn let_in(&mut self, asked: &mut Asked) -> Option<Client> {
        let request_slot = self.request_slots.iter().position(|taken| !taken)?;
        let let_in = self.call(CheckedExecution::admit_waiting);
        let answer = asked
            .answer
            .take()
            .map(|a| a.unwrap_or_else(|_| panic!("the request was refused")));
        let root = let_in.requests.first()?.root;
        let name = self
            .owner
            .as_ref()
            .and_then(|o| o.request_of(root))
            .expect("the root's request");
        let stream = answer.expect("an answer");
        assert!(
            self.call(|o| o.update_request_slot(request_slot, RequestSlotUpdate::Claim)),
            "request slot {request_slot} is free"
        );
        self.request_slots[request_slot] = true;
        let request_slot = u16::try_from(request_slot).expect("few request slots");
        Some(Client {
            name,
            root,
            request_slot,
            place: 0,
            last: None,
            next: None,
            over: false,
            stream,
        })
    }

    /// Lets a request in.
    pub fn admit(&mut self, prompt: &[u32], most: u32) -> Client {
        let mut asked = self.ask(prompt, most);
        self.let_in(&mut asked)
            .expect("there is room for the request")
    }

    /// **One record**: each of `cs` that goes on takes its next prompt token or its last token.
    /// Then waits for it and delivers what it brings back.
    ///
    /// # Errors
    /// What the session refuses.
    pub fn record(&mut self, cs: &mut [Client]) -> Result<(), String> {
        let going: Vec<usize> = (0..cs.len()).filter(|c| !cs[*c].over).collect();
        let row = |(at, c): (usize, &usize)| {
            let c = &cs[*c];
            let take = match c.next {
                Some(readout) => InputSource::Fed {
                    readout,
                    lo: 0,
                    hi: 1,
                },
                None => InputSource::Input {
                    root: c.root,
                    lo: c.place,
                    hi: c.place + 1,
                },
            };
            NamedBatchedRequest {
                batch_index: at as u32,
                parents: self
                    .edges
                    .iter()
                    .map(|e| (*e, c.last.unwrap_or(c.root)))
                    .collect(),
                take,
                proposed_tokens: vec![],
                marks: vec![],
            }
        };
        let requests: Vec<NamedBatchedRequest> = going.iter().enumerate().map(row).collect();
        let fits = self
            .plans
            .iter()
            .filter(|(_, c)| c.requests >= requests.len() as u64)
            .min_by_key(|(_, c)| c.requests);
        let plan = fits.ok_or("no plan takes so many")?.0;
        let request_slots: Vec<u16> = going.iter().map(|c| cs[*c].request_slot).collect();
        let sent = why(self.call(|o| o.submit_plan(plan, &requests, &request_slots)))?;
        for (c, added) in going.iter().zip(&sent.steps) {
            let c = &mut cs[*c];
            (c.place, c.next) = (c.place + 1, None);
            if let Some(before) = c
                .last
                .replace(*added.steps.last().ok_or("a row adds a step")?)
            {
                why(self.call(|o| o.drop_step(before)))?;
            }
        }
        why(self.call(|o| o.wait_for(sent.invocation)))?;
        for (c, added) in going.iter().zip(&sent.steps) {
            let c = &mut cs[*c];
            for p in &added.reads {
                let out = why(self.call(|o| o.readback(*p)))?;
                let told = why(self.call(|o| o.deliver(c.name, &[out])))?;
                (c.next, c.over) = (Some(out), told.ended.is_some());
            }
            if !self.call(|o| {
                o.update_request_slot(
                    c.request_slot.into(),
                    RequestSlotUpdate::Judged(c.place as usize),
                )
            }) {
                return Err(format!(
                    "request slot {}: its {} steps are not judged",
                    c.request_slot, c.place
                ));
            }
        }
        Ok(())
    }

    /// Runs `cs` to their ends.
    pub fn whole(&mut self, cs: &mut [Client]) {
        while cs.iter().any(|c| !c.over) {
            self.record(cs).unwrap_or_else(|e| panic!("a record: {e}"));
        }
        cs.iter_mut().for_each(|c| self.free(c));
    }

    /// Gives back the last step of a request that is over, and its request slot with the state
    /// there.
    pub fn free(&mut self, c: &mut Client) {
        if let Some(s) = c.last.take() {
            assert!(
                self.call(
                    |o| o.update_request_slot(c.request_slot.into(), RequestSlotUpdate::Leave)
                ),
                "request slot {} is left",
                c.request_slot
            );
            self.request_slots[usize::from(c.request_slot)] = false;
            why(self.call(|o| o.drop_step(s))).unwrap_or_else(|e| panic!("the last step: {e}"));
        }
    }

    /// The client of `c` leaves in the middle.
    pub fn cancel(&mut self, c: &mut Client) {
        self.call(|o| o.end_request(c.name, RequestEndReason::Cancelled));
        (c.over, c.next) = (true, None);
        self.free(c);
    }

    /// Ends the session.
    pub fn close(mut self) {
        assert!(
            self.owner.take().expect("the session").close().0.is_ok(),
            "the close"
        );
    }
}

/// This model for [`served`].
impl served::Tiny for Rwkv7 {
    type Library = Library;
    type Rule = Rule;
    const NAME: &'static str = "rwkv7-tiny";

    fn model() -> Result<TokenModel, String> {
        model()
    }

    fn numbers(name: &str, n: u64) -> Vec<f32> {
        numbers(name, n)
    }

    fn catalog(classes: &[BatchBucketWire]) -> KernelCatalogWire {
        rwkv7_kernels::catalog(classes)
    }

    fn kernels() -> Vec<([u8; 32], CpuKernel)> {
        rwkv7_kernels::table()
            .into_iter()
            .map(|(d, name, run)| (d, watch::own(name, run)))
            .collect()
    }
}

/// The device's kernels, Coral's and the model's `own`, under the digests of their code. Coral's
/// sampler is the one that [`watch`] wants.
fn table(own: Vec<([u8; 32], CpuKernel)>) -> KernelTable {
    let known = coral_cpu_kernels::table().unwrap_or_else(|_| panic!("the kernels"));
    let mut entries = vec![];
    for c in coral_cpu_kernels::codes() {
        let d = c.digest();
        if !entries.iter().any(|(e, _)| *e == d) {
            entries.push((d, watch::coral(c.name, known.get(&d).expect("a kernel"))));
        }
    }
    entries.extend(own);
    KernelTable::new(entries).unwrap_or_else(|_| panic!("two kernels with one digest"))
}

/// **Opens the tiny model for at most `slots` requests at once, and gives `run` the session.**
/// Every check of the engine at the start runs.
pub fn with_session(slots: u64, run: impl FnOnce(Live<'_>)) {
    let m = model().unwrap_or_else(|e| panic!("the model: {e}"));
    let plans = plans(&m, slots).unwrap_or_else(|e| panic!("the plans: {e}"));
    let context = m.max_context_tokens;
    let data = model_of(m.reference.data);
    let load = plans
        .plans
        .iter()
        .position(|p| p.role == PlanRole::Load)
        .expect("a load plan");
    let serving = plans
        .plans
        .iter()
        .zip(0..)
        .filter_map(|(p, q)| match p.role {
            PlanRole::Serving(c) => Some((q, c)),
            _ => None,
        });
    let serving = serving.collect();
    let d = &plans.deployment;
    let verified = made_up::verified::<Library>(&data, d).unwrap_or_else(|e| panic!("{e}"));
    let long = |name: &str| -> u64 {
        let mut tensors = data.weights.iter().flat_map(|w| &w.tensors);
        tensors
            .find(|t| t.name == name)
            .expect("a tensor")
            .shape
            .iter()
            .product()
    };
    let (header, bytes) = checkpoint::file(&data.weights, |name| numbers(name, long(name)));
    let pins = [file_digest(&[&header[..], &bytes[..]].concat())];
    let Ok(file) = CheckpointFile::<Safetensors>::check(header, bytes, &pins[0]) else {
        panic!("the file does not read")
    };
    let files = vec![file];
    let from = Sources {
        load_plan: load,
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
    let ranges = CpuRanges {
        host_first: 1 << 32,
        host_size: 1 << 28,
        dev_first: 1 << 34,
        dev_size: 1 << 28,
    };
    let openers = vec![AtDevice {
        device_id: row(false),
        home: row(true),
        opener: CpuOpener {
            number: 0,
            table: table(<Rwkv7 as served::Tiny>::kernels()),
            ranges,
        },
    }];
    let devices =
        OpenedDevices::open(&verified, openers).unwrap_or_else(|e| panic!("the device: {e:?}"));
    let kernel = HostKernels {
        first: HostSliceKernel,
        second: FillKernel,
    };
    let startup = VerifiedStartup::open::<_, _>(verified, kernel, &from)
        .unwrap_or_else(|e| panic!("verified startup: {e:?}"));
    let (homes, of) = place_allocation_ranges(d).unwrap_or_else(|e| panic!("the homes: {e:?}"));
    let options = SessionOptions {
        remembered_aux_inputs: 16,
        session: SessionNumber::next().expect("a session number"),
        codec: TensorCodec::Int(WordKindData::U32),
        max_request_tokens: context,
        live: 8,
        queue: 64,
        // No store of pages, so no block table and no cache.
        sizes: PathSizes {
            side_by_side_tokens: 0,
            homes,
            allocation_homes: of,
            limit: 1 << 30,
            tables: vec![],
            stores: (vec![], vec![]),
            depth: 1,
            host_cache: None,
        },
        salt: 3,
        request_slots: usize::try_from(slots).expect("few slots"),
        multi_gpu_limits: MultiGpuLimits {
            depth: 1,
            feed: false,
        },
        retained_steps_by_store: Vec::new(),
    };
    // The policy keeps equal beginnings by pages. It is opened, and has nothing to keep.
    let Ok(cache) = RadixConfig::try_new(4, 4) else {
        panic!("the policy's sizes")
    };
    let mut parts = devices.into_parts();
    let seal = seal_of(&startup, &files, &mut parts);
    let devices = parts.whole(Ghost::assume_new());
    let (owner, front, _asked): (Execution<'_>, _, _) =
        Execution::open(startup, files, devices, cache, options, seal)
            .unwrap_or_else(|e| panic!("the session: {}", refused(&e.0)));
    let edges = owner.shape().expect("a session that runs").edges;
    let request_slots = vec![false; usize::try_from(slots).expect("few slots")];
    run(Live {
        owner: Some(owner),
        front,
        edges,
        plans: serving,
        request_slots,
    });
}

/// Why the session did not open.
fn refused(e: &SessionRefused) -> String {
    match e {
        SessionRefused::Path(why) => format!("the path: {why:?}"),
        SessionRefused::Load(_) => "the load".into(),
        SessionRefused::Weights => "the weights".into(),
        SessionRefused::LoadReadsBack => "the load reads back".into(),
        SessionRefused::Schema(why) => format!("the graph: {why:?}"),
        SessionRefused::Values(why) => format!("the auxiliary inputs of requests: {why:?}"),
        SessionRefused::Window { plan, store } => {
            format!("plan {plan}: store {store} of pages and its window")
        }
        SessionRefused::RequestExceedsPlanRange {
            plan,
            store,
            max_request_tokens: places,
            most,
        } => {
            format!("plan {plan}: {places} rows a request, and facts of store {store} for {most}")
        }
        SessionRefused::WindowElsewhere { store } => {
            format!("store {store} is not where the graph names it")
        }
        SessionRefused::WindowReads { store, back, reads } => {
            format!("store {store} keeps {back} steps, and the graph reads {reads:?}")
        }
        SessionRefused::WindowUnsaid { store, reads } => {
            format!("store {store} keeps all, and the graph reads its last {reads} steps")
        }
        SessionRefused::WindowsUnlike { first, store } => {
            format!("stores {first} and {store} keep other steps")
        }
        SessionRefused::WindowRoom { store, back, lacks } => {
            format!("store {store} has too few pages for {back} steps: {lacks:?}")
        }
        SessionRefused::StoresNotOpened => "a store of the library".into(),
        SessionRefused::OfferedUnitsMissing => "a store offers units and has none".into(),
        SessionRefused::MixedStores => "stores of both kinds".into(),
        SessionRefused::StoreManagedInFlight { submissions } => {
            format!("{submissions} submissions in flight, and a store has its own units")
        }
        SessionRefused::NoSparePlace { kind, live, places } => {
            format!("{kind} has {places} places for {live} live requests and one more")
        }
        SessionRefused::PlanLacksStore { plan, store } => {
            format!("plan {plan} lacks store {store}")
        }
        SessionRefused::NoRequestSlots => "no request slot".into(),
        SessionRefused::PlanHasSeveralStores { plan, stores } => {
            format!("plan {plan} has {stores} stores")
        }
        SessionRefused::RoundsLeaveSeveral { units } => {
            format!("{units} states a request, and an answer is written in rounds")
        }
        SessionRefused::RoundsNeedRequestSlots => {
            "a store that hands out its own units, and an answer is written in rounds".into()
        }
        SessionRefused::RoundsBesidePass { plan } => {
            format!("plan {plan} only proposes tokens, and an answer is written in rounds")
        }
        SessionRefused::PromptLeavesState { plan } => {
            format!(
                "plan {plan} leaves a state behind a prompt, and an answer is written in rounds"
            )
        }
        SessionRefused::RequestLeaf { plan, leaf, why } => {
            format!("plan {plan}, leaf {leaf} by the request: {why:?}")
        }
        SessionRefused::StoreRoom {
            kind,
            record,
            places,
        } => {
            format!("a store of {kind} for {places} requests, and records of {record}")
        }
        SessionRefused::NoStatePerStep { kind } => {
            format!("a store of {kind} with one state a request")
        }
        SessionRefused::StepInputForm => "the row's form".into(),
        SessionRefused::Filler(why) => format!("the filler: {why:?}"),
        SessionRefused::DepthOnSeveral | SessionRefused::FeedOnSeveral => "several devices".into(),
    }
}
