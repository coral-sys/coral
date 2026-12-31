//! Coral's tiny block-diffusion model in the engine's own session on the simulated CPU, driven by a
//! loop that names each parent of a round. For `tests/restart.rs`. A test run, not verified.
#![forbid(unsafe_code)]
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "a test's own library fails the test loudly"
)]
use coral_simulated_backend::backend::{CpuBackend, CpuOpener, CpuRanges};
use coral_runtime_execution::session::control::intake::SubmissionSender;
use coral_runtime_execution::session::control::{CallErr, SessionNumber, Stream};
use coral_runtime_execution::session::path::open::PathSizes;
use coral_runtime_execution::session::path::place::place_allocation_ranges;
use coral_runtime_execution::session::startup::{Sources, VerifiedStartup};
use coral_runtime_execution::session::startup_rows::seal_of;
use coral_format_tensor::safetensors::Safetensors;
use coral_runtime_session::execution_state::calls::SessionOptions;
use coral_runtime_session::execution_state::names::{
    NamedBatchedRequest, InputSource, RequestEndReason, HostOutputName, ReqName, SentInvocation,
    StepName,
};
use coral_runtime_session::execution_state::checked_execution::CheckedExecution;
use coral_runtime_session::execution_state::request_slots::RequestSlotUpdate;
use coral_runtime_session::execution_state::several::MultiGpuLimits;
use coral_kernel_host::fill::FillKernel;
use coral_block_diffusion_plugins::{BlockLibrary, Rounds};
use coral_model_diffusion::graph::{BlockDiffusion, EDGE_PROMPT, EDGE_ROUND};
use coral_planner_block_diffusion::plan::{INPUT_PLAN, LOAD_PLAN, ROUND_PLAN};
use coral_plan_ir::data::DeviceKindData;
use coral_policy_prefix_cache::{RadixCache, RadixConfig};
use coral_runtime_plugin::plugin::checkpoint::pieces::file_digest;
use coral_runtime_plugin::plugin::checkpoint::file::CheckpointFile;
use coral_runtime_plugin::plugin::open::{AtDevice, OpenedDevices};
use coral_runtime_plugin::plugin::tensor::TensorData;
use coral_runtime_plugin::plugin::{End, NamedTensor, Request, StreamItem};
use coral_test_plans::block::{config, plans, weights};
use coral_test_plans::{checkpoint, made_up, read};
use coral_spec::model::value::{RuleIx, TensorCodec, WordKindData};
use std::sync::atomic::{AtomicU64, Ordering};
use vstd::prelude::Ghost;

/// The most tokens of a prompt.
const CONTEXT: i64 = 6;
type Library = BlockLibrary<made_up::Kernels>;
type Execution<'a> =
    CheckedExecution<'a, RadixCache, Library, Rounds, Safetensors, CpuBackend, FillKernel, u64>;

/// A session that runs.
pub struct Live<'a> {
    owner: Option<Execution<'a>>,
    front: SubmissionSender<u64>,
}

/// A request in slot 0.
pub struct Client {
    name: ReqName,
    /// Its root.
    pub root: StepName,
    input: StepName,
    prompt_tokens: usize,
    /// The steps of its rounds.
    rounds: Vec<StepName>,
    over: bool,
    stream: Stream<u64>,
}

/// A round that came back and was given to nobody yet.
pub struct Completed {
    /// Its step.
    pub step: StepName,
    /// Its block.
    pub block: Vec<i64>,
    out: HostOutputName,
}

/// All that a client's stream gave.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Heard {
    /// Each block, and whether it was said to be the last word on its places.
    pub blocks: Vec<(Vec<i64>, bool)>,
    /// The ends: whether each was the rule's own.
    pub ends: Vec<bool>,
}

fn words(bytes: &[u8]) -> Vec<i64> {
    bytes
        .chunks_exact(8)
        .map(|w| i64::from_le_bytes(w.try_into().expect("8 bytes")))
        .collect()
}

/// A row that the session refused, in words: its plan, each parent by its edge and the place of its
/// step, and what it takes in.
fn said_row(plan: usize, parents: &[(u64, StepName)], take: InputSource, edges: &[u64]) -> String {
    let on: Vec<_> = parents
        .iter()
        .map(|(e, s)| format!("edge {e}: step {}.{}", s.slot, s.generation))
        .collect();
    let takes = match take {
        InputSource::Input { lo, hi, .. } => format!("the prompt's tokens {lo}..{hi}"),
        InputSource::Parent => "nothing".into(),
        _ => "a token".into(),
    };
    format!(
        "a row of plan {plan} behind {on:?} that takes in {takes}; the graph's edges are {edges:?}"
    )
}

impl Client {
    /// Reads on, behind `all`.
    pub fn hear(&mut self, all: &mut Heard) {
        while let Some(x) = self.stream.try_read_token().map(|w| w.open().1) {
            match x {
                StreamItem::Chunk(c) => all.blocks.push((words(c.data.as_ref().bytes), c.settled)),
                StreamItem::End(e) => all.ends.push(matches!(e, End::Done)),
            }
        }
    }
}

impl<'a> Live<'a> {
    fn call<T>(&mut self, f: impl FnOnce(Execution<'a>) -> (Execution<'a>, T)) -> T {
        let (o, r) = f(self.owner.take().expect("the session is there"));
        self.owner = Some(o);
        r
    }

    fn submit(
        &mut self,
        plan: usize,
        before: StepName,
        input: StepName,
        take: InputSource,
    ) -> Result<SentInvocation, CallErr> {
        // The session wants the parents in the order of the graph's edges, which is its own to say.
        let edges = self
            .owner
            .as_ref()
            .and_then(Execution::shape)
            .expect("a session that runs")
            .edges;
        let of = |e: &u64| match *e {
            EDGE_ROUND => before,
            EDGE_PROMPT => input,
            e => panic!("the graph has an edge {e}"),
        };
        let parents: Vec<_> = edges.iter().map(|e| (*e, of(e))).collect();
        let said = said_row(plan, &parents, take, &edges);
        let request = NamedBatchedRequest {
            batch_index: 0,
            parents,
            take,
            proposed_tokens: vec![],
            marks: vec![],
        };
        let sent = self.call(|o| o.submit_plan(plan as u32, &[request], &[0]));
        if let Err(e) = &sent {
            println!("{e:?}: {said}");
        }
        sent
    }

    /// A request takes slot 0, and its prompt goes in.
    pub fn begin(&mut self, prompt: &[i64]) -> Client {
        let bytes = prompt.iter().flat_map(|w| w.to_le_bytes()).collect();
        let data = TensorData {
            codec: TensorCodec::Int(WordKindData::I64),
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
        assert!(
            self.call(|o| o.update_request_slot(0, RequestSlotUpdate::Claim)),
            "the slot is free"
        );
        let take = InputSource::Input {
            root,
            lo: 0,
            hi: prompt.len() as u32,
        };
        let sent = self
            .submit(INPUT_PLAN, root, root, take)
            .unwrap_or_else(|e| panic!("the prompt: {e:?}"));
        self.call(|o| o.wait_for(sent.invocation))
            .unwrap_or_else(|e| panic!("the prompt's record: {e:?}"));
        let input = *sent.steps[0].steps.last().expect("the prompt's last step");
        Client {
            name,
            root,
            input,
            prompt_tokens: prompt.len(),
            rounds: vec![],
            over: false,
            stream,
        }
    }

    /// A round of `c` behind `before`, sent and waited for. It is given to nobody yet.
    ///
    /// # Errors
    /// What the session refuses as the round is sent, in words.
    pub fn round(&mut self, c: &mut Client, before: StepName) -> Result<Completed, String> {
        // Each round goes on from the prompt: its steps stay in the slot, and of a round before
        // none does.
        let stay = if c.rounds.is_empty() {
            c.prompt_tokens
        } else {
            0
        };
        if !self.call(|o| o.update_request_slot(0, RequestSlotUpdate::Stays(stay))) {
            return Err(format!("the slot does not let {stay} steps stay"));
        }
        let sent = self
            .submit(ROUND_PLAN, before, c.input, InputSource::Parent)
            .map_err(|e| format!("{e:?}"))?;
        let step = *sent.steps[0].steps.last().expect("a step");
        c.rounds.push(step);
        self.call(|o| o.wait_for(sent.invocation))
            .unwrap_or_else(|e| panic!("a wait: {e:?}"));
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
        Ok(Completed {
            step,
            block: words(&value.bytes),
            out,
        })
    }

    /// Hands the block on.
    ///
    /// # Errors
    /// What the session refuses at the delivery.
    pub fn deliver(&mut self, c: &mut Client, back: &Completed) -> Result<(), CallErr> {
        c.over |= self
            .call(|o| o.deliver(c.name, &[back.out]))?
            .ended
            .is_some();
        Ok(())
    }

    /// The client of `c` leaves, if the request is not over, and slot 0 is given back with its
    /// steps. Whether it was.
    pub fn leave(&mut self, c: &Client) -> bool {
        if !c.over {
            let _wake = self.call(|o| o.end_request(c.name, RequestEndReason::Cancelled));
        }
        let freed = self.call(|o| o.update_request_slot(0, RequestSlotUpdate::Leave));
        for s in c.rounds.iter().chain([&c.input, &c.root]) {
            // Refused: the session let go of it before.
            let _gone = self.call(|o| o.drop_step(*s));
        }
        freed
    }

    /// Ends the session. Whether every device came to rest.
    pub fn close(mut self) -> bool {
        self.owner.take().expect("the session").close().0.is_ok()
    }
}

/// Opens the model and gives `run` the session. `every`: the client gets the block of every round,
/// and not the last one alone.
pub fn with_session(every: bool, run: impl FnOnce(Live<'_>)) {
    static HANDLES: AtomicU64 = AtomicU64::new(0);
    let mut d = plans(config(CONTEXT))
        .unwrap_or_else(|e| panic!("{e}"))
        .data;
    let mut m =
        read::model(&BlockDiffusion, config(CONTEXT)).unwrap_or_else(|e| panic!("the model: {e}"));
    // The first word of the rule's row.
    for row in [&mut d.policy.decode, &mut m.decode] {
        row[0].attributes[0] = u64::from(every);
    }
    let verified = made_up::verified::<Library>(&m, &d).unwrap_or_else(|e| panic!("{e}"));
    let stored = weights(CONTEXT).unwrap_or_else(|e| panic!("the weights: {e:?}"));
    let numbers = |name: &str| {
        stored
            .iter()
            .find(|w| w.name == name)
            .expect("a weight")
            .values
            .clone()
    };
    let (header, data) = checkpoint::file(&m.weights, numbers);
    let pins = [file_digest(&[&header[..], &data[..]].concat())];
    let Ok(file) = CheckpointFile::<Safetensors>::check(header, data, &pins[0]) else {
        panic!("the file does not read")
    };
    let files = vec![file];
    let from = Sources {
        load_plan: LOAD_PLAN,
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
    let table = coral_cpu_kernels::table().unwrap_or_else(|_| panic!("the kernels"));
    let opener = CpuOpener {
        number: HANDLES.fetch_add(1, Ordering::Relaxed),
        table,
        ranges,
    };
    let openers = vec![AtDevice {
        device_id: row(false),
        home: row(true),
        opener,
    }];
    let devices =
        OpenedDevices::open(&verified, openers).unwrap_or_else(|e| panic!("the device: {e:?}"));
    let startup = VerifiedStartup::open::<_, ()>(verified, FillKernel, &from)
        .unwrap_or_else(|e| panic!("verified startup: {e:?}"));
    let (homes, of) = place_allocation_ranges(&d).unwrap_or_else(|e| panic!("the homes: {e:?}"));
    let sizes = PathSizes {
        side_by_side_tokens: 0,
        homes,
        allocation_homes: of,
        limit: 1 << 30,
        tables: vec![],
        stores: (vec![], vec![]),
        depth: 1,
        host_cache: None,
    };
    let options = SessionOptions {
        remembered_aux_inputs: 16,
        session: SessionNumber::next().expect("a session number"),
        codec: TensorCodec::Int(WordKindData::I64),
        max_request_tokens: 64,
        live: 8,
        queue: 8,
        sizes,
        salt: 3,
        request_slots: 1,
        multi_gpu_limits: MultiGpuLimits {
            depth: 1,
            feed: false,
        },
        retained_steps_by_store: Vec::new(),
    };
    let Ok(cache) = RadixConfig::try_new(16, 4) else {
        panic!("the cache's sizes")
    };
    let mut parts = devices.into_parts();
    let seal = seal_of(&startup, &files, &mut parts);
    let devices = parts.whole(Ghost::assume_new());
    let opened: Result<(Execution<'_>, _, _), _> =
        Execution::open(startup, files, devices, cache, options, seal);
    let (owner, front, _asked) = opened.unwrap_or_else(|_| panic!("the session is refused"));
    run(Live {
        owner: Some(owner),
        front,
    });
}
