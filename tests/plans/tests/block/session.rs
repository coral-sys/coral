//! **The tiny block-diffusion model in the engine's own session on the CPU backend**:
//! `CheckedExecution` over the CPU device, opened, asked, submitted to, observed, delivered from
//! and closed by its public calls. No server opens these plans: the test says which request goes
//! next and when to wait. The plans are the builder's own; each kernel is declared to be what the
//! plans say. The block after every round is compared with the separate program of [`crate::run`].
//! It proves nothing.
use crate::cpu_open::{refused, table};
use crate::run::{built, Reference, CONTEXT, PROMPTS};
use coral_simulated_backend::backend::{CpuBackend, CpuOpener, CpuRanges};
use coral_runtime_execution::session::control::intake::SubmissionSender;
use coral_runtime_execution::session::control::{CallErr, SessionNumber, Stream};
use coral_runtime_session::execution_state::calls::SessionOptions;
use coral_runtime_session::execution_state::several::MultiGpuLimits;
use coral_runtime_session::execution_state::names::{
    NamedBatchedRequest, InputSource, ReqName, SentInvocation, StepName,
};
use coral_runtime_session::execution_state::checked_execution::CheckedExecution;
use coral_runtime_session::execution_state::request_slots::RequestSlotUpdate;
use coral_runtime_execution::session::startup::{VerifiedStartup, Sources};
use coral_runtime_execution::session::startup_rows::seal_of;
use coral_runtime_execution::session::path::open::PathSizes;
use coral_runtime_execution::session::path::place::place_allocation_ranges;
use coral_format_tensor::safetensors::Safetensors;
use coral_kernel_host::fill::FillKernel;
use coral_model_diffusion::graph::BlockDiffusion;
use coral_planner_block_diffusion::plan::{INPUT_PLAN, LOAD_PLAN, ROUND_PLAN};
use coral_plan_ir::data::DeviceKindData;
use coral_spec::model::value::{RuleIx, TensorCodec, WordKindData};
use coral_plan_verifier::from_wire::origins_of;
use coral_plan_verifier::verify::verify_deployment;
use coral_policy_prefix_cache::{RadixCache, RadixConfig};
use coral_runtime_plugin::plugin::checkpoint::file::CheckpointFile;
use coral_runtime_plugin::plugin::open::{AtDevice, OpenedDevices};
use coral_runtime_plugin::plugin::tensor::TensorData;
use coral_runtime_plugin::plugin::{End, NamedTensor, Request, StreamItem};
use coral_runtime_plugin::plugin::checkpoint::pieces::file_digest;
use coral_test_plans::block::{config, weights, BlockLibrary, Rounds, SCHEDULE};
use coral_test_plans::read::model;
use coral_test_plans::made_up::{self, Kernels};
use coral_test_plans::checkpoint;
use vstd::prelude::Ghost;

type Execution<'a> = CheckedExecution<
    'a,
    RadixCache,
    BlockLibrary<Kernels>,
    Rounds,
    Safetensors,
    CpuBackend,
    FillKernel,
    u64,
>;

/// A session that the test drives, and the requests' way in.
struct Live<'a> {
    owner: Option<Execution<'a>>,
    front: SubmissionSender<u64>,
    /// The graph's parent edges, and the place among them of the one on which a step follows the
    /// one before it.
    edges: (Vec<u64>, usize),
}

/// A request under way.
struct Client {
    name: ReqName,
    root: StepName,
    prompt: u32,
    /// Its last input step, once its input is in, and its last step.
    input: Option<StepName>,
    last: Option<StepName>,
    stream: Stream<u64>,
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

    fn admit(&mut self, prompt: &[i64]) -> Client {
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
        // One request at a time, always at the first request slot.
        assert!(
            self.call(|o| o.update_request_slot(0, RequestSlotUpdate::Claim)),
            "its request slot is free"
        );
        Client {
            name,
            root,
            prompt: prompt.len() as u32,
            input: None,
            last: None,
            stream,
        }
    }

    /// The next record of `c`: its input, else a round.
    fn send(&mut self, c: &mut Client) -> Result<SentInvocation, String> {
        let (edges, chain) = &self.edges;
        let of = |i: usize| match c.input {
            None => c.root,
            Some(x) if i != *chain => x,
            // A first round follows no round, which the root stands for.
            Some(_) => c.last.unwrap_or(c.root),
        };
        let parents: Vec<_> = edges.iter().enumerate().map(|(i, e)| (*e, of(i))).collect();
        let (plan, take) = match c.input {
            None => (
                INPUT_PLAN,
                InputSource::Input {
                    root: c.root,
                    lo: 0,
                    hi: c.prompt,
                },
            ),
            Some(_) => (ROUND_PLAN, InputSource::Parent),
        };
        let request = NamedBatchedRequest {
            batch_index: 0,
            parents,
            take,
            proposed_tokens: vec![],
            marks: vec![],
        };
        if c.input.is_some() {
            // Each round goes on from the prompt: its steps stay, and of a round before this one
            // none does.
            let stay = if c.last.is_none() {
                c.prompt as usize
            } else {
                0
            };
            assert!(
                self.call(|o| o.update_request_slot(0, RequestSlotUpdate::Stays(stay))),
                "{stay} steps stay"
            );
        }
        let sent = why(self.call(|o| o.submit_plan(plan as u32, &[request], &[0])))?;
        let step = sent.steps[0].steps.last().copied();
        match c.input {
            None => c.input = step,
            Some(_) => c.last = step,
        }
        Ok(sent)
    }

    /// Waits for record `sent`, and delivers what it brings back: the tokens of each output, and
    /// whether the request ended.
    fn finish(
        &mut self,
        c: &Client,
        sent: &SentInvocation,
    ) -> Result<(Vec<Vec<i64>>, bool), String> {
        why(self.call(|o| o.wait_for(sent.invocation)))?;
        let (mut blocks, mut over) = (vec![], false);
        for p in sent.steps.iter().flat_map(|added_steps| &added_steps.reads) {
            let n = why(self.call(|o| o.readback(*p)))?;
            let (_, out) = self
                .owner
                .as_ref()
                .and_then(|o| o.look_output(n))
                .ok_or("no output waits")?;
            blocks.push(words(&out.bytes));
            over |= why(self.call(|o| o.deliver(c.name, &[n])))?.ended.is_some();
        }
        Ok((blocks, over))
    }

    /// Runs `c` to its end, a record at a time: the block after each round.
    fn run_to_end(&mut self, c: &mut Client) -> Result<Vec<Vec<i64>>, String> {
        let mut blocks = vec![];
        for round in 0..=SCHEDULE.len() {
            let sent = self
                .send(c)
                .map_err(|e| format!("record {round} of the request: {e}"))?;
            let (more, over) = self
                .finish(c, &sent)
                .map_err(|e| format!("the end of record {}: {e}", sent.invocation.0))?;
            blocks.extend(more);
            if over {
                return Ok(blocks);
            }
        }
        Err("more rounds than the schedule has".into())
    }
}

fn words(bytes: &[u8]) -> Vec<i64> {
    bytes
        .chunks_exact(8)
        .map(|w| i64::from_le_bytes(w.try_into().expect("8 bytes")))
        .collect()
}

/// What a client got: its tokens, and whether its stream ended as it should.
fn heard(c: &mut Client) -> (Vec<i64>, bool) {
    let mut got = vec![];
    while let Some(x) = c.stream.try_read_token().map(|w| w.open().1) {
        match x {
            StreamItem::Chunk(c) => got.extend(words(c.data.as_ref().bytes)),
            StreamItem::End(e) => return (got, matches!(e, End::Done)),
        }
    }
    (got, false)
}

#[test]
fn a_session_serves_a_block() {
    let plans = built(CONTEXT).0.data;
    let origins = origins_of(made_up::origins(&plans).expect("origins"));
    let d = &plans;
    let m = model(&BlockDiffusion, config(CONTEXT)).expect("a model");
    let verified = verify_deployment::<BlockLibrary<Kernels>>(&m, d, &origins)
        .expect("the plan verifier accepts it");
    let stored = weights(CONTEXT).expect("weights");
    let values = |name: &str| {
        stored
            .iter()
            .find(|w| w.name == name)
            .expect("a weight")
            .values
            .clone()
    };
    let (header, data) = checkpoint::file(&m.weights, values);
    let digest = file_digest(&[&header[..], &data[..]].concat());
    let Ok(file) = CheckpointFile::<Safetensors>::check(header, data, &digest) else {
        panic!("the file does not read")
    };
    let (files, pins) = (vec![file], [digest]);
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
    let openers = vec![AtDevice {
        device_id: row(false),
        home: row(true),
        opener: CpuOpener {
            number: 0,
            table: table(),
            ranges,
        },
    }];
    let devices =
        OpenedDevices::open(&verified, openers).unwrap_or_else(|e| panic!("the device: {e:?}"));
    let startup = VerifiedStartup::open::<_, ()>(verified, FillKernel, &from)
        .unwrap_or_else(|e| panic!("verified startup: {e:?}"));
    let (homes, of) = place_allocation_ranges(d).unwrap_or_else(|e| panic!("the homes: {e:?}"));
    let options = SessionOptions {
        remembered_aux_inputs: 16,
        session: SessionNumber::next().expect("a session number"),
        codec: TensorCodec::Int(WordKindData::I64),
        max_request_tokens: 64,
        live: 8,
        queue: 8,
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
        request_slots: 1,
        multi_gpu_limits: MultiGpuLimits {
            depth: 1,
            feed: false,
        },
        retained_steps_by_store: Vec::new(),
    };
    let Ok(cache) = RadixConfig::try_new(16, 4) else {
        panic!("the policy's sizes")
    };
    // The seal comes from the devices' own right.
    let mut parts = devices.into_parts();
    let seal = seal_of(&startup, &files, &mut parts);
    let devices = parts.whole(Ghost::assume_new());
    let (owner, front, _asked): (Execution<'_>, _, _) =
        Execution::open(startup, files, devices, cache, options, seal)
            .unwrap_or_else(|e| panic!("the session: {}", refused(&e.0)));
    let shape = owner.shape().expect("a session that runs");
    let edges = (
        shape.edges.clone(),
        usize::try_from(shape.chain).expect("a place"),
    );
    let mut live = Live {
        owner: Some(owner),
        front,
        edges,
    };
    let reference = Reference::new(CONTEXT);
    for (p, prompt) in PROMPTS.iter().enumerate() {
        let mut c = live.admit(prompt);
        let rounds = live
            .run_to_end(&mut c)
            .unwrap_or_else(|e| panic!("prompt {p}: {e}"));
        let want = reference.blocks(prompt);
        assert_eq!(
            (rounds.len(), &rounds),
            (SCHEDULE.len(), &want),
            "prompt {p}: the block after each round"
        );
        assert_eq!(
            heard(&mut c),
            (want.last().expect("a block").clone(), true),
            "prompt {p}: what the client got"
        );
        assert!(
            live.call(|o| o.update_request_slot(0, RequestSlotUpdate::Leave)),
            "prompt {p}: its request slot is left"
        );
        for s in [c.last, c.input].into_iter().flatten() {
            why(live.call(|o| o.drop_step(s))).unwrap_or_else(|e| panic!("prompt {p}: {e}"));
        }
    }
    assert!(
        live.owner.take().expect("the session").close().0.is_ok(),
        "the close"
    );
}
