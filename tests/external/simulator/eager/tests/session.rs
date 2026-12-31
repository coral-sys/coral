//! **A served model on a device without graphs.** The tiny RWKV-7 of `../../rwkv7`, in Coral's own
//! session, on the simulated CPU as an `EagerBackend`.
//!
//! The planner's plans ask for graphs: the session refuses to open by the device's own words, and
//! nothing was handed to the device. The same plans with `captured: None` pass the plan verifier,
//! open, and give the words of the model's reference. Nobody falls back by itself: whoever plans
//! says so, in the plan's data. Test runs, not verified.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_simulated_backend::backend::{CpuBackend, CpuOpener, CpuRanges};
use coral_simulated_driver::device::{CpuKernel, KernelTable};
use coral_runtime_execution::session::control::intake::SubmissionSender;
use coral_runtime_execution::session::control::{CallErr, SessionNumber};
use coral_runtime_execution::session::path::capture::PlansNotCaptured;
use coral_runtime_execution::session::path::open::{PathRefused, PathSizes};
use coral_runtime_execution::session::path::place::place_allocation_ranges;
use coral_runtime_execution::session::startup::{Sources, VerifiedStartup};
use coral_runtime_execution::session::startup_rows::seal_of;
use coral_format_tensor::safetensors::Safetensors;
use coral_runtime_session::execution_state::calls::{SessionOptions, SessionRefused};
use coral_runtime_session::execution_state::names::{NamedBatchedRequest, InputSource};
use coral_runtime_session::execution_state::checked_execution::CheckedExecution;
use coral_runtime_session::execution_state::request_slots::RequestSlotUpdate;
use coral_runtime_session::execution_state::several::MultiGpuLimits;
use coral_kernel_host::either::HostKernels;
use coral_kernel_host::fill::FillKernel;
use coral_kernel_host::kernel::HostSliceKernel;
use coral_plan_ir::data::DeviceKindData;
use coral_plan_verifier::model_wire::model_of;
use coral_planner_lm::plan::PlanRole;
use coral_policy_prefix_cache::{RadixCache, RadixConfig};
use coral_runtime_plugin::plugin::backend::{Fault, FaultKind, FaultOrigin};
use coral_runtime_plugin::plugin::checkpoint::file::CheckpointFile;
use coral_runtime_plugin::plugin::open::{AtDevice, OpenedDevices};
use coral_runtime_plugin::plugin::tensor::TensorData;
use coral_runtime_plugin::plugin::{End, NamedTensor, Request, StreamItem};
use coral_runtime_plugin::plugin::checkpoint::pieces::file_digest;
use coral_test_plans::read::ReadPlans;
use coral_test_plans::{checkpoint, made_up};
use coral_spec::model::value::{RuleIx, TensorCodec, WordKindData};
use external_simulator_eager::{Asked, Counted, CountedOpener};
use coral_runtime_plugin::plugin::eager::{EagerBackend, EagerOpener, NO_GRAPHS};
use rwkv7_library::Rule;
use rwkv7_model::Rwkv7;
use rwkv7_run::served::Tiny;
use rwkv7_run::{model, numbers, plans, reference};
use std::sync::atomic::Ordering;
use std::sync::Arc;
use vstd::prelude::Ghost;

type Library = <Rwkv7 as Tiny>::Library;
type Host = HostKernels<HostSliceKernel, FillKernel>;
type Execution<'a> = CheckedExecution<
    'a,
    RadixCache,
    Library,
    Rule,
    Safetensors,
    EagerBackend<Counted<CpuBackend>>,
    Host,
    u64,
>;

/// A prompt and the tokens that the reference gives for it.
type Case = (Vec<u32>, Vec<u32>);

fn cases() -> Vec<Case> {
    let ids = |v: &serde_json::Value| -> Vec<u32> {
        v.as_array()
            .expect("ids")
            .iter()
            .map(|x| x.as_u64().expect("an id") as u32)
            .collect()
    };
    let all = reference();
    all["cases"]
        .as_array()
        .expect("cases")
        .iter()
        .map(|c| (ids(&c["prompt"]), ids(&c["tokens"])))
        .collect()
}

/// The kernels of the simulated CPU, Coral's and the model's, under the digests of their code.
fn table() -> KernelTable {
    let known = coral_cpu_kernels::table().unwrap_or_else(|_| panic!("the kernels"));
    let mut entries: Vec<([u8; 32], CpuKernel)> = vec![];
    for d in coral_cpu_kernels::codes().map(|c| c.digest()) {
        if !entries.iter().any(|(e, _)| *e == d) {
            entries.push((d, known.get(&d).expect("a kernel")));
        }
    }
    entries.extend(Rwkv7::kernels());
    KernelTable::new(entries).unwrap_or_else(|_| panic!("two kernels with one digest"))
}

fn why<T>(r: Result<T, CallErr>) -> T {
    r.unwrap_or_else(|e| panic!("the session: {e:?}"))
}

/// One request at a time, from its prompt to its last token.
struct Drive<'a> {
    owner: Option<Execution<'a>>,
    front: SubmissionSender<u64>,
    edges: Vec<u64>,
    plan: u32,
}

impl<'a> Drive<'a> {
    fn call<T>(&mut self, f: impl FnOnce(Execution<'a>) -> (Execution<'a>, T)) -> T {
        let (o, r) = f(self.owner.take().expect("the session is there"));
        self.owner = Some(o);
        r
    }

    /// The tokens that a greedy request for `most` tokens after `prompt` hears.
    fn answer(&mut self, prompt: &[u32], most: u32) -> Vec<u32> {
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
        let request = Request {
            inputs: vec![named("prompt", prompt)],
            params,
            rule: RuleIx(0),
        };
        let mut answer = self.front.ask(request, 0);
        let root = self
            .call(CheckedExecution::admit_waiting)
            .requests
            .first()
            .map(|r| r.root)
            .expect("there is room");
        let mut stream = answer
            .take()
            .expect("an answer")
            .unwrap_or_else(|_| panic!("the request was refused"));
        let name = self
            .owner
            .as_ref()
            .and_then(|o| o.request_of(root))
            .expect("the root's request");
        assert!(
            self.call(|o| o.update_request_slot(0, RequestSlotUpdate::Claim)),
            "the one request slot is free"
        );
        let (mut place, mut last, mut next, mut over) = (0, None, None, false);
        while !over {
            let take = match next.take() {
                Some(readout) => InputSource::Fed {
                    readout,
                    lo: 0,
                    hi: 1,
                },
                None => InputSource::Input {
                    root,
                    lo: place,
                    hi: place + 1,
                },
            };
            let parents = self
                .edges
                .iter()
                .map(|e| (*e, last.unwrap_or(root)))
                .collect();
            let row = NamedBatchedRequest {
                batch_index: 0,
                parents,
                take,
                proposed_tokens: vec![],
                marks: vec![],
            };
            let plan = self.plan;
            let sent = why(self.call(|o| o.submit_plan(plan, &[row], &[0])));
            let added = sent.steps.first().expect("a row adds steps");
            place += 1;
            if let Some(before) = last.replace(*added.steps.last().expect("a step")) {
                why(self.call(|o| o.drop_step(before)));
            }
            why(self.call(|o| o.wait_for(sent.invocation)));
            for p in &added.reads {
                let out = why(self.call(|o| o.readback(*p)));
                over = why(self.call(|o| o.deliver(name, &[out]))).ended.is_some();
                next = Some(out);
            }
            assert!(
                self.call(|o| o.update_request_slot(0, RequestSlotUpdate::Judged(place as usize)))
            );
        }
        assert!(self.call(|o| o.update_request_slot(0, RequestSlotUpdate::Leave)));
        why(self.call(|o| o.drop_step(last.expect("a step"))));
        let mut heard = vec![];
        while let Some(x) = stream.try_read_token().map(|w| w.open().1) {
            match x {
                StreamItem::Chunk(c) => {
                    let bytes = c.data.as_ref().bytes.chunks_exact(4);
                    heard.extend(bytes.map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]])));
                }
                StreamItem::End(e) => {
                    assert!(matches!(e, End::Done), "the stream ends as it should")
                }
            }
        }
        heard
    }
}

/// **Opens a session for `plans` on the simulated CPU as an `EagerBackend`**, by every check of the
/// engine at the start, and answers `cases` one after another. `asked` counts what the device was
/// asked. A refused session has to leave the device at rest.
#[allow(
    clippy::result_large_err,
    reason = "a refusal is built once, when the session opens, and ends it"
)]
fn answers(
    plans: &ReadPlans,
    asked: &Arc<Asked>,
    cases: &[Case],
) -> Result<Vec<Vec<u32>>, SessionRefused> {
    let m = model().expect("a model");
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
        .position(|p| matches!(p.role, PlanRole::Serving(_)));
    let plan = serving.expect("a serving plan") as u32;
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
    let opener = CountedOpener {
        opener: CpuOpener {
            number: 0,
            table: table(),
            ranges,
        },
        asked: Arc::clone(asked),
    };
    let openers = vec![AtDevice {
        device_id: row(false),
        home: row(true),
        opener: EagerOpener { opener },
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
        request_slots: 1,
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
    let opened: Result<(Execution<'_>, _, _), _> =
        Execution::open(startup, files, devices, cache, options, seal);
    let (owner, front, _asked) = match opened {
        Ok(x) => x,
        Err((why, closed)) => {
            assert!(
                closed.is_ok(),
                "the device of a refused session comes to rest"
            );
            return Err(why);
        }
    };
    let edges = owner.shape().expect("a session that runs").edges;
    let mut drive = Drive {
        owner: Some(owner),
        front,
        edges,
        plan,
    };
    let heard = cases
        .iter()
        .map(|(prompt, words)| drive.answer(prompt, words.len() as u32))
        .collect();
    assert!(
        drive.owner.take().expect("the session").close().0.is_ok(),
        "the close"
    );
    Ok(heard)
}

/// The planner's plans for one request at a time.
fn planned() -> ReadPlans {
    plans(&model().expect("a model"), 1).unwrap_or_else(|e| panic!("the plans: {e}"))
}

/// **A plan that asks for a graph is refused by name and before anything runs.** The words are
/// `EagerBackend`'s.
#[test]
fn plans_that_ask_for_graphs_are_refused_before_anything_is_submitted() {
    let plans = planned();
    assert!(
        plans.deployment.plans.iter().any(|p| p.captured.is_some()),
        "the planner asks for graphs"
    );
    let asked = Arc::new(Asked::default());
    let Err(SessionRefused::Path(PathRefused::Capture(PlansNotCaptured::Graph(f)))) =
        answers(&plans, &asked, &[])
    else {
        panic!("another answer than a refused capture")
    };
    let no_graphs = Fault {
        kind: FaultKind::Device,
        origin: FaultOrigin::Backend,
        driver_code: 0,
        reason: NO_GRAPHS,
        index: None,
    };
    assert_eq!(f, no_graphs);
    assert_eq!(
        asked.tried.load(Ordering::SeqCst),
        0,
        "no launch and no copy was even tried"
    );
}

/// **The clean twin**: the same plans, and nothing asks for a graph.
#[test]
fn the_same_plans_without_graphs_serve_the_references_words() {
    let mut plans = planned();
    plans
        .deployment
        .plans
        .iter_mut()
        .for_each(|p| p.captured = None);
    let (asked, cases) = (Arc::new(Asked::default()), cases());
    let heard =
        answers(&plans, &asked, &cases).unwrap_or_else(|_| panic!("the session did not open"));
    let right: Vec<Vec<u32>> = cases.into_iter().map(|(_, words)| words).collect();
    assert_eq!(heard, right);
    let tried = asked.tried.load(Ordering::SeqCst);
    println!("{} requests, {tried} launches and copies", right.len());
    assert!(tried > 0);
}
