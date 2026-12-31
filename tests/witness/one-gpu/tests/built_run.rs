//! **A real session on the plan that the servers' own builder makes**
//! (`coral_witness_one_gpu::built`): `CheckedExecution` over the CPU backend, opened on the plan to
//! the letter, asked for two tokens after the prompt `[1]`. A test: it proves nothing.
//!
//! It shows two things that the proofs take as given. **The bytes of a record's block at which no
//! value stands are 0** (`told::zeros_between`, a premise of the witness): the lookup of this test
//! reads the whole block. And the memory is where `places` says. Then `one_reaches`, which is
//! proved, says that such a session's state is the example's.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "a test: a broken setup must stop it"
)]
use coral_simulated_backend::backend::{CpuBackend, CpuOpener, CpuRanges};
use coral_simulated_driver::device::{CpuKernel, DeviceMem, KernelArg, KernelTable, OutOfRange};
use coral_runtime_execution::session::control::intake::SubmissionSender;
use coral_runtime_execution::session::control::SessionNumber;
use coral_runtime_execution::session::startup::{VerifiedStartup, Sources};
use coral_runtime_execution::session::startup_rows::seal_of;
use coral_runtime_execution::session::path::open::PathSizes;
use coral_runtime_execution::session::path::place::place_allocation_ranges;
use coral_runtime_session::execution_state::calls::SessionOptions;
use coral_runtime_session::execution_state::names::{
    CompletedInvocations, InvocationId, NamedBatchedRequest, InputSource, StepName,
};
use coral_runtime_session::execution_state::checked_execution::CheckedExecution;
use coral_runtime_session::execution_state::request_slots::RequestSlotUpdate;
use coral_runtime_session::execution_state::several::MultiGpuLimits;
use coral_kernel_host::fill::FillKernel;
use coral_plan_ir::data::DeploymentData;
use coral_plan_verifier::verify::verify_deployment;
use coral_policy_prefix_cache::{RadixCache, RadixConfig};
use coral_runtime_plugin::plugin::checkpoint::file::CheckpointFile;
use coral_runtime_plugin::plugin::checkpoint::{CheckpointFormat, FormatError, TensorEntry};
use coral_runtime_plugin::plugin::open::{AtDevice, OpenedDevices};
use coral_runtime_plugin::plugin::{End, Request, StreamItem};
use coral_runtime_plugin::plugin::checkpoint::pieces::file_digest;
use coral_spec::model::value::{RuleIx, TensorCodec, WordKindData};
use coral_witness_one_gpu::built::data::{deployment, model};
use coral_witness_one_gpu::built::linked::{OneLinked as Linked, OneRule as Rule};
use coral_witness_one_gpu::built::places::{AS_MADE, NAMES, ON_GPU, OUTBOXES, STAGED};
use coral_witness_one_gpu::built::plan_numbers::{LOAD_PLAN, TOKEN_PLAN};
use coral_witness_one_gpu::built::reached::{one_reaches, Given};
use coral_witness_one_gpu::built::size::{POSITION_AT, SETTINGS_AT, TOKEN_AT};
use coral_witness_one_gpu::made_kernels::{origins, Example};
use std::sync::Mutex;
use vstd::prelude::Ghost;

#[path = "support/table.rs"]
mod table;
use table::{refused, u32s, word};

/// A checkpoint file that is the table and nothing else: four `f32` numbers, no header.
struct FloatTable;

impl CheckpointFormat for FloatTable {
    fn prefix_len() -> usize {
        0
    }

    fn header_len(_prefix: &[u8]) -> Option<u64> {
        Some(0)
    }

    fn open(_header: &[u8], file_len: u64) -> Result<Vec<TensorEntry>, FormatError> {
        if file_len != 16 {
            return Err(FormatError::Header);
        }
        let (name, dtype) = (b"table.weight".to_vec(), b"F32".to_vec());
        Ok(vec![TensorEntry {
            name,
            dtype,
            shape: vec![2, 2],
            elem_bytes: 4,
            lo: 0,
            hi: file_len,
        }])
    }
}

/// The file with the table 0, 1, 1, 0, and its digest.
fn checkpoint() -> (CheckpointFile<FloatTable>, [u8; 32]) {
    let data: Vec<u8> = [0f32, 1.0, 1.0, 0.0]
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();
    let pin = file_digest(&data);
    let Ok(file) = CheckpointFile::<FloatTable>::check(vec![], data, &pin) else {
        panic!("the file does not read")
    };
    (file, pin)
}

/// How long a block is.
const BLOCK: usize = 768;

/// The blocks that the lookup saw on the device, a record each, and where each began.
static SEEN: Mutex<Vec<(u64, Vec<u8>)>> = Mutex::new(vec![]);

/// The lookup, which also keeps the whole block that its token stands in.
fn look_and_keep(
    grid: [u32; 3],
    block: [u32; 3],
    args: &[KernelArg],
    mem: &mut DeviceMem,
) -> Result<(), OutOfRange> {
    let first = args[0].word - TOKEN_AT as u64;
    SEEN.lock()
        .expect("no panic before")
        .push((first, mem.read(first, BLOCK)?));
    look(grid, block, args, mem)
}

/// The lookup: the token's row of the table.
fn look(
    _grid: [u32; 3],
    _block: [u32; 3],
    args: &[KernelArg],
    mem: &mut DeviceMem,
) -> Result<(), OutOfRange> {
    let (token, table, to) = (args[0].word, args[1].word, args[2].word);
    let t = u64::from(word(&mem.read(token, 4)?));
    let row = mem.read(table + 8 * t, 8)?.to_vec();
    mem.write(to, &row)
}

/// The sampler: the place of the row's larger number.
fn pick(
    _grid: [u32; 3],
    _block: [u32; 3],
    args: &[KernelArg],
    mem: &mut DeviceMem,
) -> Result<(), OutOfRange> {
    let (logits, to) = (args[0].word, args[3].word);
    let (a, b) = (
        f32::from_bits(word(&mem.read(logits, 4)?)),
        f32::from_bits(word(&mem.read(logits + 4, 4)?)),
    );
    mem.write(to, &i64::from(b > a).to_le_bytes())
}

/// The bytes of `block` at which no value stands: 4 of a token, 28 of settings, 8 of a position
/// have one.
fn between(block: &[u8]) -> Vec<u8> {
    let values = [(TOKEN_AT, 4), (SETTINGS_AT, 28), (POSITION_AT, 8)]
        .map(|(at, n)| at as usize..at as usize + n);
    block
        .iter()
        .enumerate()
        .filter(|(o, _)| !values.iter().any(|v| v.contains(o)))
        .map(|(_, b)| *b)
        .collect()
}

/// The first bytes of these pieces.
fn firsts(v: Vec<coral_runtime_plugin::plugin::backend::DevRange>) -> Vec<u64> {
    v.iter().map(|x| x.base_addr()).collect()
}

type Execution<'a> =
    CheckedExecution<'a, RadixCache, Linked, Rule, FloatTable, CpuBackend, FillKernel, u64>;

/// The device, with `look` and `sampler` for the plan's two kernels.
fn devices(d: &DeploymentData, look: CpuKernel, sampler: CpuKernel) -> Vec<AtDevice<CpuOpener>> {
    let ranges = CpuRanges {
        host_first: 32 * 256,
        host_size: 1 << 16,
        dev_first: 16 * 256,
        dev_size: 1 << 16,
    };
    let digest = |c: usize| {
        d.contracts[c].events[0].launches[0]
            .digest
            .as_slice()
            .try_into()
            .expect("32 bytes")
    };
    let table =
        KernelTable::new(vec![(digest(0), look), (digest(1), sampler)]).expect("two kernels");
    vec![AtDevice {
        device_id: 1,
        home: 0,
        opener: CpuOpener {
            number: 0,
            table,
            ranges,
        },
    }]
}

/// One client, one record at a time.
fn options(d: &DeploymentData) -> SessionOptions {
    let (homes, of) = place_allocation_ranges(d).unwrap_or_else(|e| panic!("the homes: {e:?}"));
    SessionOptions {
        session: SessionNumber::next().expect("a session number"),
        codec: TensorCodec::Int(WordKindData::U32),
        max_request_tokens: 8,
        remembered_aux_inputs: 16,
        live: 1,
        queue: 4,
        sizes: PathSizes {
            homes,
            allocation_homes: of,
            limit: 1 << 20,
            tables: vec![],
            stores: (vec![], vec![]),
            depth: 1,
            side_by_side_tokens: 0,
            host_cache: None,
        },
        salt: 0,
        request_slots: 1,
        multi_gpu_limits: MultiGpuLimits {
            depth: 1,
            feed: false,
        },
        retained_steps_by_store: Vec::new(),
    }
}

/// Two words after the prompt `[prompt]`, each the most likely one.
fn asks(prompt: u32) -> Request {
    Request {
        inputs: vec![u32s("prompt", &[prompt])],
        params: vec![u32s("max_new", &[2]), u32s("sampling", &[0, 0, 0, 0])],
        rule: RuleIx(0),
    }
}

/// The session on the builder's plan, opened.
fn opened(run: impl FnOnce(Execution<'_>, SubmissionSender<u64>)) {
    let (d, m) = (deployment(), model());
    let verified = verify_deployment::<Linked>(&m, &d, &origins(Example::Built))
        .expect("the plan verifier accepts it");
    let (file, pin) = checkpoint();
    let (files, pins) = (vec![file], [pin]);
    let from = Sources {
        load_plan: LOAD_PLAN,
        files: &files,
        pins: &pins,
        row_shape: &[],
        arguments: &[],
    };
    let devices = OpenedDevices::open(&verified, devices(&d, look_and_keep, pick))
        .unwrap_or_else(|e| panic!("the device: {e:?}"));
    let startup = VerifiedStartup::open::<_, ()>(verified, FillKernel, &from)
        .unwrap_or_else(|e| panic!("verified startup: {e:?}"));
    let options = options(&d);
    let Ok(cache) = RadixConfig::try_new(16, 4) else {
        panic!("the policy's sizes")
    };
    // The seal comes from the devices' own right.
    let mut parts = devices.into_parts();
    let seal = seal_of(&startup, &files, &mut parts);
    let devices = parts.whole(Ghost::assume_new());
    let (o, front, _asked): (Execution<'_>, SubmissionSender<u64>, _) =
        match Execution::open(startup, files, devices, cache, options, seal) {
            Ok(x) => x,
            Err(e) => panic!("the session: {}", refused(&e.0)),
        };
    run(o, front);
}

#[test]
fn the_builders_plan_serves_two_tokens_and_leaves_zeros_between_the_values() {
    opened(two_tokens);
    let seen = SEEN.lock().expect("no panic before");
    assert_eq!(seen.len(), 2, "a lookup a record");
    for (record, (first, block)) in seen.iter().enumerate() {
        assert_eq!(*first, ON_GPU.1, "where the block lies");
        let rest = between(block);
        assert_eq!(rest.len(), BLOCK - 40);
        assert!(
            rest.iter().all(|b| *b == 0),
            "record {}: a byte at which no value stands is not 0",
            record + 1
        );
    }
    // The compare sees a byte: the values are not all 0.
    assert_eq!(
        (seen[0].1[0], seen[1].1[POSITION_AT as usize]),
        (1, 1),
        "the prompt's word, and the second place"
    );
}

/// Two tokens after the prompt `[1]`.
fn two_tokens(o: Execution<'_>, front: SubmissionSender<u64>) {
    let edge = {
        let g = o.shape().expect("a new session has stopped");
        g.edges[usize::try_from(g.chain).expect("small")]
    };
    let mut answer = front.ask(asks(1), 0);
    let (o, let_in) = o.admit_waiting();
    let mut stream = answer
        .take()
        .expect("an answer")
        .unwrap_or_else(|_| panic!("the request was refused"));
    let root: StepName = let_in.requests[0].root;
    let name = o.request_of(root).expect("the root's request");
    let (mut o, claimed) = o.update_request_slot(0, RequestSlotUpdate::Claim);
    assert!(claimed, "its request slot is free");
    let (mut last, mut take) = (root, InputSource::Input { root, lo: 0, hi: 1 });
    for s in 1..3u64 {
        let request = NamedBatchedRequest {
            batch_index: 0,
            parents: vec![(edge, last)],
            take,
            proposed_tokens: vec![],
            marks: vec![],
        };
        let (o1, sent) = o.submit_plan(TOKEN_PLAN as u32, &[request], &[0]);
        let sent = sent.unwrap_or_else(|e| panic!("record {s}: {e:?}"));
        assert_eq!(sent.invocation, InvocationId(s));
        eprintln!(
            "free outboxes while record {s} runs: {:?}",
            o1.look_free_outboxes(0).map(firsts)
        );
        let (o2, seen) = o1.wait_for(InvocationId(s));
        seen.unwrap_or_else(|e| panic!("the wait for record {s}: {e:?}"));
        let (o3, out) = o2.readback(sent.steps[0].reads[0]);
        let out = out.unwrap_or_else(|e| panic!("the output of record {s}: {e:?}"));
        let (o4, handed) = o3.deliver(name, &[out]);
        let handed = handed.unwrap_or_else(|e| panic!("the delivery of record {s}: {e:?}"));
        assert_eq!(handed.ended.is_some(), s == 2);
        last = sent.steps[0].steps[0];
        take = InputSource::Fed {
            readout: out,
            lo: 0,
            hi: 1,
        };
        o = o4;
    }
    places_hold(&o);
    let (mut words, mut over) = (vec![], false);
    while let Some(x) = stream.try_read_token().map(|w| w.open().1) {
        match x {
            StreamItem::Chunk(c) => words.push(
                c.data
                    .as_ref()
                    .bytes
                    .iter()
                    .rev()
                    .fold(0i64, |n, b| n << 8 | i64::from(*b)),
            ),
            StreamItem::End(e) => over = matches!(e, End::Done),
        }
    }
    assert_eq!((words, over), (vec![0, 1], true));
    let (o, quiet) = o.poll();
    assert_eq!(
        quiet.ok(),
        Some(CompletedInvocations(3)),
        "a look at nothing"
    );
    assert!(o.close().0.is_ok(), "the close");
}

/// The session's memory is where `places` has it: each piece by its row, its first byte and its
/// length.
fn places_hold(o: &Execution<'_>) {
    let v = o.look();
    for (i, h) in v.homes.iter().enumerate() {
        eprintln!("home {i}: {h:?}");
    }
    for p in 0..v.plan_homes.rows() {
        eprintln!("plan {p}: {:?}", v.plan_homes.row(p));
    }
    eprintln!("names {:?}", v.names);
    let at = |device: u64, first: u64, size: u64| {
        assert!(
            v.homes
                .iter()
                .any(|h| h.device == device && h.first == first && h.size == size),
            "no piece of {size} bytes at {first} of row {device}"
        );
    };
    at(1, ON_GPU.0, 16);
    at(1, ON_GPU.1, 768);
    at(1, ON_GPU.2, ON_GPU.3 + 8 - ON_GPU.2);
    at(0, STAGED.0, 16);
    at(0, STAGED.1, 768);
    at(2, OUTBOXES.0, 8);
    at(2, OUTBOXES.1, 8);
    assert_eq!(
        (v.names.0, v.names.1),
        (AS_MADE.0 + 16 + 1, NAMES.2 + 768 + 1),
        "where the first name may start, and the next one"
    );
    at(0, NAMES.0, 16);
    at(0, NAMES.2, 768);
}

/// What `one_reaches` answers with this sampler and this prompt.
fn reaches(sampler: CpuKernel, prompt: u32) -> bool {
    let d = deployment();
    let (file, pin) = checkpoint();
    let (files, pins) = (vec![file], [pin]);
    let Ok(cache) = RadixConfig::try_new(16, 4) else {
        panic!("the policy's sizes")
    };
    let given = Given {
        origins: &origins(Example::Built),
        files: (files, &pins),
    };
    let (openers, options) = (devices(&d, look, sampler), options(&d));
    one_reaches::<RadixCache, FloatTable, CpuBackend, CpuOpener>(
        given,
        openers,
        cache,
        options,
        asks(prompt),
    )
}

/// The other token of the two.
fn pick_other(
    grid: [u32; 3],
    block: [u32; 3],
    args: &[KernelArg],
    mem: &mut DeviceMem,
) -> Result<(), OutOfRange> {
    pick(grid, block, args, mem)?;
    let was = i64::from_le_bytes(
        mem.read(args[3].word, 8)?
            .as_slice()
            .try_into()
            .expect("8 bytes"),
    );
    mem.write(args[3].word, &(1 - was).to_le_bytes())
}

/// The proved comparison says of a real session on the builder's plan that it is the example's.
#[test]
fn a_real_session_reaches_the_examples_state() {
    assert!(reaches(pick, 1));
}

#[test]
fn a_session_with_other_tokens_is_not_the_examples() {
    assert!(!reaches(pick_other, 1), "the kernel gives other words");
    assert!(!reaches(pick, 0), "the client sent another word");
}
